"""
inference/inference_zero_shot_learning.py

: author: Gabriel Nova
: date: Oct 2026
: version: 0.2.0
: purpose: Zero-shot inference, parallel policy search, Pareto extraction,
           and held-out generalization evaluation for Delphos.
"""

from __future__ import annotations

import concurrent.futures
import copy
import dataclasses
from pathlib import Path
import time
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch

from agent.delphos import Delphos
from env.apollo.estimator import run_apollo_estimation, run_apollo_ll_evaluation
from env.apollo.generator import ApolloGenerator
from env.apollo.schema import ApolloSpecification
from env.environment import evaluate_specification
from env.result_cache import get_result_cache
from mdp.reward import reward_function
from mdp.runtime import Runtime
from mdp.state import Term
from mdp.task import Task
from trainer.episode import compute_horizon
from trainer.trainer import Trainer

__all__ = [
    "run_zero_shot_inference",
    "split_task_dataset",
    "compute_pareto_front",
    "evaluate_pareto_held_out",
    "spec_key_to_apollo_spec",
    "rollout_policy",
    "slice_zero_shot_run",
]

NON_CONVERGED_REWARD = -1.0


# =============================================================================
# 1. Dataset Splitting (80/20 grouped by ID)
# =============================================================================

def split_task_dataset(
    task: Task,
    train_ratio: float = 0.8,
    seed: int = 42,
    splits_dir: Optional[Path] = None,
    overwrite: bool = False,
) -> tuple[Task, Task]:
    """
    Split a Task choice dataset into train and test subsets grouped by respondent ID.

    Ensures all choice observations for any individual respondent stay entirely within
    either the training or test split, avoiding data leakage.

    Args:
        task (Task): Choice modeling task configuration.
        train_ratio (float): Fraction of unique respondent IDs for training (default: 0.8).
        seed (int): Random seed for reproducible ID partitioning.
        splits_dir (Optional[Path]): Directory where split CSVs will be stored.
            Defaults to `task.dataset_path.parent / "outputs" / "splits"`.
        overwrite (bool): If True, re-generates and overwrites existing split CSVs.

    Returns:
        tuple[Task, Task]: (train_task, test_task) with updated paths and reward caches.
    """
    if splits_dir is None:
        splits_dir = task.dataset_path.parent / "outputs" / "splits"
    else:
        splits_dir = Path(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)

    train_pct = int(round(train_ratio * 100))
    test_pct = int(round((1.0 - train_ratio) * 100))

    train_csv = splits_dir / f"{task.name}_train_{train_pct}.csv"
    test_csv = splits_dir / f"{task.name}_test_{test_pct}.csv"

    if train_csv.exists() and test_csv.exists() and not overwrite:
        train_df = pd.read_csv(train_csv)
        test_df = pd.read_csv(test_csv)
    else:
        df = pd.read_csv(task.dataset_path)
        unique_ids = df[task.id_column].unique()
        rng = np.random.default_rng(seed)
        shuffled_ids = rng.permutation(unique_ids)

        n_train_ids = int(np.round(len(unique_ids) * train_ratio))
        train_id_set = set(shuffled_ids[:n_train_ids])

        train_df = df[df[task.id_column].isin(train_id_set)]
        test_df = df[~df[task.id_column].isin(train_id_set)]

        train_df.to_csv(train_csv, index=False)
        test_df.to_csv(test_csv, index=False)

    train_n_obs = len(train_df)
    test_n_obs = len(test_df)
    total_n_obs = max(task.n_obs or 0, train_n_obs + test_n_obs, 1)

    scale_train = train_n_obs / total_n_obs
    scale_test = test_n_obs / total_n_obs

    train_rewards_path = task.rewards_path.parent / f"rewards_train_{train_pct}.sqlite"
    test_rewards_path = task.rewards_path.parent / f"rewards_test_{test_pct}.sqlite"

    train_task = dataclasses.replace(
        task,
        dataset_path=train_csv,
        rewards_path=train_rewards_path,
        n_obs=train_n_obs,
        ll_null=float(task.ll_null * scale_train),
        ll_linear=float(task.ll_linear * scale_train),
    )
    test_task = dataclasses.replace(
        task,
        dataset_path=test_csv,
        rewards_path=test_rewards_path,
        n_obs=test_n_obs,
        ll_null=float(task.ll_null * scale_test),
        ll_linear=float(task.ll_linear * scale_test),
    )
    return train_task, test_task


# =============================================================================
# 2. Apollo Estimation Worker
# =============================================================================

def _evaluate_specification_worker(
    task: Task,
    apollo_specification: ApolloSpecification,
    debug_apollo: bool = False,
    debug_path: Optional[Path] = None,
    max_retries: int = 3,
    save: bool = False,
    output_directory: Optional[Path | str] = None,
) -> dict[str, Any]:
    """
    Top-level worker function executed across worker processes.

    Must remain top-level for macOS 'spawn' multiprocessing compatibility.
    Evaluates an Apollo specification, computes Delphos reward, and returns all metrics,
    tracking whether the model was already stored in SQLite cache and its actual estimation time.
    """
    spec_key = apollo_specification.specification_key
    cache = get_result_cache(task.rewards_path)
    cached_lookup = cache.lookup(task_name=task.name, specification=spec_key)
    was_cached = not cached_lookup.empty

    last_exc = None
    t_worker_start = time.perf_counter()

    for attempt in range(max_retries):
        try:
            outcome = evaluate_specification(
                task=task,
                apollo_specification=apollo_specification,
                debug_apollo=debug_apollo,
                debug_path=debug_path,
                save=save,
                output_directory=output_directory,
            )
            reward = float(reward_function(task=task, modelling_outcome=outcome))
            record: dict[str, Any] = outcome.iloc[0].to_dict() if not outcome.empty else {}
            record["specification_key"] = spec_key
            record["reward"] = reward
            record["is_converged"] = bool(
                reward != NON_CONVERGED_REWARD
                and int(record.get("successfulEstimation", 0) or 0) == 1
            )
            record["was_cached"] = was_cached
            record["is_unseen"] = not was_cached

            t_taken = record.get("timeTaken")
            if pd.isna(t_taken) or t_taken is None or float(t_taken) < 0:
                measured_wall = time.perf_counter() - t_worker_start
                record["timeTaken"] = float(measured_wall) if not was_cached else 0.50
            else:
                record["timeTaken"] = float(t_taken)

            return record
        except Exception as exc:
            last_exc = exc
            time.sleep(0.05 * (2 ** attempt))

    measured_wall = time.perf_counter() - t_worker_start
    return {
        "specification_key": spec_key,
        "task_name": getattr(task, "name", "unknown"),
        "reward": NON_CONVERGED_REWARD,
        "is_converged": False,
        "successfulEstimation": 0,
        "was_cached": was_cached,
        "is_unseen": not was_cached,
        "timeTaken": float(measured_wall) if not was_cached else 0.50,
        "error": str(last_exc),
    }


def _evaluate_oos_worker(
    train_task: Task,
    test_task: Task,
    apollo_specification: ApolloSpecification,
) -> dict[str, Any]:
    """
    Estimate `apollo_specification` on `train_task` and evaluate true OOS-LL on `test_task`
    with parameters frozen at the training estimates (`apollo_llCalc`).
    """
    spec_key = apollo_specification.specification_key
    t_start = time.perf_counter()
    train_out_dir = train_task.dataset_path.parent / "outputs" / "oos_train"
    test_out_dir = test_task.dataset_path.parent / "outputs" / "oos_test"

    try:
        train_outcome, trained_beta = run_apollo_estimation(
            task=train_task,
            apollo_specification=apollo_specification,
            output_directory=train_out_dir,
            info=False,
            save=False,
            save_summary_file=False,
            return_estimates=True,
        )
        if train_outcome.empty or int(train_outcome.iloc[0].get("successfulEstimation", 0) or 0) != 1:
            return {
                "specification_key": spec_key,
                "task_name": getattr(test_task, "name", "unknown"),
                "reward": NON_CONVERGED_REWARD,
                "is_converged": False,
                "successfulEstimation": 0,
                "timeTaken": float(time.perf_counter() - t_start),
                "error": "Train estimation did not converge.",
            }

        test_outcome = run_apollo_ll_evaluation(
            task=test_task,
            apollo_specification=apollo_specification,
            trained_beta=trained_beta,
            output_directory=test_out_dir,
            info=False,
            save_summary_file=False,
        )
        reward = float(reward_function(task=test_task, modelling_outcome=test_outcome))
        record: dict[str, Any] = test_outcome.iloc[0].to_dict() if not test_outcome.empty else {}
        record["specification_key"] = spec_key
        record["reward"] = reward
        record["is_converged"] = bool(
            reward != NON_CONVERGED_REWARD
            and int(record.get("successfulEstimation", 0) or 0) == 1
        )
        record["timeTaken"] = float(time.perf_counter() - t_start)
        return record
    except Exception as exc:
        return {
            "specification_key": spec_key,
            "task_name": getattr(test_task, "name", "unknown"),
            "reward": NON_CONVERGED_REWARD,
            "is_converged": False,
            "successfulEstimation": 0,
            "timeTaken": float(time.perf_counter() - t_start),
            "error": str(exc),
        }


# =============================================================================
# 3. Policy Rollout
# =============================================================================

@torch.no_grad()
def rollout_policy(
    agent: Delphos,
    runtime: Runtime,
    strategy: str = "boltzmann",
    epsilon: float = 0.10,
    temperature: float = 1.0,
    top_k: int = 5,
    horizon_kappa: float = 2.0,
) -> tuple[torch.LongTensor, list[int], int]:
    """
    Rollout the agent policy to produce a model specification tensor.

    Executes purely with PyTorch on CPU without making Apollo estimation calls.

    Supported strategies:
        - 'greedy': Deterministic argmax Q-action selection.
        - 'stochastic': Epsilon-greedy exploration.
        - 'boltzmann': Temperature-scaled softmax exploration.
        - 'topk': Top-k restricted temperature sampling.
    """
    action_space = runtime.action_space
    specification_space = runtime.specification
    specification = action_space.create_initial_specification()
    specification_key = specification_space.specification_key(specification)
    visited_specifications = {specification_key}

    action_indices: list[int] = []
    h_tau = compute_horizon(runtime=runtime, horizon_kappa=horizon_kappa)
    strategy = strategy.strip().lower()

    while len(action_indices) < h_tau:
        valid_indices = action_space.get_valid_action_indices(specification, visited_specifications)
        if len(valid_indices) == 0:
            break

        if strategy == "greedy":
            action_index, _ = agent.select_action(
                specification=specification,
                runtime=runtime,
                visited_specifications=visited_specifications,
                epsilon=0.0,
                boltzmann=False,
            )
        elif strategy == "stochastic":
            action_index, _ = agent.select_action(
                specification=specification,
                runtime=runtime,
                visited_specifications=visited_specifications,
                epsilon=epsilon,
                boltzmann=False,
            )
        elif strategy == "boltzmann":
            action_index, _ = agent.select_action(
                specification=specification,
                runtime=runtime,
                visited_specifications=visited_specifications,
                epsilon=0.0,
                boltzmann=True,
                temperature=temperature,
            )
        elif strategy == "topk":
            action_index, _ = agent.topk_action(
                specification=specification,
                runtime=runtime,
                visited_specifications=visited_specifications,
                k=top_k,
                temperature=temperature,
            )
        else:
            raise ValueError(
                f"Unknown strategy '{strategy}'. Expected greedy, stochastic, boltzmann, or topk."
            )

        next_specification, terminated = action_space.apply_action(
            specification=specification,
            action_index=action_index,
            visited_specifications=visited_specifications,
        )
        action_indices.append(int(action_index))

        if terminated:
            specification = next_specification
            break

        next_key = specification_space.specification_key(next_specification)
        visited_specifications.add(next_key)
        specification = next_specification

    return specification, action_indices, len(action_indices)


def spec_key_to_apollo_spec(
    spec_key: str,
    runtime: Runtime,
    task: Optional[Task] = None,
) -> ApolloSpecification:
    """
    Reconstruct an ApolloSpecification from a specification key string.
    """
    target_task = task if task is not None else runtime.task
    spec_mgr = runtime.specification
    parts = spec_key.split("_")
    terms: list[Term] = []

    for i, part in enumerate(parts):
        att_id = spec_mgr.attribute_ids[i]
        att_str = str(att_id)
        if not part.startswith(att_str):
            raise ValueError(
                f"Specification key segment '{part}' does not match expected attribute_id '{att_id}'"
            )
        rem = part[len(att_str):]
        trans_id = int(rem[0])
        taste_id = int(rem[1])
        cov_id = int(rem[2:])
        if trans_id == 0 and taste_id == 0 and cov_id == 0:
            continue
        terms.append(
            Term(
                attribute_id=att_id,
                transform_id=trans_id,
                taste_id=taste_id,
                covariate_id=cov_id,
            )
        )

    backend = {
        "rows": [
            {
                "att_id": t.attribute_id,
                "trans_id": t.transform_id,
                "taste_id": t.taste_id,
                "cov_id": t.covariate_id,
            }
            for t in terms
        ],
        "key": spec_key,
        "attribute_ids": [t.attribute_id for t in terms],
        "transformation_ids": [t.transform_id for t in terms],
        "taste_ids": [t.taste_id for t in terms],
        "covariate_ids": [t.covariate_id for t in terms],
    }
    generator = ApolloGenerator(target_task)
    return generator.build_apollo_specification(backend)


# =============================================================================
# 4. Pareto Front Extraction
# =============================================================================

def compute_pareto_front(
    df: pd.DataFrame,
    complexity_col: str = "numParams",
    performance_col: str = "NLL",
    pareto_only: bool = False,
) -> pd.DataFrame:
    """
    Compute the Pareto front of non-dominated discrete choice models.

    Identifies non-dominated models minimizing complexity (`numParams`) and
    minimizing negative log-likelihood (`NLL`), which corresponds to maximizing log-likelihood.

    Args:
        df (pd.DataFrame): Modeling results containing complexity and likelihood metrics.
        complexity_col (str): Column representing model complexity (default: "numParams").
        performance_col (str): Column representing performance to minimize (default: "NLL").
        pareto_only (bool): If True, returns only models on the Pareto front.

    Returns:
        pd.DataFrame: DataFrame annotated with `is_pareto`, `is_best_ll`, and `is_best_aic`.
    """
    if df.empty:
        out = df.copy()
        out["is_pareto"] = pd.Series(dtype=bool)
        out["is_best_ll"] = pd.Series(dtype=bool)
        out["is_best_aic"] = pd.Series(dtype=bool)
        return out

    result = df.copy()
    key_col = "specification_key" if "specification_key" in result.columns else "specification"
    result["is_pareto"] = False
    result["is_best_ll"] = False
    result["is_best_aic"] = False

    # Fallback for complexity column
    if complexity_col not in result.columns and "nFreeParams" in result.columns:
        result[complexity_col] = result["nFreeParams"]

    # Compute NLL = -LLout if needed
    if performance_col == "NLL" and performance_col not in result.columns:
        if "LLout" in result.columns:
            result["NLL"] = -pd.to_numeric(result["LLout"], errors="coerce")
        else:
            result["NLL"] = np.nan

    # Identify converged models
    if "is_converged" in result.columns:
        converged_mask = result["is_converged"].astype(str).str.lower().isin(["true", "1", "yes"])
    elif "reward" in result.columns:
        converged_mask = result["reward"].ne(NON_CONVERGED_REWARD)
    elif "successfulEstimation" in result.columns:
        converged_mask = pd.to_numeric(result["successfulEstimation"], errors="coerce").eq(1)
    else:
        converged_mask = pd.Series(True, index=result.index)

    if "successfulEstimation" in result.columns:
        converged_mask = converged_mask & pd.to_numeric(result["successfulEstimation"], errors="coerce").eq(1)

    # Valid candidates for Pareto calculation must have non-null complexity and performance
    valid_candidates = result[converged_mask].copy()
    valid_candidates[complexity_col] = pd.to_numeric(valid_candidates[complexity_col], errors="coerce")
    valid_candidates[performance_col] = pd.to_numeric(valid_candidates[performance_col], errors="coerce")
    valid_candidates = valid_candidates.dropna(subset=[complexity_col, performance_col]).drop_duplicates(subset=[key_col]).copy()

    if not valid_candidates.empty:
        comp = valid_candidates[complexity_col].to_numpy(dtype=float)
        perf = valid_candidates[performance_col].to_numpy(dtype=float)
        n = len(valid_candidates)
        pareto_mask_arr = np.ones(n, dtype=bool)

        for i in range(n):
            c_i, p_i = comp[i], perf[i]
            dominates = (comp <= c_i) & (perf <= p_i) & ((comp < c_i) | (perf < p_i))
            if np.any(dominates):
                pareto_mask_arr[i] = False

        pareto_keys = set(valid_candidates.iloc[pareto_mask_arr][key_col])
        result["is_pareto"] = result[key_col].isin(pareto_keys)

        # Identify best LL and best AIC among valid converged candidates
        if "LLout" in valid_candidates.columns and valid_candidates["LLout"].notna().any():
            best_ll_idx = pd.to_numeric(valid_candidates["LLout"], errors="coerce").idxmax()
            best_ll_key = valid_candidates.loc[best_ll_idx, key_col]
            result["is_best_ll"] = result[key_col] == best_ll_key
        elif performance_col in valid_candidates.columns and valid_candidates[performance_col].notna().any():
            best_perf_idx = valid_candidates[performance_col].idxmin()
            best_ll_key = valid_candidates.loc[best_perf_idx, key_col]
            result["is_best_ll"] = result[key_col] == best_ll_key

        if "AIC" in valid_candidates.columns and valid_candidates["AIC"].notna().any():
            best_aic_idx = pd.to_numeric(valid_candidates["AIC"], errors="coerce").idxmin()
            best_aic_key = valid_candidates.loc[best_aic_idx, key_col]
            result["is_best_aic"] = result[key_col] == best_aic_key

    if pareto_only:
        return result[result["is_pareto"]].reset_index(drop=True)
    return result


# =============================================================================
# 5. Held-Out Dataset Evaluation (20%)
# =============================================================================

def evaluate_pareto_held_out(
    pareto_df: pd.DataFrame,
    test_task: Task,
    runtime: Runtime,
    n_workers: int = 4,
    train_task: Optional[Task] = None,
) -> pd.DataFrame:
    """
    Evaluate Pareto front models on held-out test data using frozen training parameters.

    For each Pareto specification, estimates parameters on `train_task`, evaluates
    true out-of-sample log-likelihood (`apollo_llCalc`) on `test_task` without
    re-optimization, and calculates generalization_gap = LLout_train - LLout_test.

    Args:
        pareto_df (pd.DataFrame): Candidate or Pareto models from training search.
        test_task (Task): Task pointing to the held-out test split.
        runtime (Runtime): Runtime containing catalogue and specification managers.
        n_workers (int): Number of parallel workers for evaluation.
        train_task (Optional[Task]): Training split task (defaults to
            `pareto_df.attrs.get("train_task")`).

    Returns:
        pd.DataFrame: Merged DataFrame with train/test metrics and generalization_gap.
    """
    if pareto_df.empty:
        return pd.DataFrame()

    resolved_train_task = train_task or pareto_df.attrs.get("train_task")
    if resolved_train_task is None:
        raise ValueError(
            "train_task must be provided (or present in pareto_df.attrs['train_task']) "
            "to compute true out-of-sample LL with frozen parameters."
        )

    if "is_pareto" in pareto_df.columns:
        eval_models = pareto_df[pareto_df["is_pareto"]].copy()
    else:
        eval_models = pareto_df.copy()

    if eval_models.empty:
        return pd.DataFrame()

    key_col = "specification_key" if "specification_key" in eval_models.columns else "specification"
    unique_keys = eval_models[key_col].dropna().unique().tolist()

    specs_to_eval = [
        spec_key_to_apollo_spec(str(key), runtime=runtime, task=resolved_train_task)
        for key in unique_keys
    ]

    test_records: list[dict[str, Any]] = []
    if n_workers <= 1 or len(specs_to_eval) == 1:
        for apollo_spec in specs_to_eval:
            record = _evaluate_oos_worker(resolved_train_task, test_task, apollo_spec)
            test_records.append(record)
    else:
        effective_workers = min(n_workers, len(specs_to_eval))
        with concurrent.futures.ProcessPoolExecutor(max_workers=effective_workers) as executor:
            futures = [
                executor.submit(_evaluate_oos_worker, resolved_train_task, test_task, apollo_spec)
                for apollo_spec in specs_to_eval
            ]
            for future in futures:
                test_records.append(future.result())

    test_df = pd.DataFrame(test_records)
    if "specification_key" not in test_df.columns and "specification" in test_df.columns:
        test_df["specification_key"] = test_df["specification"]

    # In-sample (train) renaming
    rename_train = {}
    for col in ["LLout", "AIC", "BIC", "reward", "is_converged", "successfulEstimation"]:
        if col in eval_models.columns and f"{col}_train" not in eval_models.columns:
            rename_train[col] = f"{col}_train" if col != "successfulEstimation" else "train_converged"

    train_renamed = eval_models.rename(columns=rename_train)
    if "is_converged_train" in train_renamed.columns and "train_converged" not in train_renamed.columns:
        train_renamed["train_converged"] = train_renamed["is_converged_train"]

    # Test renaming
    rename_test = {}
    for col in ["LLout", "AIC", "BIC", "reward", "timeTaken"]:
        if col in test_df.columns:
            rename_test[col] = f"{col}_test"
    if "is_converged" in test_df.columns:
        rename_test["is_converged"] = "test_converged"
    elif "successfulEstimation" in test_df.columns:
        rename_test["successfulEstimation"] = "test_converged"

    test_renamed = test_df.rename(columns=rename_test)

    test_cols_to_keep = [
        c for c in [
            "specification_key",
            "LLout_test",
            "AIC_test",
            "BIC_test",
            "reward_test",
            "test_converged",
            "timeTaken_test",
        ]
        if c in test_renamed.columns
    ]
    test_subset = test_renamed[test_cols_to_keep].drop_duplicates("specification_key")

    merged = train_renamed.merge(test_subset, on="specification_key", how="left")

    if "LLout_train" in merged.columns and "LLout_test" in merged.columns:
        merged["generalization_gap"] = (
            pd.to_numeric(merged["LLout_train"], errors="coerce")
            - pd.to_numeric(merged["LLout_test"], errors="coerce")
        )

    complexity_col = "numParams" if "numParams" in merged.columns else "nFreeParams"
    if complexity_col in merged.columns:
        merged = merged.sort_values(complexity_col).reset_index(drop=True)

    return merged


# =============================================================================
# 6. Main Zero-Shot Inference Pipeline
# =============================================================================

def run_zero_shot_inference(
    trainer: Trainer,
    task: Task,
    n_models: Optional[int] = 100,
    max_attempts: Optional[int] = 500,
    max_time_seconds: Optional[float] = None,
    max_time_hours: Optional[float] = None,
    strategy: str = "boltzmann",
    epsilon: float = 0.10,
    temperature: float = 1.0,
    top_k: int = 5,
    overwrite: bool = True,
    return_attempt_log: bool = False,
    n_workers: int = 4,
    batch_size: Optional[int] = None,
    split_dataset: bool = True,
    split_ratio: float = 0.8,
    split_seed: int = 42,
    time_mode: str = "simulated",
    save: bool = False,
    output_directory: Optional[Path | str] = None,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run zero-shot inference without training the agent.

    Decouples PyTorch policy sampling from parallel Apollo estimation, extracts
    the Pareto front, and retains full modeling metrics. Supports stopping by
    converged model target (`n_models`), proposal attempt budget (`max_attempts`),
    or maximum execution time (`max_time_hours` / `max_time_seconds`).

    Time Accounting & Cache Handling:
        When `time_mode='simulated'`, execution time is tracked using the actual Apollo
        `timeTaken`. If a model specification already exists in the SQLite cache, it is
        retrieved without re-estimating, and its stored `timeTaken` is attributed to the
        simulated timeline (modeled across `n_workers` parallel workers). Unseen models
        are estimated via Apollo, measuring and caching their true estimation time.

    Args:
        trainer (Trainer): Trainer containing the agent and catalogue.
        task (Task): Choice modeling task configuration.
        n_models (Optional[int]): Target number of unique converged models (default: 100, or None).
        max_attempts (Optional[int]): Maximum proposal attempts before stopping (default: 500, or None).
        max_time_seconds (Optional[float]): Time budget in seconds. Search stops when exceeded.
        max_time_hours (Optional[float]): Time budget in hours (e.g. 4.0 for 4 hours).
        strategy (str): Exploration strategy ('greedy', 'boltzmann', 'topk', 'stochastic').
        epsilon (float): Exploration parameter for stochastic strategy.
        temperature (float): Softmax temperature for boltzmann / topk.
        top_k (int): Number of top actions considered for topk strategy.
        overwrite (bool): Whether to overwrite runtime task (default: True).
        return_attempt_log (bool): If True, returns (results_df, attempts_df).
        n_workers (int): Number of parallel workers for Apollo estimation.
        batch_size (Optional[int]): Number of candidate specifications to batch per estimation.
        split_dataset (bool): If True, splits dataset 80/20 grouped by respondent ID.
        split_ratio (float): Ratio of IDs used for training split (default: 0.8).
        split_seed (int): Seed for ID splitting.
        time_mode (str): 'simulated' (uses stored/measured Apollo estimation time across workers)
            or 'wall_clock' (raw wall time).

    Returns:
        pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]: Unique model results, optionally
            accompanied by attempt log.
    """
    # 1. Dataset splitting
    if split_dataset:
        print(f"Splitting dataset {task.name} into {split_ratio} training and {1-split_ratio} testing (ID-based)...")
        train_task, test_task = split_task_dataset(
            task=task,
            train_ratio=split_ratio,
            seed=split_seed,
            overwrite=False,
        )
    else:
        print(f"Using full dataset {task.name} for both training and testing...")
        train_task = task
        test_task = None

    runtime = trainer.add_task(task=train_task, overwrite=True)

    # 2. Agent backup and inference mode
    agent_backup = copy.deepcopy(trainer.agent.state_dict())
    local_buffer = copy.deepcopy(trainer.replay_buffer) if hasattr(trainer, "replay_buffer") else None
    was_training = trainer.agent.training

    unique_models: dict[str, dict[str, Any]] = {}
    attempt_records: list[dict[str, Any]] = []
    attempts = 0
    converged_unique_count = 0
    cum_simulated_seconds = 0.0
    cum_cpu_seconds = 0.0
    unseen_count = 0
    cached_count = 0

    generator = ApolloGenerator(runtime.task)
    eff_batch_size = max(n_workers * 2, 4) if batch_size is None else max(int(batch_size), 1)

    if max_time_hours is not None:
        max_time_seconds = float(max_time_hours) * 3600.0

    target_n_models = float("inf") if n_models is None else int(n_models)
    target_max_attempts = float("inf") if max_attempts is None else int(max_attempts)
    start_time = time.time()

    def time_exceeded() -> bool:
        if max_time_seconds is not None:
            curr_t = cum_simulated_seconds if time_mode == "simulated" else (time.time() - start_time)
            return curr_t >= max_time_seconds
        return False

    try:
        trainer.agent.inference_mode()

        print(f"Target number of models: {target_n_models}")
        print(f"Target max attempts: {target_max_attempts}")
        print(f"Time limit ({time_mode}): {max_time_seconds} seconds")

        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as executor:
            while (
                converged_unique_count < target_n_models
                and attempts < target_max_attempts
                and not time_exceeded()
            ):
                # A. Decoupled policy rollout batch (PyTorch only)
                batch_candidates: list[tuple[ApolloSpecification, dict[str, Any]]] = []
                batch_keys: set[str] = set()
                rem_needed = target_n_models - converged_unique_count
                if strategy.lower() == "greedy":
                    cur_target_batch = 1
                elif rem_needed != float("inf"):
                    cur_target_batch = min(eff_batch_size, max(int(rem_needed) + 2, n_workers))
                else:
                    cur_target_batch = eff_batch_size

                while len(batch_candidates) < cur_target_batch and attempts < target_max_attempts and not time_exceeded():
                    t_roll_start = time.perf_counter()
                    spec_tensor, action_indices, ep_len = rollout_policy(
                        agent=trainer.agent,
                        runtime=runtime,
                        strategy=strategy,
                        epsilon=epsilon,
                        temperature=temperature,
                        top_k=top_k,
                        horizon_kappa=trainer.horizon_kappa,
                    )
                    rollout_dur = time.perf_counter() - t_roll_start
                    spec_key = runtime.specification.specification_key(spec_tensor)
                    attempt_idx = attempts
                    attempts += 1

                    is_unique = (spec_key not in unique_models and spec_key not in batch_keys)

                    if not is_unique:
                        cum_simulated_seconds += rollout_dur
                        if return_attempt_log:
                            prev_entry = unique_models.get(spec_key, {})
                            attempt_records.append(
                                {
                                    "task_id": int(runtime.task.id),
                                    "task_name": str(runtime.task.name),
                                    "specification_key": spec_key,
                                    "reward": prev_entry.get("reward", NON_CONVERGED_REWARD),
                                    "episode_length": ep_len,
                                    "search_strategy": strategy,
                                    "attempt_index": attempt_idx,
                                    "is_unique": False,
                                    "was_cached": True,
                                    "is_unseen": False,
                                    "timeTaken": 0.0,
                                    "cum_simulated_seconds": round(cum_simulated_seconds, 3),
                                    "cum_wall_seconds": round(time.time() - start_time, 3),
                                    "is_converged": prev_entry.get("is_converged", False),
                                    "converged_unique_count_before": converged_unique_count,
                                    "converged_unique_count_after": converged_unique_count,
                                    "LLout": prev_entry.get("LLout"),
                                    "AIC": prev_entry.get("AIC"),
                                    "BIC": prev_entry.get("BIC"),
                                    "numParams": prev_entry.get("numParams", prev_entry.get("nFreeParams")),
                                }
                            )
                        if strategy.lower() == "greedy":
                            break
                    else:
                        backend = runtime.specification.to_backend(spec_tensor)
                        apollo_spec = generator.build_apollo_specification(backend)
                        meta = {
                            "attempt_found": attempt_idx,
                            "episode_length": ep_len,
                            "action_indices": action_indices,
                            "rollout_dur": rollout_dur,
                        }
                        batch_candidates.append((apollo_spec, meta))
                        batch_keys.add(spec_key)
                        print(f"Delphos specifies {spec_key} for Apollo estimation")

                        if converged_unique_count + len(batch_candidates) >= target_n_models:
                            break

                if not batch_candidates:
                    break

                # B. Parallel Apollo estimation across workers
                print(f"Estimating {len(batch_candidates)} specifications in parallel using {n_workers} workers...")
                futures = [
                    executor.submit(
                        _evaluate_specification_worker,
                        runtime.task,
                        apollo_spec,
                        False,
                        None,
                        3,
                        save,
                        output_directory,
                    )
                    for apollo_spec, _ in batch_candidates
                ]

                batch_records = []
                for future, (apollo_spec, meta) in zip(futures, batch_candidates):
                    record = future.result()
                    batch_records.append((record, apollo_spec, meta))

                # Simulate parallel worker makespan for the batch
                effective_w = min(n_workers, len(batch_records))
                worker_loads = [0.0] * effective_w
                for rec, _, _ in batch_records:
                    t_est = float(rec.get("timeTaken", 1.0)) if pd.notna(rec.get("timeTaken")) else 1.0
                    w_idx = int(np.argmin(worker_loads))
                    worker_loads[w_idx] += t_est

                batch_parallel_est_dur = max(worker_loads) if worker_loads else 0.0
                batch_rollout_dur = sum(meta["rollout_dur"] for _, _, meta in batch_records)
                cum_simulated_seconds += (batch_parallel_est_dur + batch_rollout_dur)
                cum_cpu_seconds += sum(float(rec.get("timeTaken", 1.0)) for rec, _, _ in batch_records if pd.notna(rec.get("timeTaken")))

                for record, apollo_spec, meta in batch_records:
                    spec_key = apollo_spec.specification_key
                    reward = float(record.get("reward", NON_CONVERGED_REWARD))
                    is_converged = bool(record.get("is_converged", False))
                    was_cached = bool(record.get("was_cached", False))

                    if was_cached:
                        cached_count += 1
                    else:
                        unseen_count += 1

                    model_entry: dict[str, Any] = {
                        "task_id": int(runtime.task.id),
                        "task_name": str(runtime.task.name),
                        "specification_key": spec_key,
                        "reward": reward,
                        "is_converged": is_converged,
                        "search_strategy": strategy,
                        "attempt_found": meta["attempt_found"],
                        "episode_length": meta["episode_length"],
                    }
                    for k, v in record.items():
                        if k not in model_entry:
                            model_entry[k] = v

                    unique_models[spec_key] = model_entry

                    if is_converged:
                        converged_unique_count += 1

                    if return_attempt_log:
                        attempt_records.append(
                            {
                                "task_id": int(runtime.task.id),
                                "task_name": str(runtime.task.name),
                                "specification_key": spec_key,
                                "reward": reward,
                                "episode_length": meta["episode_length"],
                                "search_strategy": strategy,
                                "attempt_index": meta["attempt_found"],
                                "is_unique": True,
                                "was_cached": was_cached,
                                "is_unseen": not was_cached,
                                "timeTaken": float(record.get("timeTaken", 0.0)),
                                "cum_simulated_seconds": round(cum_simulated_seconds, 3),
                                "cum_wall_seconds": round(time.time() - start_time, 3),
                                "is_converged": is_converged,
                                "converged_unique_count_before": converged_unique_count - (1 if is_converged else 0),
                                "converged_unique_count_after": converged_unique_count,
                                "LLout": record.get("LLout"),
                                "AIC": record.get("AIC"),
                                "BIC": record.get("BIC"),
                                "numParams": record.get("numParams", record.get("nFreeParams")),
                            }
                        )

                if strategy.lower() == "greedy":
                    print("Greedy strategy completed its deterministic rollout (1 model). Stopping search.")
                    break

    finally:
        trainer.agent.load_state_dict(agent_backup)
        if local_buffer is not None:
            trainer.replay_buffer = local_buffer
        if was_training:
            trainer.agent.train()
        else:
            trainer.agent.eval()

    elapsed_wall_time = time.time() - start_time
    if time_exceeded():
        print(f"\nTime limit reached ({cum_simulated_seconds:.1f}s simulated / {elapsed_wall_time:.1f}s wall / {max_time_seconds:.1f}s limit). Proceeding to Pareto front and held-out evaluation...")

    # 3. Assemble results DataFrame & Pareto front extraction
    results_df = pd.DataFrame(list(unique_models.values()))
    if not results_df.empty:
        results_df = compute_pareto_front(
            results_df,
            complexity_col="numParams",
            performance_col="NLL",
            pareto_only=False,
        )

    results_df.attrs["elapsed_seconds"] = round(cum_simulated_seconds if time_mode == "simulated" else elapsed_wall_time, 2)
    results_df.attrs["elapsed_simulated_seconds"] = round(cum_simulated_seconds, 2)
    results_df.attrs["elapsed_wall_seconds"] = round(elapsed_wall_time, 2)
    results_df.attrs["total_cpu_seconds"] = round(cum_cpu_seconds, 2)
    results_df.attrs["unseen_models_estimated"] = unseen_count
    results_df.attrs["cached_models_retrieved"] = cached_count
    results_df.attrs["time_mode"] = time_mode
    results_df.attrs["attempts"] = attempts
    results_df.attrs["converged_unique_models"] = converged_unique_count
    results_df.attrs["target_converged_models"] = n_models
    results_df.attrs["max_attempts"] = max_attempts
    results_df.attrs["max_time_seconds"] = max_time_seconds
    results_df.attrs["max_time_hours"] = max_time_hours
    results_df.attrs["stopped_by_time"] = time_exceeded()
    results_df.attrs["train_task"] = train_task
    results_df.attrs["test_task"] = test_task
    results_df.attrs["runtime"] = runtime

    if return_attempt_log:
        attempts_df = pd.DataFrame(attempt_records)
        return results_df, attempts_df

    return results_df


# =============================================================================
# 7. Slicing Trajectories by Budget
# =============================================================================

def slice_zero_shot_run(
    results_df: pd.DataFrame,
    attempts_df: pd.DataFrame,
    max_time_seconds: Optional[float] = None,
    max_converged_models: Optional[int] = None,
    time_col: str = "cum_simulated_seconds",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Slice a completed zero-shot trajectory at a given time or model budget.

    Re-extracts the in-sample Pareto front strictly over models discovered within
    the budget threshold.

    Args:
        results_df (pd.DataFrame): Unique model results from run_zero_shot_inference.
        attempts_df (pd.DataFrame): Attempt log from run_zero_shot_inference.
        max_time_seconds (Optional[float]): Time cutoff in seconds (using time_col).
        max_converged_models (Optional[int]): Cutoff based on converged model count.
        time_col (str): Column used for time threshold (default: 'cum_simulated_seconds').

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: (sliced_results_df, sliced_attempts_df).
    """
    if attempts_df.empty or results_df.empty:
        return results_df.copy(), attempts_df.copy()

    sliced_att = attempts_df.copy()
    if max_time_seconds is not None:
        if time_col in sliced_att.columns:
            sliced_att = sliced_att[sliced_att[time_col] <= max_time_seconds].copy()
    elif max_converged_models is not None:
        if "converged_unique_count_after" in sliced_att.columns:
            sliced_att = sliced_att[sliced_att["converged_unique_count_after"] <= max_converged_models].copy()

    if sliced_att.empty:
        sliced_att = attempts_df.iloc[:1].copy()

    valid_keys = set(sliced_att["specification_key"].dropna().unique())
    key_col = "specification_key" if "specification_key" in results_df.columns else "specification"
    sliced_res = results_df[results_df[key_col].isin(valid_keys)].copy()

    if not sliced_res.empty:
        sliced_res = compute_pareto_front(
            sliced_res,
            complexity_col="numParams",
            performance_col="NLL",
            pareto_only=False,
        )

    sliced_res.attrs = dict(results_df.attrs)
    if not sliced_att.empty and time_col in sliced_att.columns:
        sliced_res.attrs["elapsed_simulated_seconds"] = round(float(sliced_att[time_col].iloc[-1]), 2)
        sliced_res.attrs["elapsed_seconds"] = sliced_res.attrs["elapsed_simulated_seconds"]
    sliced_res.attrs["attempts"] = len(sliced_att)
    sliced_res.attrs["converged_unique_models"] = int(sliced_res.get("is_converged", False).sum())
    sliced_res.attrs["max_time_seconds"] = max_time_seconds
    sliced_res.attrs["target_converged_models"] = max_converged_models

    return sliced_res, sliced_att
