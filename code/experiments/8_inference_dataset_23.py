"""
code/experiments/8_inference_dataset_23.py

Zero-shot and few-shot inference pipeline for dataset_23:
  - Case A (zero_shot): Uses pre-trained checkpoint weights frozen with
    dataset_23/dataset.yaml, Boltzmann (T=0.05), n_models,
    80/20 respondent-grouped split, Pareto extraction, and 20% OOS evaluation.

  - Case B.1 (few_shot_base): Uses dataset_23/dataset.yaml, loads
    pre-trained weights, fine-tunes all weights (`fine_tune_all`) on the 80%
    train split for `adaptation_rounds`, saves the adapted checkpoint, and runs
    Boltzmann (T=0.05, n_models) Pareto search + 20% OOS evaluation.
    
  - Case B.2 (few_shot_extended): Uses dataset_23/dataset_extended.yaml
    (adds covariates id 8..18), loads pre-trained weights via `load_mode="transfer"`
    (partial loading + random init for expanded layers), fine-tunes all weights
    on the 80% train split for `adaptation_rounds`, saves the adapted checkpoint,
    and runs Boltzmann (T=0.05, n_models) Pareto search + 20% OOS evaluation.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.delphos import Delphos
from agent.encoder import ZStateConfig
from agent.replay_buffer import make_replay_buffer
from env.apollo.estimator import run_apollo_estimation, run_apollo_ll_evaluation
from env.apollo.generator import ApolloGenerator
from inference import (
    evaluate_pareto_held_out,
    run_zero_shot_inference,
    split_task_dataset,
)
from inference.inference_zero_shot_learning import spec_key_to_apollo_spec
from inference.inference_utils import (
    generate_episode_with_strategy,
    load_all_tasks,
    save_inference_run,
    setup_inference_trainer,
)
from mdp.action import ActionSpace
from mdp.runtime import build_runtimes
from mdp.state import Specification, Term
from mdp.task import Task
from trainer.trainer import Trainer
from inference.utils import plot_two_sided_pareto
import matplotlib.pyplot as plt


DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "checkpoints" / "20_datasets" / "MT_Delphos_20_datasets_seed_123" / "latest_checkpoint.pt"
)
DATASET_23_DIR = PROJECT_ROOT / "dataset" / "dataset_23"
YAML_BASE = DATASET_23_DIR / "dataset.yaml"
YAML_EXTENDED = DATASET_23_DIR / "dataset_extended.yaml"
OUTPUT_ROOT = PROJECT_ROOT / "inference" / "dataset_23"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dataset_baselines(yaml_paths: list[Path], recompute: bool = False) -> None:
    """
    Compute n_obs, ll_null, and ll_linear (ASC + linear generic time + linear
    generic cost) with Apollo if missing in dataset.yaml / dataset_extended.yaml.
    """
    with open(yaml_paths[0], "r", encoding="utf-8") as f:
        primary_cfg = yaml.safe_load(f)

    csv_path = (yaml_paths[0].parent / primary_cfg["path_choice_dataset"]).resolve()
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Choice dataset CSV not found at {csv_path}. "
            "Place choice_data.csv inside dataset/dataset_23/ before running."
        )

    needs_compute = recompute or any(
        primary_cfg.get(k) is None for k in ("n_obs", "ll_null", "ll_linear")
    )
    if not needs_compute:
        return

    print(f"Computing n_obs, ll_null, and ll_linear from {csv_path.name} using Apollo...")
    n_obs = len(pd.read_csv(csv_path))

    # Build a temporary Task with dummy baselines so ApolloGenerator/estimator can run
    temp_cfg = dict(primary_cfg)
    temp_cfg["n_obs"] = n_obs
    temp_cfg["ll_null"] = -1.0
    temp_cfg["ll_linear"] = -1.0
    temp_task = Task.from_dict(id=22, config=temp_cfg, yaml_path=yaml_paths[0])

    # Linear-additive baseline specification: ASC (1), linear generic time (2), linear generic cost (3)
    baseline_terms = [
        Term(attribute_id=1, transform_id=1, taste_id=1, covariate_id=0),
        Term(attribute_id=2, transform_id=1, taste_id=1, covariate_id=0),
        Term(attribute_id=3, transform_id=1, taste_id=1, covariate_id=0),
    ]
    backend = {
        "rows": [
            {
                "att_id": t.attribute_id,
                "trans_id": t.transform_id,
                "taste_id": t.taste_id,
                "cov_id": t.covariate_id,
            }
            for t in baseline_terms
        ],
        "key": "baseline_linear",
        "attribute_ids": [t.attribute_id for t in baseline_terms],
        "transformation_ids": [t.transform_id for t in baseline_terms],
        "taste_ids": [t.taste_id for t in baseline_terms],
        "covariate_ids": [t.covariate_id for t in baseline_terms],
    }
    apollo_spec = ApolloGenerator(temp_task).build_apollo_specification(backend)
    with tempfile.TemporaryDirectory() as tmp_dir:
        summary = run_apollo_estimation(
            task=temp_task,
            apollo_specification=apollo_spec,
            output_directory=Path(tmp_dir),
            info=False,
            save=False,
            save_summary_file=False,
        )

    ll_null = float(summary["LL0"].iloc[0])
    ll_linear = float(summary["LLout"].iloc[0])
    print(f"  Computed baselines -> n_obs={n_obs}, ll_null={ll_null:.4f}, ll_linear={ll_linear:.4f}")

    for yp in yaml_paths:
        if not yp.exists():
            continue
        with open(yp, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        cfg["n_obs"] = int(n_obs)
        cfg["ll_null"] = ll_null
        cfg["ll_linear"] = ll_linear
        with open(yp, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        print(f"  Updated {yp}")


def run_pareto_and_oos(
    trainer: Trainer,
    train_task: Task,
    test_task: Task,
    output_dir: Path,
    checkpoint_path: Path,
    n_models: int,
    max_attempts: int | None,
    temperature: float,
    n_workers: int,
    extra_metadata: dict,
    time_limit: float | None,
) -> None:
    """Run Boltzmann search on train_task, evaluate Pareto front on test_task, and save."""
    results_df, attempts_df = run_zero_shot_inference(
        trainer=trainer,
        task=train_task,
        n_models=n_models,
        max_attempts=max_attempts,
        max_time_seconds=time_limit,
        strategy="boltzmann",
        temperature=temperature,
        n_workers=n_workers,
        split_dataset=False,
        return_attempt_log=True,
    )

    if results_df.empty:
        print("WARNING: No successfully estimated models.")
        pareto_df = results_df.copy()
    else:
        pareto_df = results_df.loc[
            results_df["is_pareto"].fillna(False).astype(bool)
        ].copy()
    held_out_df = None
    if not pareto_df.empty:
        print(f"Evaluating {len(pareto_df)} Pareto model(s) on held-out 20% test split...")
        held_out_df = evaluate_pareto_held_out(
            pareto_df=pareto_df,
            test_task=test_task,
            runtime=results_df.attrs["runtime"],
            n_workers=n_workers,
            train_task=train_task,
        )

    save_inference_run(
        results_df=results_df,
        held_out_df=held_out_df,
        attempts_df=attempts_df,
        checkpoint_path=checkpoint_path,
        output_dir=output_dir,
        task_name=train_task.name,
        strategy="boltzmann",
        extra_metadata=extra_metadata,
    )

    if not pareto_df.empty:
        estimate_pareto_final_specifications(
            pareto_df=pareto_df,
            runtime=results_df.attrs["runtime"],
            train_task=train_task,
            test_task=test_task,
            case_name=output_dir.name,
        )

    import importlib.util
    import matplotlib.pyplot as plt

    utils_spec = importlib.util.spec_from_file_location(
        "manuscript_inference_utils", PROJECT_ROOT / "inference" / "utils.py"
    )
    manuscript_utils = importlib.util.module_from_spec(utils_spec)
    utils_spec.loader.exec_module(manuscript_utils)

    fig, _ = manuscript_utils.plot_two_sided_pareto(
        task_name=f"Dataset 23 ({output_dir.name})",
        curriculum_scales=[20],
        run_dir=output_dir,
        show_candidates=True,
        output_stem=f"pareto_two_sided_{output_dir.name}",
        figures_dir=output_dir,
        show_best_model=False,
        show_legend=False,
    )
    plt.close(fig)


def estimate_pareto_final_specifications(
    pareto_df: pd.DataFrame,
    runtime,
    train_task: Task,
    test_task: Task,
    case_name: str,
) -> None:
    """Estimate all Pareto-front models on 80% train and evaluate frozen OOS-LL on 20% test."""
    final_root = PROJECT_ROOT / "inference" / "final_specifications"
    train_out_dir = final_root / f"dataset_23_{case_name}_train_80"
    test_out_dir = final_root / f"dataset_23_{case_name}_test_20"
    key_col = "specification_key" if "specification_key" in pareto_df.columns else "specification"

    for spec_key in pareto_df[key_col].dropna().astype(str).unique():
        apollo_spec = spec_key_to_apollo_spec(spec_key, runtime=runtime, task=train_task)
        _, trained_beta = run_apollo_estimation(
            task=train_task,
            apollo_specification=apollo_spec,
            output_directory=train_out_dir,
            info=False,
            save=True,
            save_summary_file=True,
            return_estimates=True,
        )
        run_apollo_ll_evaluation(
            task=test_task,
            apollo_specification=apollo_spec,
            trained_beta=trained_beta,
            output_directory=test_out_dir,
            info=False,
            save_summary_file=True,
        )


def adapt_trainer_few_shot(
    trainer: Trainer,
    train_task: Task,
    adaptation_rounds: int,
    max_adaptation_attempts: int,
    temperature: float,
    output_dir: Path,
    adapt_strategy: str = "boltzmann",
    eps_start: float = 0.5,
    eps_end: float = 0.05,
) -> dict:
    """
    Fine-tune all parameters (`fine_tune_all`) of `trainer.agent` on `train_task`
    using Boltzmann (T=temperature) episodes, then restore inference_mode and save.
    """
    runtime = trainer.add_task(task=train_task, overwrite=True)
    trainer.agent.inference_mode()
    initial_ep = generate_episode_with_strategy(
        trainer, runtime, "greedy", epsilon=0.0, temperature=temperature
    )
    initial_reward = float(initial_ep.reward)
    initial_spec = initial_ep.specification_key

    trainer.agent.set_mode("fine_tune_all")
    valid_rounds = 0
    attempts = 0
    while valid_rounds < adaptation_rounds and attempts < max_adaptation_attempts:
        if adapt_strategy == "epsilon_greedy":
            frac = min(1.0, valid_rounds / max(adaptation_rounds, 1))
            eps = eps_start + frac * (eps_end - eps_start)
            episode = generate_episode_with_strategy(
                trainer, runtime, "epsilon_greedy", epsilon=eps, temperature=temperature
            )
        else:
            episode = generate_episode_with_strategy(
                trainer, runtime, "boltzmann", epsilon=0.0, temperature=temperature
            )
        trainer.store_episode(episode)
        trainer.update_from_replay()
        if float(episode.reward) != -1.0:
            valid_rounds += 1
        attempts += 1

    trainer.agent.inference_mode()
    final_ep = generate_episode_with_strategy(
        trainer, runtime, "greedy", epsilon=0.0, temperature=temperature
    )
    final_reward = float(final_ep.reward)
    final_spec = final_ep.specification_key

    output_dir.mkdir(parents=True, exist_ok=True)
    adapted_ckpt = output_dir / "adapted_checkpoint.pt"
    trainer.save_checkpoint(adapted_ckpt, save_mode="full")

    print(
        f"  Adaptation finished: valid_rounds={valid_rounds}/{adaptation_rounds} "
        f"(attempts={attempts}, learn_steps={trainer.learn_steps})"
    )
    print(f"  Greedy initial: reward={initial_reward:.4f} spec={initial_spec}")
    print(f"  Greedy final:   reward={final_reward:.4f} spec={final_spec}")
    print(f"  Adapted checkpoint saved -> {adapted_ckpt}")

    return {
        "adaptation_mode": "fine_tune_all",
        "adaptation_rounds_completed": valid_rounds,
        "adaptation_attempts": attempts,
        "learn_steps": int(trainer.learn_steps),
        "initial_greedy_reward": initial_reward,
        "initial_greedy_spec": initial_spec,
        "final_greedy_reward": final_reward,
        "final_greedy_spec": final_spec,
        "adapted_checkpoint": str(adapted_ckpt),
    }


def run_case_a_zero_shot(args: argparse.Namespace) -> None:
    print("\n" + "=" * 70)
    print("CASE A: ZERO-SHOT INFERENCE (Catalogue IDs 1..7, Frozen Weights)")
    print("=" * 70)
    trainer, _, _ = setup_inference_trainer(
        checkpoint_path=args.checkpoint,
        linear_additive=True,
        device=args.device,
        seed=args.seed,
        project_root=PROJECT_ROOT,
    )
    task = Task.from_yaml(22, YAML_BASE)
    out_dir = OUTPUT_ROOT / "zero_shot"

    results_df, attempts_df = run_zero_shot_inference(
        trainer=trainer,
        task=task,
        n_models=args.n_models,
        max_attempts=args.max_attempts,
        max_time_seconds=args.time_limit,
        strategy="boltzmann",
        temperature=args.temperature,
        n_workers=args.n_workers,
        split_dataset=True,
        split_ratio=0.8,
        split_seed=args.seed,
        return_attempt_log=True,
    )
    if results_df.empty:
        print("WARNING: No successfully estimated models.")
        pareto_df = results_df.copy()
    else:
        pareto_df = results_df.loc[
            results_df["is_pareto"].fillna(False).astype(bool)
        ].copy()
    held_out_df = None
    if not pareto_df.empty:
        print(f"Evaluating {len(pareto_df)} Pareto model(s) on held-out 20% test split...")
        held_out_df = evaluate_pareto_held_out(
            pareto_df=pareto_df,
            test_task=results_df.attrs["test_task"],
            runtime=results_df.attrs["runtime"],
            n_workers=args.n_workers,
            train_task=results_df.attrs["train_task"],
        )

    save_inference_run(
        results_df=results_df,
        held_out_df=held_out_df,
        attempts_df=attempts_df,
        checkpoint_path=args.checkpoint,
        output_dir=out_dir,
        task_name=task.name,
        strategy="boltzmann",
        extra_metadata={"case": "zero_shot", "temperature": args.temperature, "n_models": args.n_models},
    )


def run_case_b1_few_shot_base(args: argparse.Namespace) -> None:
    print("\n" + "=" * 70)
    print("CASE B.1: FEW-SHOT FINE-TUNING (Catalogue IDs 1..7, fine_tune_all)")
    print("=" * 70)
    trainer, _, _ = setup_inference_trainer(
        checkpoint_path=args.checkpoint,
        linear_additive=True,
        device=args.device,
        seed=args.seed,
        project_root=PROJECT_ROOT,
    )
    trainer.batch_size = args.batch_size
    trainer.replay_buffer = make_replay_buffer(10_000, "uniform")

    task = Task.from_yaml(22, YAML_BASE)
    train_task, test_task = split_task_dataset(task, train_ratio=0.8, seed=args.seed, overwrite=False)
    out_dir = OUTPUT_ROOT / "few_shot_base"

    adapt_meta = adapt_trainer_few_shot(
        trainer=trainer,
        train_task=train_task,
        adaptation_rounds=args.adaptation_rounds,
        max_adaptation_attempts=args.max_adaptation_attempts,
        temperature=args.temperature,
        output_dir=out_dir,
        adapt_strategy="epsilon_greedy",
        eps_start=args.eps_start,
        eps_end=args.eps_end,
    )
    adapt_meta.update({"case": "few_shot_base", "temperature": args.temperature, "n_models": args.n_models})

    run_pareto_and_oos(
        trainer=trainer,
        train_task=train_task,
        test_task=test_task,
        output_dir=out_dir,
        checkpoint_path=args.checkpoint,
        n_models=args.n_models,
        max_attempts=args.max_attempts,
        time_limit=args.time_limit,
        temperature=args.temperature,
        n_workers=args.n_workers,
        extra_metadata=adapt_meta,
    )


def run_case_b2_few_shot_extended(args: argparse.Namespace) -> None:
    print("\n" + "=" * 70)
    print("CASE B.2: FEW-SHOT TRANSFER + EXTENDED CATALOGUE (IDs 8+, fine_tune_all)")
    print("=" * 70)
    base_tasks = [t for t in load_all_tasks(PROJECT_ROOT) if t.yaml_path.resolve() != YAML_BASE.resolve()]
    ext_task = Task.from_yaml(len(base_tasks), YAML_EXTENDED)
    all_ext_tasks = base_tasks + [ext_task]

    _, catalogue = build_runtimes(all_ext_tasks, linear_additive=True, device=args.device)
    spec_mgr = Specification(catalogue=catalogue, device=args.device)
    action_space = ActionSpace(ext_task, catalogue, spec_mgr, linear_additive=True, device=args.device)

    print(
        f"Extended Catalogue -> K={catalogue.n_attributes}, C={catalogue.n_covariates}, "
        f"context_dim={catalogue.context_dim}, num_actions={action_space.n_actions}"
    )

    agent = Delphos(
        num_actions=action_space.n_actions,
        z_cfg=ZStateConfig.from_catalogue(catalogue),
        device=args.device,
    )
    trainer = Trainer(
        agent=agent,
        runtimes={},
        catalogue=catalogue,
        linear_additive=True,
        replay_buffer=make_replay_buffer(10_000, "uniform"),
        batch_size=args.batch_size,
        horizon_kappa=2.0,
        seed=args.seed,
        checkpoint_dir=None,
    )

    load_meta = trainer.load_checkpoint(args.checkpoint, load_mode="transfer")
    # Sync target_net with the partially loaded + randomly initialized policy_net
    trainer.agent.target_net.load_state_dict(trainer.agent.policy_net.state_dict())
    print(f"Partial transfer load complete: {load_meta.get('agent', {})}")

    train_task, test_task = split_task_dataset(ext_task, train_ratio=0.8, seed=args.seed, overwrite=False)
    out_dir = OUTPUT_ROOT / "few_shot_extended"

    adapt_meta = adapt_trainer_few_shot(
        trainer=trainer,
        train_task=train_task,
        adaptation_rounds=args.adaptation_rounds,
        max_adaptation_attempts=args.max_adaptation_attempts,
        temperature=args.temperature,
        output_dir=out_dir,
        adapt_strategy="epsilon_greedy",
        eps_start=args.eps_start,
        eps_end=args.eps_end,
    )
    adapt_meta.update(
        {
            "case": "few_shot_extended",
            "temperature": args.temperature,
            "n_models": args.n_models,
            "extended_catalogue_covariates": catalogue.n_covariates,
            "extended_num_actions": action_space.n_actions,
        }
    )

    run_pareto_and_oos(
        trainer=trainer,
        train_task=train_task,
        test_task=test_task,
        output_dir=out_dir,
        checkpoint_path=args.checkpoint,
        n_models=args.n_models,
        max_attempts=args.max_attempts,
        temperature=args.temperature,
        n_workers=args.n_workers,
        time_limit=args.time_limit,
        extra_metadata=adapt_meta,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run zero-shot and few-shot (base + extended catalogue) inference on dataset_23."
    )
    parser.add_argument(
        "--mode",
        choices=["all", "zero_shot", "few_shot_base", "few_shot_extended"],
        default="all",
        help="Which inference pipeline(s) to execute.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Path to pre-trained Delphos checkpoint.",
    )
    parser.add_argument(
        "--n-models",
        type=int,
        default=400,
        help="Target converged unique models for Pareto search."
    )

    parser.add_argument(
        "--max-attempts",
        type=float,
        default=float("inf"),
        help="Maximum proposal attempts during Pareto search."
    )

    parser.add_argument(
    "--time-limit",
    type=float,
    default=None,
    help="Maximum inference time in seconds. Default: unlimited."
)
    parser.add_argument("--adaptation-rounds", type=int, default=50, help="Valid adaptation episodes for few-shot.")
    parser.add_argument("--max-adaptation-attempts", type=int, default=300, help="Max adaptation attempts.")
    parser.add_argument("--temperature", type=float, default=0.05, help="Boltzmann temperature (default: 0.05).")
    parser.add_argument("--eps-start", type=float, default=0.5, help="Initial epsilon for Case B2 few-shot decay.")
    parser.add_argument("--eps-end", type=float, default=0.05, help="Final epsilon for Case B2 few-shot decay.")
    parser.add_argument("--batch-size", type=int, default=16, help="Replay batch size during few-shot adaptation.")
    parser.add_argument("--n-workers", type=int, default=4, help="Parallel Apollo estimation workers.")
    parser.add_argument("--seed", type=int, default=42, help="Reproducibility seed.")
    parser.add_argument("--device", type=str, default="cpu", help="PyTorch device.")
    parser.add_argument(
        "--recompute-baselines",
        action="store_true",
        help="Force recomputing n_obs, ll_null, and ll_linear from choice_data.csv.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_attempts is not None and args.max_attempts <= 0:
        args.max_attempts = None
    set_seed(args.seed)
    ensure_dataset_baselines([YAML_BASE, YAML_EXTENDED], recompute=args.recompute_baselines)

    if args.mode in ("all", "zero_shot"):
        run_case_a_zero_shot(args)
    if args.mode in ("all", "few_shot_base"):
        run_case_b1_few_shot_base(args)
    if args.mode in ("all", "few_shot_extended"):
        run_case_b2_few_shot_extended(args)


if __name__ == "__main__":
    main()
