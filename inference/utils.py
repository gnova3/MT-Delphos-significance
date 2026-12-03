"""
utils.py - Inference analysis utilities for Delphos.

Shared routines for compiling raw run summaries, parameter formatting,
metric aggregation, and dual-format table exports (CSV and LaTeX).
"""

import json
import re
from pathlib import Path
from typing import Optional, Tuple, Union
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Core paths defined explicitly at module top
BASE_DIR = Path(__file__).resolve().parent
SWISSMETRO_DIR = BASE_DIR / "swissmetro"
DECISIONS_DIR = BASE_DIR / "decisions"
DATA_PATH = BASE_DIR / "tables" / "policy_selection" / "hyperparameter_analysis.csv"
TABLES_DIR = BASE_DIR / "tables" / "policy_selection"
PAPER_TABLES_DIR = BASE_DIR / "Paper" / "tables"
FIGURES_DIR = BASE_DIR / "figures"
PAPER_IMG_DIR = BASE_DIR / "img"

# Standardised budget mappings and orderings
BUDGET_MAP = {
    ("models", 100.0): "100 models",
    ("models", 200.0): "200 models",
    ("models", 400.0): "400 models",
    ("time", 300.0): "5 min",
    ("time", 600.0): "10 min",
    ("time", 900.0): "15 min",
    ("time", 1200.0): "20 min",
}

BUDGET_ORDER = [
    "100 models",
    "200 models",
    "400 models",
    "5 min",
    "10 min",
    "15 min",
    "20 min",
]

POLICY_ORDER = [5, 10, 15, 20]

STRATEGY_ORDER = ["boltzmann", "stochastic", "topk", "greedy"]

STRATEGY_CHAMPIONS = {
    "boltzmann": "tau=0.05",
    "stochastic": "eps=0.30",
    "topk": "k=10, tau=0.50",
    "greedy": "Deterministic",
}


def format_config(row: pd.Series) -> str:
    """Format configuration parameters into clean, readable string representation."""
    strat = row["strategy"]
    if strat == "boltzmann":
        return f"tau={row['temperature']:.2f}"
    if strat == "stochastic":
        return f"eps={row['epsilon']:.2f}"
    if strat == "topk":
        top_k = int(row["top_k"])
        temp = row["temperature"]
        return f"k={top_k}, tau={temp:.2f}"
    return "Deterministic" if strat == "greedy" else "Default"


def compile_hyperparameter_analysis(
    swissmetro_dir: Path = SWISSMETRO_DIR,
    decisions_dir: Path = DECISIONS_DIR,
    output_path: Path = DATA_PATH,
) -> pd.DataFrame:
    """
    Compile hyperparameter_analysis.csv by scanning individual run directories
    in swissmetro/ and decisions/ following the experimental nomenclature.
    """
    records = []
    task_dirs = [("swissmetro", swissmetro_dir), ("decisions", decisions_dir)]

    for task_name, task_dir in task_dirs:
        if not task_dir.exists():
            continue
        for run_dir in sorted(task_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            summary_path = run_dir / "inference_summary.json"
            if not summary_path.exists():
                continue
            try:
                with open(summary_path, "r") as f:
                    entry = json.load(f)
                entry["folder_name"] = run_dir.name
                entry["task_name"] = task_name

                # Ensure nomenclature-consistent curriculum dataset level
                if "n_training_datasets" not in entry or pd.isna(entry["n_training_datasets"]):
                    match = re.search(r"ds(\d+)", run_dir.name)
                    if match:
                        entry["n_training_datasets"] = int(match.group(1))

                records.append(entry)
            except Exception:
                continue

    if not records:
        # Fallback to existing CSV if raw run folders are unavailable
        if output_path.exists():
            return load_inference_dataset(output_path)
        raise FileNotFoundError(
            f"No inference_summary.json files found in {swissmetro_dir} or {decisions_dir}."
        )

    df = pd.DataFrame(records)

    numeric_cols = [
        "n_training_datasets", "best_train_LLout", "best_test_LLout",
        "pareto_models", "converged_models", "unique_models", "attempts_used",
        "elapsed_seconds", "elapsed_wall_seconds", "wall_time_seconds",
        "temperature", "epsilon", "top_k", "budget_value", "seed"
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Save compiled master grid
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    # Standardise labels for immediate analysis
    df["task_name"] = df["task_name"].str.lower()
    df["budget_clean"] = df.apply(lambda r: BUDGET_MAP.get((r["budget_type"], r["budget_value"])), axis=1)
    df = df.dropna(subset=["budget_clean"])
    df["config_clean"] = df.apply(format_config, axis=1)
    return df


def load_inference_dataset(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load and preprocess hyperparameter_analysis.csv with standardized budget and config labels."""
    if not data_path.exists():
        return compile_hyperparameter_analysis(output_path=data_path)
    df = pd.read_csv(data_path)
    df["task_name"] = df["task_name"].str.lower()
    df["budget_clean"] = df.apply(lambda r: BUDGET_MAP.get((r["budget_type"], r["budget_value"])), axis=1)
    df = df.dropna(subset=["budget_clean"])
    df["config_clean"] = df.apply(format_config, axis=1)
    return df


def save_table(table_df: pd.DataFrame, filename_stem: str) -> None:
    """Export dataframe to CSV and LaTeX in tables and Paper/tables directories."""
    for d in (TABLES_DIR, PAPER_TABLES_DIR):
        if d.parent.exists() or d == TABLES_DIR:
            d.mkdir(parents=True, exist_ok=True)
            table_df.to_csv(d / f"{filename_stem}.csv", index=False)
            table_df.to_latex(d / f"{filename_stem}.tex", index=False)
            if filename_stem == "5_boltzmman":
                table_df.to_csv(d / "5_boltzmann.csv", index=False)
                table_df.to_latex(d / "5_boltzmann.tex", index=False)
            elif filename_stem == "6_swissmetro__scaling":
                table_df.to_csv(d / "6_swissmetro_curriculum_scaling.csv", index=False)
                table_df.to_latex(d / "6_swissmetro_curriculum_scaling.tex", index=False)
                table_df.to_csv(d / "6_swissmetro_scaling.csv", index=False)
                table_df.to_latex(d / "6_swissmetro_scaling.tex", index=False)
            elif filename_stem == "7_decisions_scaling":
                table_df.to_csv(d / "7_decisions_curriculum_scaling.csv", index=False)
                table_df.to_latex(d / "7_decisions_curriculum_scaling.tex", index=False)
            elif filename_stem == "8_scaling_summary":
                table_df.to_csv(d / "8_curriculum_scaling_summary.csv", index=False)
                table_df.to_latex(d / "8_curriculum_scaling_summary.tex", index=False)
            elif filename_stem in ["9_policy_budget_scaling", "9_policy_budget"]:
                table_df.to_csv(d / "9_policy_budget_scaling.csv", index=False)
                table_df.to_latex(d / "9_policy_budget_scaling.tex", index=False)
                table_df.to_csv(d / "9_policy_budget.csv", index=False)
                table_df.to_latex(d / "9_policy_budget.tex", index=False)


def build_hyperparameter_table(df_task: pd.DataFrame) -> pd.DataFrame:
    """Ranks all 18 hyperparameter settings aggregated across all computational budgets."""
    agg = df_task.groupby(["strategy", "config_clean"]).agg(
        oos_mean=("best_test_LLout", "mean"),
        oos_std=("best_test_LLout", "std"),
        pareto_mean=("pareto_models", "mean"),
        pareto_std=("pareto_models", "std"),
        conv_mean=("converged_models", "mean"),
        conv_std=("converged_models", "std"),
        time_mean=("elapsed_wall_seconds", "mean")
    ).reset_index()

    agg["s_sort"] = agg["strategy"].map({s: i for i, s in enumerate(STRATEGY_ORDER)})
    agg = agg.sort_values(by=["s_sort", "config_clean"])

    return pd.DataFrame({
        "Strategy": agg["strategy"].str.capitalize(),
        "Config": agg["config_clean"],
        "OOS-LL (𝜇±𝜎)": agg.apply(lambda r: f"{r['oos_mean']:.2f} ± {r['oos_std']:.2f}" if pd.notnull(r["oos_std"]) else f"{r['oos_mean']:.2f} ± 0.00", axis=1),
        "Pareto Models (𝜇±𝜎)": agg.apply(lambda r: f"{r['pareto_mean']:.0f} ± {r['pareto_std']:.0f}" if pd.notnull(r["pareto_std"]) else f"{r['pareto_mean']:.0f} ± 0", axis=1),
        "Conv. models (𝜇±𝜎)": agg.apply(lambda r: f"{r['conv_mean']:.0f} ± {r['conv_std']:.0f}" if pd.notnull(r["conv_std"]) else f"{r['conv_mean']:.0f} ± 0", axis=1),
        "Wall Time (s)": agg["time_mean"].map(lambda x: f"{x:.1f}")
    })


def build_budget_champions_table(df_task: pd.DataFrame) -> pd.DataFrame:
    """Compares the 4 strategy champions across budget tiers."""
    is_champ = df_task.apply(lambda r: STRATEGY_CHAMPIONS.get(r["strategy"]) == r["config_clean"], axis=1)
    df_champs = df_task[is_champ]

    agg = df_champs.groupby(["budget_clean", "strategy", "config_clean"]).agg(
        oos_mean=("best_test_LLout", "mean"),
        oos_std=("best_test_LLout", "std"),
        pareto_mean=("pareto_models", "mean"),
        pareto_std=("pareto_models", "std"),
        conv_mean=("converged_models", "mean"),
        conv_std=("converged_models", "std"),
        time_mean=("elapsed_wall_seconds", "mean")
    ).reset_index()

    agg["b_sort"] = agg["budget_clean"].map({b: i for i, b in enumerate(BUDGET_ORDER)})
    agg["s_sort"] = agg["strategy"].map({s: i for i, s in enumerate(STRATEGY_ORDER)})
    agg = agg.sort_values(by=["b_sort", "s_sort"])

    return pd.DataFrame({
        "Budget": agg["budget_clean"],
        "Strategy": agg["strategy"].str.capitalize(),
        "Champion Config": agg["config_clean"],
        "OOS-LL (𝜇±𝜎)": agg.apply(lambda r: f"{r['oos_mean']:.2f} ± {r['oos_std']:.2f}" if pd.notnull(r["oos_std"]) else f"{r['oos_mean']:.2f} ± 0.00", axis=1),
        "Pareto Models (𝜇±𝜎)": agg.apply(lambda r: f"{r['pareto_mean']:.0f} ± {r['pareto_std']:.0f}" if pd.notnull(r["pareto_std"]) else f"{r['pareto_mean']:.0f} ± 0", axis=1),
        "Conv. models (𝜇±𝜎)": agg.apply(lambda r: f"{r['conv_mean']:.0f} ± {r['conv_std']:.0f}" if pd.notnull(r["conv_std"]) else f"{r['conv_mean']:.0f} ± 0", axis=1),
        "Wall Time (s)": agg["time_mean"].map(lambda x: f"{x:.1f}")
    })


def build_final_selected_table(df_all: pd.DataFrame) -> pd.DataFrame:
    """Multi-criteria performance of the selected overall champion across budgets."""
    champ_df = df_all[(df_all["strategy"] == "boltzmann") & (df_all["temperature"] == 0.05)]

    agg = champ_df.groupby(["task_name", "budget_clean"]).agg(
        oos_mean=("best_test_LLout", "mean"),
        oos_std=("best_test_LLout", "std"),
        oos_max=("best_test_LLout", "max"),
        pareto_mean=("pareto_models", "mean"),
        pareto_std=("pareto_models", "std"),
        conv_mean=("converged_models", "mean"),
        conv_std=("converged_models", "std"),
        time_mean=("elapsed_wall_seconds", "mean")
    ).reset_index()

    agg["b_sort"] = agg["budget_clean"].map({b: i for i, b in enumerate(BUDGET_ORDER)})
    agg = agg.sort_values(by=["task_name", "b_sort"])

    return pd.DataFrame({
        "Dataset": agg["task_name"].map(lambda x: "Swissmetro" if x == "swissmetro" else "Decisions"),
        "Budget": agg["budget_clean"],
        "OOS-LL (𝜇±𝜎)": agg.apply(lambda r: f"{r['oos_mean']:.2f} ± {r['oos_std']:.2f}" if pd.notnull(r["oos_std"]) else f"{r['oos_mean']:.2f} ± 0.00", axis=1),
        "Peak OOS-LL": agg["oos_max"].map(lambda x: f"{x:.2f}"),
        "Pareto Models (𝜇±𝜎)": agg.apply(lambda r: f"{r['pareto_mean']:.0f} ± {r['pareto_std']:.0f}" if pd.notnull(r["pareto_std"]) else f"{r['pareto_mean']:.0f} ± 0", axis=1),
        "Conv. models (𝜇±𝜎)": agg.apply(lambda r: f"{r['conv_mean']:.0f} ± {r['conv_std']:.0f}" if pd.notnull(r["conv_std"]) else f"{r['conv_mean']:.0f} ± 0", axis=1),
        "Wall Time (s)": agg["time_mean"].map(lambda x: f"{x:.1f}")
    })


def build_curriculum_table(df_task: pd.DataFrame) -> pd.DataFrame:
    """Evaluate pretraining curriculum scaling (5, 10, 15, 20 datasets) across budgets."""
    agg = df_task.groupby(["budget_clean", "n_training_datasets"]).agg(
        oos_min=("best_test_LLout", "min"),
        oos_mean=("best_test_LLout", "mean"),
        oos_std=("best_test_LLout", "std"),
        oos_max=("best_test_LLout", "max"),
        pareto_mean=("pareto_models", "mean"),
        pareto_std=("pareto_models", "std"),
        conv_mean=("converged_models", "mean"),
        conv_std=("converged_models", "std"),
        time_mean=("elapsed_wall_seconds", "mean")
    ).reset_index()

    agg["b_sort"] = agg["budget_clean"].map({b: i for i, b in enumerate(BUDGET_ORDER)})
    agg["p_sort"] = agg["n_training_datasets"].map({p: i for i, p in enumerate(POLICY_ORDER)})
    agg = agg.sort_values(by=["b_sort", "p_sort"])

    return pd.DataFrame({
        "Budget": agg["budget_clean"],
        "Policy": agg["n_training_datasets"].map(lambda x: f"{int(x)} datasets"),
        "OOS-LL Min": agg["oos_min"].map(lambda x: f"{x:.2f}"),
        "OOS-LL (𝜇±𝜎)": agg.apply(lambda r: f"{r['oos_mean']:.2f} ± {r['oos_std']:.2f}" if pd.notnull(r["oos_mean"]) else "N/A", axis=1),
        "OOS-LL Max": agg["oos_max"].map(lambda x: f"{x:.2f}"),
        "Pareto Models (𝜇±𝜎)": agg.apply(lambda r: f"{r['pareto_mean']:.0f} ± {r['pareto_std']:.0f}" if pd.notnull(r["pareto_std"]) else f"{r['pareto_mean']:.0f} ± 0", axis=1),
        "Conv. models (𝜇±𝜎)": agg.apply(lambda r: f"{r['conv_mean']:.0f} ± {r['conv_std']:.0f}" if pd.notnull(r["conv_std"]) else f"{r['conv_mean']:.0f} ± 0", axis=1),
        "Wall Time (s)": agg["time_mean"].map(lambda x: f"{x:.1f}")
    })


def build_marginal_summary(df_all: pd.DataFrame) -> pd.DataFrame:
    """Marginal curriculum scaling summary across all budgets for Swissmetro and Decisions."""
    agg = df_all.groupby(["task_name", "n_training_datasets"]).agg(
        oos_mean=("best_test_LLout", "mean"),
        oos_std=("best_test_LLout", "std"),
        oos_max=("best_test_LLout", "max"),
        pareto_mean=("pareto_models", "mean"),
        pareto_std=("pareto_models", "std"),
        conv_mean=("converged_models", "mean"),
        conv_std=("converged_models", "std"),
        time_mean=("elapsed_wall_seconds", "mean")
    ).reset_index()

    agg["p_sort"] = agg["n_training_datasets"].map({p: i for i, p in enumerate(POLICY_ORDER)})
    agg = agg.sort_values(by=["task_name", "p_sort"])

    return pd.DataFrame({
        "Dataset": agg["task_name"].map(lambda x: "Swissmetro" if x == "swissmetro" else "Decisions"),
        "Policy": agg["n_training_datasets"].map(lambda x: f"{int(x)} datasets"),
        "OOS-LL (𝜇±𝜎)": agg.apply(lambda r: f"{r['oos_mean']:.2f} ± {r['oos_std']:.2f}" if pd.notnull(r["oos_mean"]) else "N/A", axis=1),
        "OOS-LL Max": agg["oos_max"].map(lambda x: f"{x:.2f}"),
        "Pareto Models (𝜇±𝜎)": agg.apply(lambda r: f"{r['pareto_mean']:.0f} ± {r['pareto_std']:.0f}" if pd.notnull(r["pareto_std"]) else f"{r['pareto_mean']:.0f} ± 0", axis=1),
        "Conv. models (𝜇±𝜎)": agg.apply(lambda r: f"{r['conv_mean']:.0f} ± {r['conv_std']:.0f}" if pd.notnull(r["conv_std"]) else f"{r['conv_mean']:.0f} ± 0", axis=1),
        "Wall Time (s)": agg["time_mean"].map(lambda x: f"{x:.1f}")
    })


def build_policy_budget_table(df_all: pd.DataFrame) -> pd.DataFrame:
    """Breakdown of each curriculum training policy across computational budgets for Swissmetro and Decisions.
    Columns: Dataset | Policy | Budget | OOS-LL Min | OOS-LL (𝜇±𝜎) | OOS-LL Max | Pareto Models (𝜇±𝜎) | Conv. models (𝜇±𝜎) | Wall Time (s)
    """
    agg = df_all.groupby(["task_name", "n_training_datasets", "budget_clean"]).agg(
        oos_min=("best_test_LLout", "min"),
        oos_mean=("best_test_LLout", "mean"),
        oos_std=("best_test_LLout", "std"),
        oos_max=("best_test_LLout", "max"),
        pareto_mean=("pareto_models", "mean"),
        pareto_std=("pareto_models", "std"),
        conv_mean=("converged_models", "mean"),
        conv_std=("converged_models", "std"),
        time_mean=("elapsed_wall_seconds", "mean")
    ).reset_index()

    agg["t_sort"] = agg["task_name"].map({"swissmetro": 0, "decisions": 1})
    agg["p_sort"] = agg["n_training_datasets"].map({p: i for i, p in enumerate(POLICY_ORDER)})
    agg["b_sort"] = agg["budget_clean"].map({b: i for i, b in enumerate(BUDGET_ORDER)})
    agg = agg.sort_values(by=["t_sort", "p_sort", "b_sort"])

    return pd.DataFrame({
        "Dataset": agg["task_name"].map(lambda x: "Swissmetro" if x == "swissmetro" else "Decisions"),
        "Policy": agg["n_training_datasets"].map(lambda x: f"{int(x)} datasets"),
        "Budget": agg["budget_clean"],
        "OOS-LL Min": agg["oos_min"].map(lambda x: f"{x:.2f}"),
        "OOS-LL (𝜇±𝜎)": agg.apply(lambda r: f"{r['oos_mean']:.2f} ± {r['oos_std']:.2f}" if pd.notnull(r["oos_std"]) else f"{r['oos_mean']:.2f} ± 0.00", axis=1),
        "OOS-LL Max": agg["oos_max"].map(lambda x: f"{x:.2f}"),
        "Pareto Models (𝜇±𝜎)": agg.apply(lambda r: f"{r['pareto_mean']:.0f} ± {r['pareto_std']:.0f}" if pd.notnull(r["pareto_std"]) else f"{r['pareto_mean']:.0f} ± 0", axis=1),
        "Conv. models (𝜇±𝜎)": agg.apply(lambda r: f"{r['conv_mean']:.0f} ± {r['conv_std']:.0f}" if pd.notnull(r["conv_std"]) else f"{r['conv_mean']:.0f} ± 0", axis=1),
        "Wall Time (s)": agg["time_mean"].map(lambda x: f"{x:.1f}")
    })


# -------------------------------------------------------------
# Pareto Frontier Analysis & Visualisation Routines
# -------------------------------------------------------------

PARETO_COLORS = {
    1:  "#7f7f7f",   
    5:  "#9ebcda",   
    10: "#4eb3d3",   
    15: "#0868ac",   
    20: "#081d58",   
}

PARETO_MARKERS = {
    1: "x",
    5: "o",
    10: "^",
    15: "s",
    20: "D",
}


def build_pareto_frontier(
    df: pd.DataFrame,
    complexity_col: str = "numParams",
    performance_col: str = "negLL_in",
    maximize: bool = False,
) -> pd.DataFrame:
    """Build a non-dominated Pareto frontier from candidate specifications."""
    if df.empty:
        return pd.DataFrame()
    valid = df.dropna(subset=[complexity_col, performance_col]).copy()
    valid[complexity_col] = pd.to_numeric(valid[complexity_col], errors="coerce")
    valid[performance_col] = pd.to_numeric(valid[performance_col], errors="coerce")
    valid = valid.dropna(subset=[complexity_col, performance_col])
    if valid.empty:
        return pd.DataFrame()

    valid = valid.sort_values(
        by=[complexity_col, performance_col],
        ascending=[True, not maximize],
    )

    pareto_rows = []
    best_perf = -np.inf if maximize else np.inf
    for _, row in valid.iterrows():
        val = row[performance_col]
        if (maximize and val > best_perf) or (not maximize and val < best_perf):
            pareto_rows.append(row)
            best_perf = val

    return pd.DataFrame(pareto_rows)


def find_best_pareto_model(
    pareto_df: pd.DataFrame,
    complexity_col: str = "numParams",
    performance_col: str = "negLL_in",
    method: str = "utopia",
) -> Optional[pd.Series]:
    """
    Identify the optimal compromise Pareto model that minimises both complexity
    and negative log-likelihood simultaneously (closest to utopian point (0, 0)
    in normalised objective space).
    """
    if pareto_df.empty:
        return None
    x = pareto_df[complexity_col].values.astype(float)
    y = pareto_df[performance_col].values.astype(float)
    if method == "utopia":
        x_range = x.max() - x.min()
        y_range = y.max() - y.min()
        x_norm = (x - x.min()) / x_range if x_range > 0 else np.zeros_like(x)
        y_norm = (y - y.min()) / y_range if y_range > 0 else np.zeros_like(y)
    else:
        x_norm = x / x.max() if x.max() > 0 else np.zeros_like(x)
        y_norm = y / y.max() if y.max() > 0 else np.zeros_like(y)
    dist = np.sqrt(x_norm**2 + y_norm**2)
    return pareto_df.iloc[np.argmin(dist)]


def find_champion_seed(
    task_dir: Path,
    n_datasets: int = 20,
    strategy: str = "boltzmann",
    temp: float = 0.05,
    budget: Optional[str] = "time20m",
) -> Tuple[Optional[int], Optional[Path]]:
    """
    Identify the single search run / seed that contains the best performing model
    (highest peak OOS-LL from pareto_held_out.csv or lowest in-sample negative log-likelihood).
    """
    pattern = f"ds{n_datasets:02d}_{strategy}_*seed_*"
    runs = [r for r in task_dir.glob(pattern) if r.is_dir()]
    if strategy == "boltzmann":
        runs = [r for r in runs if f"temp{temp:.2f}" in r.name]
    if budget is not None:
        runs = [r for r in runs if budget in r.name]

    best_seed = None
    best_score = -np.inf
    best_run = None

    for r in sorted(runs):
        seed_str = r.name.split("_seed_")[-1]
        try:
            s_val = int(seed_str)
        except ValueError:
            continue

        held_out_file = r / "pareto_held_out.csv"
        if held_out_file.exists():
            try:
                df_ph = pd.read_csv(held_out_file)
                if "LLout_test" in df_ph.columns and df_ph["LLout_test"].notnull().any():
                    score = float(df_ph["LLout_test"].max())
                elif "maximum" in df_ph.columns:
                    score = float(df_ph["maximum"].max())
                else:
                    score = -np.inf
            except Exception:
                score = -np.inf
        else:
            zs_file = r / "zero_shot_results.csv"
            if zs_file.exists():
                try:
                    df_zs = pd.read_csv(zs_file)
                    score = float(df_zs["maximum"].max()) if "maximum" in df_zs.columns else -np.inf
                except Exception:
                    score = -np.inf
            else:
                continue

        if score > best_score:
            best_score = score
            best_seed = s_val
            best_run = r

    return best_seed, best_run


def extract_single_run_pareto(
    run_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Extract candidate proposals and Pareto frontier models from a single search run directory.

    Returns:
        candidates_df: all converged candidate specifications from zero_shot_results.csv
        p_in: in-sample Pareto models
        p_out: out-of-sample evaluated Pareto models from pareto_held_out.csv
    """
    candidates = pd.DataFrame()
    p_in = pd.DataFrame()
    p_out = pd.DataFrame()

    zs_file = run_dir / "zero_shot_results.csv"
    if zs_file.exists():
        try:
            df_zs = pd.read_csv(zs_file)
            df_conv = df_zs[df_zs["is_converged"].astype(str).str.lower().isin(["true", "1"])].copy()
            df_conv["numParams"] = pd.to_numeric(df_conv.get("numParams", df_conv.get("nFreeParams")), errors="coerce")
            if "NLL" in df_conv.columns:
                df_conv["negLL_in"] = pd.to_numeric(df_conv["NLL"], errors="coerce")
            elif "maximum" in df_conv.columns:
                df_conv["negLL_in"] = -pd.to_numeric(df_conv["maximum"], errors="coerce")
            else:
                df_conv["negLL_in"] = np.nan
            candidates = df_conv.dropna(subset=["numParams", "negLL_in"]).copy()
            if "specification_key" in candidates.columns:
                candidates = candidates.drop_duplicates("specification_key")
        except Exception:
            pass

    ph_file = run_dir / "pareto_held_out.csv"
    if ph_file.exists():
        try:
            df_ph = pd.read_csv(ph_file).copy()
            df_ph["numParams"] = pd.to_numeric(df_ph.get("numParams", df_ph.get("nFreeParams")), errors="coerce")
            if "maximum" in df_ph.columns:
                df_ph["negLL_in"] = -pd.to_numeric(df_ph["maximum"], errors="coerce")
            elif "NLL" in df_ph.columns:
                df_ph["negLL_in"] = pd.to_numeric(df_ph["NLL"], errors="coerce")
            if "LLout_test" in df_ph.columns:
                df_ph["negLL_out"] = -pd.to_numeric(df_ph["LLout_test"], errors="coerce")
            p_in = build_pareto_frontier(
                df_ph.dropna(subset=["numParams", "negLL_in"]),
                complexity_col="numParams",
                performance_col="negLL_in",
                maximize=False,
            )
            p_out = build_pareto_frontier(
                df_ph.dropna(subset=["numParams", "negLL_out"]),
                complexity_col="numParams",
                performance_col="negLL_out",
                maximize=False,
            )
        except Exception:
            pass
    elif not candidates.empty:
        p_in = build_pareto_frontier(candidates, complexity_col="numParams", performance_col="negLL_in", maximize=False)

    return candidates, p_in, p_out


def extract_pareto_data(
    task_dir: Path,
    n_datasets: int,
    budget: Optional[str] = None,
    strategy: str = "boltzmann",
    temp: float = 0.05,
    seed: Optional[Union[int, str]] = 123,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Extract all candidate models and build both in-sample and out-of-sample Pareto frontiers
    for a given task directory, curriculum dataset scale, and optional budget filter.
    """
    if seed == "champion" or seed is None:
        c_seed, _ = find_champion_seed(task_dir, n_datasets=n_datasets, strategy=strategy, temp=temp, budget=budget)
        use_seed = c_seed if c_seed is not None else 123
    else:
        use_seed = int(seed)

    pattern = f"ds{n_datasets:02d}_{strategy}_*seed_{use_seed}"
    runs = [r for r in task_dir.glob(pattern) if r.is_dir()]
    if strategy == "boltzmann":
        runs = [r for r in runs if f"temp{temp:.2f}" in r.name]
    if budget is not None:
        runs = [r for r in runs if budget in r.name]

    frames = []
    for r in runs:
        held_out_file = r / "pareto_held_out.csv"
        if held_out_file.exists():
            try:
                frames.append(pd.read_csv(held_out_file))
            except Exception:
                pass
        else:
            zs_file = r / "zero_shot_results.csv"
            if zs_file.exists():
                try:
                    df_zs = pd.read_csv(zs_file)
                    df_zs = df_zs[df_zs["is_converged"].astype(str).str.lower().isin(["true", "1"])]
                    frames.append(df_zs)
                except Exception:
                    pass

    if not frames:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    all_models = pd.concat(frames, ignore_index=True)
    if "specification_key" in all_models.columns:
        all_models = all_models.drop_duplicates("specification_key")

    all_models["numParams"] = pd.to_numeric(all_models.get("numParams", all_models.get("nFreeParams")), errors="coerce")

    # In-sample negative log-likelihood (training search split)
    if "NLL" in all_models.columns:
        all_models["negLL_in"] = pd.to_numeric(all_models["NLL"], errors="coerce")
    elif "maximum" in all_models.columns:
        all_models["negLL_in"] = -pd.to_numeric(all_models["maximum"], errors="coerce")
    elif "LLout_train" in all_models.columns:
        all_models["negLL_in"] = -pd.to_numeric(all_models["LLout_train"], errors="coerce")
    else:
        all_models["negLL_in"] = np.nan

    # Out-of-sample negative log-likelihood (held-out test split)
    if "LLout_test" in all_models.columns:
        all_models["negLL_out"] = -pd.to_numeric(all_models["LLout_test"], errors="coerce")
    else:
        all_models["negLL_out"] = np.nan

    p_in = build_pareto_frontier(all_models, complexity_col="numParams", performance_col="negLL_in", maximize=False)
    p_out = build_pareto_frontier(all_models.dropna(subset=["negLL_out"]), complexity_col="numParams", performance_col="negLL_out", maximize=False)

    return p_in, p_out, all_models


def plot_two_sided_pareto(
    task_name: str,
    curriculum_scales: list[int],
    task_dir: Optional[Path] = None,
    budget: Optional[str] = None,
    output_stem: Optional[str] = None,
    figures_dir: Optional[Path] = None,
    seed: Optional[Union[int, str]] = 123,
    show_candidates: bool = False,
    show_best_model: bool = False,
    show_legend: bool = True,
    run_dir: Optional[Path] = None,
) -> Tuple[plt.Figure, Tuple[plt.Axes, plt.Axes]]:
    """
    Generate publication two-sided Pareto frontier plot:
    Panel (a): In-sample Neg. LogLikelihood vs Number of Parameters.
    Panel (b): Out-of-sample Neg. LogLikelihood vs Number of Parameters.
    """
    plt.style.use("seaborn-v0_8-white" if "seaborn-v0_8-white" in plt.style.available else "default")
    plt.rcParams.update({
        "font.sans-serif": "DejaVu Sans",
        "font.size": 11,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.titlesize": 13,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })

    if task_dir is None:
        task_dir = SWISSMETRO_DIR if task_name.lower() == "swissmetro" else DECISIONS_DIR
    if figures_dir is None:
        figures_dir = FIGURES_DIR

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharex=False)
    ax_in, ax_out = axes[0], axes[1]

    if show_candidates and len(curriculum_scales) == 1:
        # Single champion search run mode (Manuscript Figures V and VI)
        n_ds = curriculum_scales[0]
        if run_dir is not None:
            c_seed = seed
        elif seed == "champion" or seed is None:
            c_seed, run_dir = find_champion_seed(task_dir, n_datasets=n_ds, budget=budget)
        else:
            pattern = f"ds{n_ds:02d}_boltzmann_temp0.05_*seed_{seed}"
            runs = [r for r in task_dir.glob(pattern) if r.is_dir() and (budget is None or budget in r.name)]
            run_dir = runs[0] if runs else None
            c_seed = seed

        if run_dir is not None:
            candidates, p_in, p_out = extract_single_run_pareto(run_dir)

            # Panel A: In-sample candidates cloud + Pareto stars
            if not candidates.empty:
                ax_in.scatter(
                    candidates["numParams"],
                    candidates["negLL_in"],
                    s=10,
                    alpha=0.35,
                    color="0.55",
                    edgecolor="none",
                    label="Candidates",
                    zorder=2,
                )
            if not p_in.empty:
                ax_in.scatter(
                    p_in["numParams"],
                    p_in["negLL_in"],
                    s=95,
                    marker="*",
                    color="black",
                    linewidth=0.8,
                    label="Pareto front",
                    zorder=5,
                )

            # Panel B: Out-of-sample Pareto stars + trajectory guide
            if not p_out.empty:
                ax_out.scatter(
                    p_out["numParams"],
                    p_out["negLL_out"],
                    s=95,
                    marker="*",
                    color="black",
                    linewidth=0.8,
                    label="Pareto front",
                    zorder=5,
                )
    else:
        # Multi-scale / curriculum mode (Figures I, II, III, IV)
        for n_ds in curriculum_scales:
            c = PARETO_COLORS.get(n_ds, "#333333")
            m = PARETO_MARKERS.get(n_ds, "o")
            p_in, p_out, _ = extract_pareto_data(task_dir, n_datasets=n_ds, budget=budget, seed=seed)

            lbl = f"{n_ds} datasets"

            # Panel A: In-sample
            if not p_in.empty:
                ax_in.plot(p_in["numParams"], p_in["negLL_in"], color=c, lw=1.8, ls="-", label=lbl, zorder=3)
                ax_in.scatter(p_in["numParams"], p_in["negLL_in"], color=c, marker=m, s=50, zorder=4, edgecolor="white", linewidth=0.6)

                if show_best_model:
                    best_in = find_best_pareto_model(p_in, "numParams", "negLL_in")
                    if best_in is not None:
                        bx, by = float(best_in["numParams"]), float(best_in["negLL_in"])
                        ax_in.scatter(bx, by, s=150, marker="*", color="#d95f02", edgecolor="black", linewidth=0.8, zorder=6)

            # Panel B: Out-of-sample
            if not p_out.empty:
                ax_out.plot(p_out["numParams"], p_out["negLL_out"], color=c, lw=1.8, ls="-", label=lbl, zorder=3)
                ax_out.scatter(p_out["numParams"], p_out["negLL_out"], color=c, marker=m, s=50, zorder=4, edgecolor="white", linewidth=0.6)

                if show_best_model:
                    best_out = find_best_pareto_model(p_out, "numParams", "negLL_out")
                    if best_out is not None:
                        bx, by = float(best_out["numParams"]), float(best_out["negLL_out"])
                        ax_out.scatter(bx, by, s=150, marker="*", color="#d95f02", edgecolor="black", linewidth=0.8, zorder=6)

    # Panel A Formatting: No subplot title, exact axis labels
    ax_in.set_xlabel("Number of Parameters")
    ax_in.set_ylabel("In-sample Neg. LogLikelihood")
    ax_in.grid(True, linestyle="--", alpha=0.35)
    for sp in ["top", "right"]:
        ax_in.spines[sp].set_visible(False)

    # Panel B Formatting: No subplot title, exact axis labels
    ax_out.set_xlabel("Number of Parameters")
    ax_out.set_ylabel("Out-of-sample Neg. LogLikelihood")
    ax_out.grid(True, linestyle="--", alpha=0.35)
    for sp in ["top", "right"]:
        ax_out.spines[sp].set_visible(False)

    # Legend handling: Only when requested, strictly mentioning '5, 10, 15, 20 datasets'
    if show_legend:
        handles_in, labels_in = ax_in.get_legend_handles_labels()
        by_label = dict(zip(labels_in, handles_in))
        if by_label:
            fig.legend(
                by_label.values(),
                by_label.keys(),
                loc="lower center",
                bbox_to_anchor=(0.5, -0.06),
                ncol=len(by_label),
                frameon=True,
                facecolor="white",
                framealpha=0.9,
                edgecolor="#cccccc",
            )
        plt.tight_layout()
        fig.subplots_adjust(bottom=0.20)
    else:
        plt.tight_layout()
        fig.subplots_adjust(bottom=0.12)

    # Export figure to inference/figures and Paper/img
    if output_stem:
        for target_dir in [figures_dir]:
            if target_dir:
                target_dir.mkdir(parents=True, exist_ok=True)
                fig.savefig(target_dir / f"{output_stem}.png", bbox_inches="tight")
                fig.savefig(target_dir / f"{output_stem}.pdf", bbox_inches="tight")

    return fig, axes


def get_pareto_metrics_table(
    task_dir: Path,
    n_datasets: int = 20,
    budget: str = "time20m",
    seed: Optional[Union[int, str]] = "champion",
) -> pd.DataFrame:
    """Extract Pareto model table with columns | k | IS-LL | OOS-LL |."""
    if seed == "champion" or seed is None:
        c_seed, run_dir = find_champion_seed(task_dir, n_datasets=n_datasets, budget=budget)
    else:
        pattern = f"ds{n_datasets:02d}_boltzmann_temp0.05_*seed_{seed}"
        runs = [r for r in task_dir.glob(pattern) if r.is_dir() and budget in r.name]
        run_dir = runs[0] if runs else None

    if run_dir is None or not (run_dir / "pareto_held_out.csv").exists():
        return pd.DataFrame(columns=["k", "IS-LL", "OOS-LL"])

    df = pd.read_csv(run_dir / "pareto_held_out.csv")
    k_col = "numParams" if "numParams" in df.columns else "nFreeParams"
    is_col = "LLout_train" if "LLout_train" in df.columns else "maximum"
    oos_col = "LLout_test"

    valid = df.dropna(subset=[k_col]).copy().sort_values(by=k_col)
    return pd.DataFrame({
        "k": valid[k_col].astype(int),
        "IS-LL": valid[is_col].map(lambda x: f"{x:.2f}" if pd.notnull(x) else "N/A"),
        "OOS-LL": valid[oos_col].map(lambda x: f"{x:.2f}" if pd.notnull(x) else "N/A"),
    })
