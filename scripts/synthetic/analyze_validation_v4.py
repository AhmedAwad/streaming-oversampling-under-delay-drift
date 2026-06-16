"""
analyze_validation_v3.py
========================
Analysis script for RunnerValidationV2 raw event data.

Input:  results_validation_v2/*.csv
        Each file = one run. Columns: t_arrival, t_release, true_class, pred_class
        One row per label release event across the full stream (t=1 to t=100,000).

Post-drift filter applied here (matching paper Section 4 CM reset protocol):
  sudden drift  → keep t_arrival >= 50,000
  gradual drift → keep t_arrival >= 55,000

Metric computation protocol — matches IEBench/WindowFixedClassificationPerformanceEvaluator:
  - Metrics computed from a sliding window of W=50,000 instances (sudden drift)
    or W=45,000 (gradual drift) matching Config.py weval_artificial values
  - At each event, the window contains the most recent W label release events
  - Per-window TP/TN/FP/FN → R1, R0, F1_1, F1_0, GM
  - Final reported value = mean of per-window metrics over all post-drift events
  - This exactly replicates mean(GM_t) as computed by the paper's evaluator

Outputs (results_validation_v2/analysis/):
  table_P_y__cd.csv           — paper Table 2 style, all rho values
  table_P_x_y__cd.csv         — paper Table 3 style
  table_P_y_x__cd.csv         — paper Table 4 style
  table_all_folders.csv       — all three combined
  paper_validation.csv        — rho=0 ours vs paper side-by-side
  rank_comparison.csv         — our ranks vs paper ranks at rho=0
  rank_correlation.csv        — Spearman r per folder × metric
  degradation_curves.png
  rho_heatmap_GM.png
  relative_degradation.png
  all_metrics_vs_rho.png

Usage:
    python analyze_validation_v3.py
"""

import re
import warnings
from pathlib import Path
from collections import deque

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

# ── Configuration ─────────────────────────────────────────────────────────────

# Repo-anchored paths (independent of where python is launched)
REPO_ROOT    = Path(__file__).resolve().parents[2]
RESULTS      = REPO_ROOT / "results"

RESULTS_ROOT = RESULTS / "results_validation_v2"
ANALYSIS_DIR = RESULTS_ROOT / "analysis_v4"
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

# Sliding window sizes — from IEBench Config.py weval_artificial
WINDOW_SUDDEN  = 50_000
WINDOW_GRADUAL = 45_000

METRICS = ["R1", "R0", "F1_1", "F1_0", "GM"]
METRIC_LABELS = {
    "R1":   "R[1]",
    "R0":   "R[0]",
    "F1_1": "F1[1]",
    "F1_0": "F1[0]",
    "GM":   "GM",
}

LEARNER_ORDER = [
    "VFCSMOTE_ARF",
    "VFCSMOTE_HAT",
    "VFCSMOTE_KNN",
    "VFCSMOTE_NV",
    "VFCSMOTE_SWT",
    "ARF",
    "OOB",
    "RB",
    "UOB",
    "CSMOTE",
    "ECHO_ARF",
    "ECHO_HAT",
]

RHO_VALUES = [0.0, 0.25, 1.0, 2.0]
RHO_LABELS = {0.0: "ρ=0", 0.25: "ρ=0.25", 1.0: "ρ=1", 2.0: "ρ=2"}

FOLDER_MAP = {
    "P_y__cd":   "P(y)",
    "P_x_y__cd": "P(x,y)",
    "P_y_x__cd": "P(y|x)",
}

GRADUAL_RE = re.compile(r"(sea|sine)G")

# ── Paper reference values (Tables 2–4, rho=0) ───────────────────────────────

PAPER_VALUES = {
    "P_y__cd": {
        "VFCSMOTE_ARF": {"F1_1": 91.12, "F1_0": 94.48, "R1": 89.33, "R0": 96.02, "GM": 68.02},
        "VFCSMOTE_HAT": {"F1_1": 89.29, "F1_0": 92.94, "R1": 88.47, "R0": 93.77, "GM": 67.43},
        "VFCSMOTE_KNN": {"F1_1": 88.31, "F1_0": 92.42, "R1": 87.71, "R0": 92.89, "GM": 67.14},
        "VFCSMOTE_NV":  {"F1_1": 82.95, "F1_0": 85.50, "R1": 84.68, "R0": 88.15, "GM": 65.68},
        "VFCSMOTE_SWT": {"F1_1": 90.66, "F1_0": 93.88, "R1": 89.47, "R0": 94.76, "GM": 67.80},
        "ARF":          {"F1_1": 92.07, "F1_0": 95.32, "R1": 88.86, "R0": 97.72, "GM": 68.25},
        "OOB":          {"F1_1": 91.33, "F1_0": 94.73, "R1": 89.68, "R0": 96.30, "GM": 68.13},
        "RB":           {"F1_1": 90.25, "F1_0": 94.15, "R1": 87.57, "R0": 96.12, "GM": 67.71},
        "UOB":          {"F1_1": 90.00, "F1_0": 94.11, "R1": 89.76, "R0": 95.35, "GM": 67.97},
    },
    "P_x_y__cd": {
        "VFCSMOTE_ARF": {"F1_1": 83.86, "F1_0": 94.64, "R1": 86.52, "R0": 93.78, "GM": 67.06},
        "VFCSMOTE_HAT": {"F1_1": 81.52, "F1_0": 93.58, "R1": 84.96, "R0": 92.38, "GM": 66.50},
        "VFCSMOTE_KNN": {"F1_1": 81.58, "F1_0": 93.95, "R1": 84.00, "R0": 93.36, "GM": 66.52},
        "VFCSMOTE_NV":  {"F1_1": 74.63, "F1_0": 90.27, "R1": 82.45, "R0": 87.30, "GM": 65.04},
        "VFCSMOTE_SWT": {"F1_1": 82.03, "F1_0": 94.80, "R1": 80.53, "R0": 95.25, "GM": 66.13},
        "ARF":          {"F1_1": 71.16, "F1_0": 95.19, "R1": 67.91, "R0": 98.20, "GM": 63.98},
        "OOB":          {"F1_1": 84.73, "F1_0": 94.44, "R1": 88.42, "R0": 93.10, "GM": 67.29},
        "RB":           {"F1_1": 79.89, "F1_0": 94.93, "R1": 76.32, "R0": 96.23, "GM": 65.49},
        "UOB":          {"F1_1": 80.43, "F1_0": 92.43, "R1": 89.80, "R0": 89.43, "GM": 66.85},
    },
    "P_y_x__cd": {
        "VFCSMOTE_ARF": {"F1_1": 78.80, "F1_0": 92.97, "R1": 81.97, "R0": 91.90, "GM": 65.81},
        "VFCSMOTE_HAT": {"F1_1": 76.19, "F1_0": 92.01, "R1": 79.78, "R0": 90.75, "GM": 65.19},
        "VFCSMOTE_KNN": {"F1_1": 75.81, "F1_0": 92.16, "R1": 77.36, "R0": 91.72, "GM": 64.92},
        "VFCSMOTE_NV":  {"F1_1": 50.54, "F1_0": 75.62, "R1": 52.51, "R0": 73.89, "GM": 53.74},
        "VFCSMOTE_SWT": {"F1_1": 74.63, "F1_0": 93.12, "R1": 72.21, "R0": 94.13, "GM": 64.23},
        "ARF":          {"F1_1": 63.89, "F1_0": 93.78, "R1": 60.11, "R0": 97.49, "GM": 62.27},
        "OOB":          {"F1_1": 66.11, "F1_0": 87.65, "R1": 68.13, "R0": 87.28, "GM": 61.95},
        "RB":           {"F1_1": 59.05, "F1_0": 88.28, "R1": 54.59, "R0": 90.82, "GM": 59.89},
        "UOB":          {"F1_1": 61.15, "F1_0": 81.57, "R1": 71.01, "R0": 78.12, "GM": 60.22},
    },
}

PAPER_RANKS = {
    "P_y__cd": {
        "VFCSMOTE_ARF": {"F1_1": 3.00, "F1_0": 3.06, "R1": 3.44, "R0": 3.62, "GM": 2.62},
        "VFCSMOTE_HAT": {"F1_1": 6.31, "F1_0": 6.88, "R1": 4.69, "R0": 6.94, "GM": 6.88},
        "VFCSMOTE_KNN": {"F1_1": 7.69, "F1_0": 7.44, "R1": 6.44, "R0": 7.75, "GM": 7.69},
        "VFCSMOTE_NV":  {"F1_1": 9.00, "F1_0": 9.00, "R1": 6.00, "R0": 8.12, "GM": 9.00},
        "VFCSMOTE_SWT": {"F1_1": 4.06, "F1_0": 4.31, "R1": 4.88, "R0": 4.50, "GM": 4.50},
        "ARF":          {"F1_1": 1.31, "F1_0": 1.31, "R1": 5.75, "R0": 1.31, "GM": 1.88},
        "OOB":          {"F1_1": 2.81, "F1_0": 2.50, "R1": 3.88, "R0": 3.12, "GM": 2.50},
        "RB":           {"F1_1": 5.06, "F1_0": 5.50, "R1": 7.50, "R0": 3.62, "GM": 5.56},
        "UOB":          {"F1_1": 5.75, "F1_0": 5.00, "R1": 3.44, "R0": 6.00, "GM": 4.38},
    },
    "P_x_y__cd": {
        "VFCSMOTE_ARF": {"F1_1": 1.94, "F1_0": 2.88, "R1": 3.12, "R0": 4.00, "GM": 2.19},
        "VFCSMOTE_HAT": {"F1_1": 5.75, "F1_0": 6.50, "R1": 5.38, "R0": 6.31, "GM": 5.88},
        "VFCSMOTE_KNN": {"F1_1": 5.69, "F1_0": 6.19, "R1": 6.50, "R0": 5.69, "GM": 5.75},
        "VFCSMOTE_NV":  {"F1_1": 8.62, "F1_0": 8.94, "R1": 6.94, "R0": 8.69, "GM": 8.38},
        "VFCSMOTE_SWT": {"F1_1": 4.38, "F1_0": 2.88, "R1": 5.50, "R0": 2.94, "GM": 4.81},
        "ARF":          {"F1_1": 4.06, "F1_0": 2.25, "R1": 6.62, "R0": 1.00, "GM": 4.62},
        "OOB":          {"F1_1": 2.75, "F1_0": 4.38, "R1": 2.44, "R0": 5.06, "GM": 2.19},
        "RB":           {"F1_1": 5.75, "F1_0": 3.88, "R1": 7.38, "R0": 3.06, "GM": 6.81},
        "UOB":          {"F1_1": 6.06, "F1_0": 7.12, "R1": 1.12, "R0": 8.25, "GM": 4.38},
    },
    "P_y_x__cd": {
        "VFCSMOTE_ARF": {"F1_1": 1.50, "F1_0": 3.19, "R1": 1.50, "R0": 4.50, "GM": 1.44},
        "VFCSMOTE_HAT": {"F1_1": 3.25, "F1_0": 5.56, "R1": 2.69, "R0": 6.50, "GM": 3.00},
        "VFCSMOTE_KNN": {"F1_1": 3.69, "F1_0": 4.75, "R1": 4.19, "R0": 4.88, "GM": 4.12},
        "VFCSMOTE_NV":  {"F1_1": 7.88, "F1_0": 8.25, "R1": 7.31, "R0": 7.94, "GM": 7.88},
        "VFCSMOTE_SWT": {"F1_1": 4.44, "F1_0": 3.75, "R1": 4.56, "R0": 3.19, "GM": 4.31},
        "ARF":          {"F1_1": 5.00, "F1_0": 1.50, "R1": 5.44, "R0": 1.25, "GM": 5.00},
        "OOB":          {"F1_1": 5.38, "F1_0": 5.25, "R1": 6.38, "R0": 5.12, "GM": 5.94},
        "RB":           {"F1_1": 7.75, "F1_0": 4.69, "R1": 8.00, "R0": 3.88, "GM": 7.75},
        "UOB":          {"F1_1": 6.12, "F1_0": 8.06, "R1": 4.94, "R0": 7.75, "GM": 5.56},
    },
}

# ── File parsing ───────────────────────────────────────────────────────────────

def parse_filename(stem: str):
    parts  = stem.split("__")
    if len(parts) < 4:
        raise ValueError(f"Too few segments: {stem}")
    rho_tok = parts[-1]
    rho     = float(rho_tok.replace("rho", "").replace("p", "."))
    learner  = parts[-2]
    stream   = parts[-3]
    folder   = "__".join(parts[:-3])
    return folder, stream, learner, rho


# ── Sliding window metric computation ─────────────────────────────────────────

def compute_window_metrics(events: pd.DataFrame,
                           window_size: int) -> dict:
    """
    Compute mean per-window metrics over all label release events.

    At each event i, the window contains the most recent min(i+1, W) events.
    TP/TN/FP/FN are computed from window counts.
    All metrics computed per window, then averaged.

    Returns dict of {metric_name: mean_value} in percentage scale.
    """
    tc = events["true_class"].values
    pc = events["pred_class"].values
    n  = len(tc)

    if n == 0:
        return {m: np.nan for m in METRICS}

    # Circular window using deques for O(1) add/remove
    w_tp = w_tn = w_fp = w_fn = 0
    buf  = deque()

    metric_sums = {m: 0.0 for m in METRICS}
    count       = 0

    for i in range(n):
        t_i = tc[i]
        p_i = pc[i]

        # Add new event to window
        if   t_i == 1 and p_i == 1: w_tp += 1
        elif t_i == 0 and p_i == 0: w_tn += 1
        elif t_i == 0 and p_i == 1: w_fp += 1
        elif t_i == 1 and p_i == 0: w_fn += 1
        buf.append((t_i, p_i))

        # Evict oldest if window exceeded
        if len(buf) > window_size:
            old_t, old_p = buf.popleft()
            if   old_t == 1 and old_p == 1: w_tp -= 1
            elif old_t == 0 and old_p == 0: w_tn -= 1
            elif old_t == 0 and old_p == 1: w_fp -= 1
            elif old_t == 1 and old_p == 0: w_fn -= 1

        # Compute per-window metrics
        r1   = w_tp / (w_tp + w_fn) if (w_tp + w_fn) > 0 else np.nan
        r0   = w_tn / (w_tn + w_fp) if (w_tn + w_fp) > 0 else np.nan
        f1_1 = 2*w_tp / (2*w_tp + w_fp + w_fn) if (2*w_tp + w_fp + w_fn) > 0 else np.nan
        f1_0 = 2*w_tn / (2*w_tn + w_fn + w_fp) if (2*w_tn + w_fn + w_fp) > 0 else np.nan
        gm   = np.sqrt(r0 * r1) if not (np.isnan(r0) or np.isnan(r1)) else np.nan

        vals = {"R1": r1, "R0": r0, "F1_1": f1_1, "F1_0": f1_0, "GM": gm}
        for m, v in vals.items():
            if not np.isnan(v):
                metric_sums[m] += v
        count += 1

    return {m: (metric_sums[m] / count * 100) if count > 0 else np.nan
            for m in METRICS}


# ── Load and compute all run-level metrics ─────────────────────────────────────

def load_and_compute(results_root: Path) -> pd.DataFrame:
    """
    Load every CSV, apply post-drift window filter, compute sliding-window
    metrics per run, return one row per run.

    Post-drift filter (matching paper Section 4 reset protocol):
      sudden drift  → t_arrival >= 50,000
      gradual drift → t_arrival >= 55,000
    Pre-drift rows are excluded before metric computation — equivalent to
    the paper resetting the CM at those timesteps.
    """
    csv_files = list(results_root.glob("*.csv"))
    print(f"Found {len(csv_files)} CSV files in {results_root}")

    records = []
    for path in csv_files:
        try:
            folder, stream, learner, rho = parse_filename(path.stem)
        except Exception as e:
            print(f"  SKIP (bad filename): {path.name}  [{e}]")
            continue

        try:
            events = pd.read_csv(path)
        except Exception as e:
            print(f"  SKIP (read error): {path.name}  [{e}]")
            continue

        if events.empty or "true_class" not in events.columns:
            print(f"  SKIP (empty/bad cols): {path.name}")
            continue

        is_gradual  = bool(GRADUAL_RE.search(stream))
        window_size = WINDOW_GRADUAL if is_gradual else WINDOW_SUDDEN

        # Apply post-drift filter — equivalent to paper CM reset
        drift_threshold = 55_000 if is_gradual else 50_000
        events = events[events["t_arrival"] >= drift_threshold].reset_index(drop=True)

        if events.empty:
            print(f"  SKIP (no post-drift events): {path.name}")
            continue

        metrics = compute_window_metrics(events, window_size)

        row = {
            "folder":      folder,
            "folder_name": FOLDER_MAP.get(folder, folder),
            "stream":      stream,
            "learner":     learner,
            "rho":         rho,
            "is_gradual":  is_gradual,
            "n_events":    len(events),
        }
        row.update(metrics)
        records.append(row)

    if not records:
        raise RuntimeError("No valid files found — check RESULTS_ROOT.")

    df = pd.DataFrame(records)
    print(f"Computed metrics for {len(df):,} runs.\n")
    return df


# ── Paper-style table ──────────────────────────────────────────────────────────

def build_paper_table(run_df: pd.DataFrame, folder: str) -> pd.DataFrame:
    sub     = run_df[run_df["folder"] == folder]
    mean_df = sub.groupby(["learner", "rho"])[METRICS].mean().reset_index()

    rows = []
    for learner in LEARNER_ORDER:
        row = {"learner": learner}
        for rho in RHO_VALUES:
            cell = mean_df[
                (mean_df["learner"] == learner) & (mean_df["rho"] == rho)]
            for m in METRICS:
                col = f"{METRIC_LABELS[m]}_{RHO_LABELS[rho]}"
                row[col] = round(cell[m].values[0], 2) \
                           if not cell.empty else np.nan
        rows.append(row)

    table = pd.DataFrame(rows)
    # Mark best per metric×rho
    for rho in RHO_VALUES:
        for m in METRICS:
            col = f"{METRIC_LABELS[m]}_{RHO_LABELS[rho]}"
            if col in table.columns:
                table[col + "_best"] = table[col] == table[col].max()
    return table


# ── Paper validation ───────────────────────────────────────────────────────────

def paper_validation(run_df: pd.DataFrame) -> pd.DataFrame:
    rho0     = run_df[run_df["rho"] == 0.0]
    mean_rho0 = rho0.groupby(["folder", "learner"])[METRICS].mean().reset_index()
    rows = []
    for folder, paper_learners in PAPER_VALUES.items():
        for learner, paper_metrics in paper_learners.items():
            our = mean_rho0[
                (mean_rho0["folder"] == folder) &
                (mean_rho0["learner"] == learner)]
            for m in METRICS:
                paper_val = paper_metrics.get(m, np.nan)
                our_val   = our[m].values[0] if not our.empty else np.nan
                rows.append({
                    "folder":  FOLDER_MAP.get(folder, folder),
                    "learner": learner,
                    "metric":  METRIC_LABELS[m],
                    "ours":    round(our_val,   2),
                    "paper":   round(paper_val, 2),
                    "diff":    round(our_val - paper_val, 2),
                })
    return pd.DataFrame(rows)


# ── Rank comparison ────────────────────────────────────────────────────────────

def rank_comparison(run_df: pd.DataFrame):
    rho0      = run_df[run_df["rho"] == 0.0]
    stream_mean = rho0.groupby(
        ["folder", "stream", "learner"])[METRICS].mean().reset_index()

    ranked_rows = []
    for (folder, stream), grp in stream_mean.groupby(["folder", "stream"]):
        grp = grp.copy()
        for m in METRICS:
            grp[f"rank_{m}"] = grp[m].rank(ascending=False, method="average")
        ranked_rows.append(grp)

    ranked   = pd.concat(ranked_rows, ignore_index=True)
    rank_cols = [f"rank_{m}" for m in METRICS]
    avg_ranks = ranked.groupby(["folder", "learner"])[rank_cols].mean().reset_index()

    rows = []
    for folder, paper_learners in PAPER_RANKS.items():
        for learner, paper_metric_ranks in paper_learners.items():
            our_row = avg_ranks[
                (avg_ranks["folder"] == folder) &
                (avg_ranks["learner"] == learner)]
            for m in METRICS:
                our_rank   = our_row[f"rank_{m}"].values[0] \
                             if not our_row.empty else np.nan
                paper_rank = paper_metric_ranks.get(m, np.nan)
                rows.append({
                    "folder":     FOLDER_MAP.get(folder, folder),
                    "learner":    learner,
                    "metric":     METRIC_LABELS[m],
                    "our_rank":   round(our_rank,   2),
                    "paper_rank": round(paper_rank, 2),
                    "rank_diff":  round(our_rank - paper_rank, 2),
                })

    comparison = pd.DataFrame(rows)

    corr_rows = []
    for folder in PAPER_RANKS:
        fname = FOLDER_MAP.get(folder, folder)
        sub   = comparison[comparison["folder"] == fname]
        for m_label in [METRIC_LABELS[m] for m in METRICS]:
            msub = sub[sub["metric"] == m_label].dropna(
                subset=["our_rank", "paper_rank"])
            if len(msub) >= 3:
                rho_s, pval = spearmanr(msub["our_rank"], msub["paper_rank"])
            else:
                rho_s, pval = np.nan, np.nan
            corr_rows.append({
                "folder":     fname,
                "metric":     m_label,
                "spearman_r": round(rho_s, 3),
                "p_value":    round(pval,  3),
            })

    return comparison, pd.DataFrame(corr_rows)


# ── Plots ──────────────────────────────────────────────────────────────────────

PALETTE = sns.color_palette("tab10", n_colors=len(LEARNER_ORDER))
COLORS  = dict(zip(LEARNER_ORDER, PALETTE))


def plot_degradation_curves(run_df: pd.DataFrame, out_path: Path):
    mean_df = run_df.groupby(["folder_name", "learner", "rho"])["GM"] \
                    .mean().reset_index()
    folders = list(FOLDER_MAP.values())
    fig, axes = plt.subplots(1, len(folders), figsize=(6*len(folders), 5),
                             sharey=True)
    for ax, fname in zip(axes, folders):
        sub = mean_df[mean_df["folder_name"] == fname]
        for learner in LEARNER_ORDER:
            lsub = sub[sub["learner"] == learner].sort_values("rho")
            if lsub.empty: continue
            ax.plot(lsub["rho"], lsub["GM"], marker="o", label=learner,
                    color=COLORS.get(learner), linewidth=2, markersize=6)
        ax.axvline(1.0, color="red", linestyle="--", linewidth=1.2)
        ax.set_title(fname, fontsize=13, fontweight="bold")
        ax.set_xlabel("ρ", fontsize=11)
        ax.set_xticks(RHO_VALUES)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("GM (%)", fontsize=11)
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=6, fontsize=9, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("G-mean Degradation Under Label Delay", fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path.name}")


def plot_rho_heatmap(run_df: pd.DataFrame, out_path: Path):
    pivot = run_df.groupby(["learner", "rho"])["GM"].mean() \
                  .unstack("rho").reindex(LEARNER_ORDER)
    pivot.columns = [RHO_LABELS[c] for c in pivot.columns]
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="RdYlGn",
                linewidths=0.5, ax=ax, cbar_kws={"label": "GM (%)"})
    ax.set_title("Mean G-mean (%) — all streams and folders",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("ρ", fontsize=11)
    ax.set_ylabel("Learner", fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path.name}")


def plot_relative_degradation(run_df: pd.DataFrame, out_path: Path):
    mean_df = run_df.groupby(["learner", "rho"])["GM"].mean().reset_index()
    base    = mean_df[mean_df["rho"] == 0.0][["learner", "GM"]].rename(
              columns={"GM": "base"})
    merged  = mean_df.merge(base, on="learner")
    merged["delta_pct"] = (merged["GM"] - merged["base"]) / \
                           merged["base"].abs().replace(0, np.nan) * 100
    pivot = merged[merged["rho"] != 0.0].pivot(
        index="learner", columns="rho", values="delta_pct").reindex(LEARNER_ORDER)
    pivot.columns = [RHO_LABELS[c] for c in pivot.columns]
    fig, ax = plt.subplots(figsize=(7, 7))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="RdYlGn_r",
                center=0, linewidths=0.5, ax=ax,
                cbar_kws={"label": "% change vs ρ=0"})
    ax.set_title("Relative GM Degradation vs ρ=0\n"
                 "(negative = worse than synchronous)",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path.name}")


def plot_all_metrics(run_df: pd.DataFrame, out_path: Path):
    folders  = list(FOLDER_MAP.values())
    mean_df  = run_df.groupby(["folder_name", "learner", "rho"])[METRICS] \
                     .mean().reset_index()
    fig, axes = plt.subplots(len(METRICS), len(folders),
                             figsize=(5*len(folders), 4*len(METRICS)),
                             sharey="row")
    for ri, metric in enumerate(METRICS):
        for ci, fname in enumerate(folders):
            ax  = axes[ri][ci]
            sub = mean_df[mean_df["folder_name"] == fname]
            for learner in LEARNER_ORDER:
                lsub = sub[sub["learner"] == learner].sort_values("rho")
                if lsub.empty: continue
                ax.plot(lsub["rho"], lsub[metric], marker="o", label=learner,
                        color=COLORS.get(learner), linewidth=1.8, markersize=5)
            ax.axvline(1.0, color="red", linestyle="--",
                       linewidth=1.0, alpha=0.7)
            ax.set_xticks(RHO_VALUES)
            ax.grid(True, alpha=0.3)
            if ri == 0:            ax.set_title(fname, fontsize=12, fontweight="bold")
            if ci == 0:            ax.set_ylabel(METRIC_LABELS[metric], fontsize=11)
            if ri == len(METRICS)-1: ax.set_xlabel("ρ", fontsize=10)
    handles, labels = axes[0][-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=6, fontsize=9, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("All Metrics vs ρ by Drift Type", fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path.name}")


# ── Console summary ────────────────────────────────────────────────────────────

def print_summary(run_df: pd.DataFrame):
    print("\n" + "="*70)
    print("GM (%) by learner and rho — mean across all folders and streams")
    print("="*70)
    pivot = run_df.groupby(["learner", "rho"])["GM"].mean() \
                  .unstack("rho").reindex(LEARNER_ORDER).round(2)
    pivot.columns = [RHO_LABELS[c] for c in pivot.columns]
    print(pivot.to_string())

    print("\n" + "="*70)
    print("ρ hypothesis: does GM degrade monotonically with ρ?")
    print("="*70)
    for learner in LEARNER_ORDER:
        sub  = run_df[run_df["learner"] == learner]
        means = sub.groupby("rho")["GM"].mean()
        vals  = [means.get(r, np.nan) for r in RHO_VALUES]
        mono  = all(vals[i] >= vals[i+1]
                    for i in range(len(vals)-1)
                    if not np.isnan(vals[i]) and not np.isnan(vals[i+1]))
        drop  = round(vals[-1] - vals[0], 2) \
                if not np.isnan(vals[0]) and not np.isnan(vals[-1]) else np.nan
        print(f"  {learner:<20s}  monotone={str(mono):<5s}  "
              f"drop ρ0→ρ2={drop:+.2f}%")


def print_rank_summary(comparison: pd.DataFrame, correlation: pd.DataFrame):
    print("\n" + "="*70)
    print("Spearman rank correlation (ours vs paper) per folder × metric")
    print("(1.0 = perfect agreement)")
    print("="*70)
    corr_pivot = correlation.pivot_table(
        index="folder", columns="metric", values="spearman_r").round(3)
    print(corr_pivot.to_string())
    mean_r = correlation["spearman_r"].mean()
    min_r  = correlation["spearman_r"].min()
    print(f"\n  Mean Spearman r : {mean_r:.3f}")
    print(f"  Min  Spearman r : {min_r:.3f}")
    if min_r >= 0.8:
        print("  VERDICT: Rankings well preserved ✓")
    elif min_r >= 0.6:
        print("  VERDICT: Rankings mostly preserved — proceed with caveats")
    else:
        print("  VERDICT: Rankings not preserved — investigate further")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("VFC-SMOTE Delayed Label Study — V3 Analysis (sliding window metrics)")
    print("=" * 70)
    print(f"Results root  : {RESULTS_ROOT}")
    print(f"Analysis dir  : {ANALYSIS_DIR}")
    print(f"Window sudden : {WINDOW_SUDDEN:,} events")
    print(f"Window gradual: {WINDOW_GRADUAL:,} events\n")

    # ── Load and compute ──────────────────────────────────────────────────────
    run_df = load_and_compute(RESULTS_ROOT)

    # ── Paper-style tables ────────────────────────────────────────────────────
    print("Building paper-style tables ...")
    all_tables = []
    for folder, fname in FOLDER_MAP.items():
        table    = build_paper_table(run_df, folder)
        out_cols = [c for c in table.columns if not c.endswith("_best")]
        table[out_cols].to_csv(ANALYSIS_DIR / f"table_{folder}.csv", index=False)
        print(f"  Saved: table_{folder}.csv")
        t2 = table[out_cols].copy()
        t2.insert(0, "folder", fname)
        all_tables.append(t2)
    pd.concat(all_tables, ignore_index=True).to_csv(
        ANALYSIS_DIR / "table_all_folders.csv", index=False)
    print("  Saved: table_all_folders.csv\n")

    # ── Paper validation ──────────────────────────────────────────────────────
    print("Running paper validation ...")
    val = paper_validation(run_df)
    val.to_csv(ANALYSIS_DIR / "paper_validation.csv", index=False)
    print("  Saved: paper_validation.csv")
    if not val.empty:
        print("\n  Mean absolute diff per metric (ours vs paper at rho=0):")
        print(val.groupby("metric")["diff"]
                 .agg(["mean", "std"]).round(2).to_string())
    print()

    # ── Rank comparison ───────────────────────────────────────────────────────
    print("Computing rank comparison ...")
    rank_comp, rank_corr = rank_comparison(run_df)
    rank_comp.to_csv(ANALYSIS_DIR / "rank_comparison.csv", index=False)
    rank_corr.to_csv(ANALYSIS_DIR / "rank_correlation.csv", index=False)
    print("  Saved: rank_comparison.csv")
    print("  Saved: rank_correlation.csv")
    print_rank_summary(rank_comp, rank_corr)

    # ── Plots ─────────────────────────────────────────────────────────────────
    print("\nGenerating plots ...")
    plot_degradation_curves(run_df, ANALYSIS_DIR / "degradation_curves.png")
    plot_rho_heatmap(run_df,        ANALYSIS_DIR / "rho_heatmap_GM.png")
    plot_relative_degradation(run_df, ANALYSIS_DIR / "relative_degradation.png")
    plot_all_metrics(run_df,        ANALYSIS_DIR / "all_metrics_vs_rho.png")

    # ── Console summary ───────────────────────────────────────────────────────
    print_summary(run_df)

    print(f"\nAll outputs written to: {ANALYSIS_DIR}")
    print("Done.")


if __name__ == "__main__":
    main()
