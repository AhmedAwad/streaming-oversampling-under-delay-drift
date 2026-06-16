"""
analyze_real.py
===============
Analysis script for real dataset experiments (RunnerReal_v2).

Input:  results_real_v2/*.csv
        Filename format: Dataset__Learner__deltaX.csv
        Columns: t_arrival, t_release, true_class, pred_class

Key differences from synthetic analysis:
  - No drift types (P(y), P(x,y), P(y|x))
  - No ground truth drift timing → no post-drift filter
  - No paper comparison (no reference values for real data)
  - Δ (absolute delay) instead of ρ (relative delay)
  - Window size: fixed 50,000 for all datasets

Outputs (results_real_v2/analysis/):
  table_Elec.csv, table_KDDCup.csv, table_PAKDD.csv
  table_all_datasets.csv
  degradation_curves.png
  delta_heatmap_GM.png
  all_metrics_vs_delta.png

Usage:
    python analyze_real.py
"""

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ── Configuration ─────────────────────────────────────────────────────────────

# Repo-anchored paths (independent of where python is launched)
REPO_ROOT    = Path(__file__).resolve().parents[2]
RESULTS      = REPO_ROOT / "results"

RESULTS_ROOT = RESULTS / "results_real_v3"
ANALYSIS_DIR = RESULTS_ROOT / "analysis"
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

# Fixed window size for all real datasets
WINDOW_SIZE = 50_000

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
    "ECHO_KNN",
    "ECHO_NV",
    "ECHO_SWT",
]

DELTA_VALUES = [0.0, 0.1, 0.5, 1.0]  # Percentage values
DELTA_LABELS = {0.0: "Δ=0%", 0.1: "Δ=0.1%", 0.5: "Δ=0.5%", 1.0: "Δ=1%"}

DATASETS = ["Elec", "KDDCup", "PAKDD"]

# ── File parsing ──────────────────────────────────────────────────────────────

def parse_filename(stem: str):
    """Parse: Dataset__Learner__deltaX.Xpct.csv"""
    parts = stem.split("__")
    if len(parts) != 3:
        raise ValueError(f"Expected 3 parts, got {len(parts)}: {stem}")
    
    dataset = parts[0]
    learner = parts[1]
    # Handle both formats: "delta500" and "delta0.1pct"
    delta_str = parts[2].replace("delta", "").replace("pct", "")
    delta_pct = float(delta_str)
    
    return dataset, learner, delta_pct


# ── Sliding window metric computation ─────────────────────────────────────────

def compute_window_metrics(events: pd.DataFrame, window_size: int) -> dict:
    """
    Compute mean per-window metrics using numpy cumsum (vectorized).
    """
    tc = events["true_class"].values.astype(np.int8)
    pc = events["pred_class"].values.astype(np.int8)
    n  = len(tc)

    if n == 0:
        return {m: np.nan for m in METRICS}

    # If stream shorter than window, use entire stream as window
    effective_window = min(n, window_size)

    # Build indicator arrays
    tp = ((tc == 1) & (pc == 1)).astype(np.float32)
    tn = ((tc == 0) & (pc == 0)).astype(np.float32)
    fp = ((tc == 0) & (pc == 1)).astype(np.float32)
    fn = ((tc == 1) & (pc == 0)).astype(np.float32)

    # Cumulative sums
    ctp = np.cumsum(tp)
    ctn = np.cumsum(tn)
    cfp = np.cumsum(fp)
    cfn = np.cumsum(fn)

    # Window sums
    if n > effective_window:
        pad = np.zeros(effective_window, dtype=np.float32)
        wtp = ctp - np.concatenate([pad, ctp[:-effective_window]])
        wtn = ctn - np.concatenate([pad, ctn[:-effective_window]])
        wfp = cfp - np.concatenate([pad, cfp[:-effective_window]])
        wfn = cfn - np.concatenate([pad, cfn[:-effective_window]])
    else:
        # Stream shorter than window - use cumulative sums directly
        wtp = ctp
        wtn = ctn
        wfp = cfp
        wfn = cfn

    # Per-window metrics
    with np.errstate(invalid="ignore", divide="ignore"):
        r1   = np.where(wtp + wfn > 0, wtp / (wtp + wfn), np.nan)
        r0   = np.where(wtn + wfp > 0, wtn / (wtn + wfp), np.nan)
        f1_1 = np.where(2*wtp + wfp + wfn > 0,
                        2*wtp / (2*wtp + wfp + wfn), np.nan)
        f1_0 = np.where(2*wtn + wfn + wfp > 0,
                        2*wtn / (2*wtn + wfn + wfp), np.nan)
        gm   = np.sqrt(r0 * r1)

    return {
        "R1":   np.nanmean(r1)   * 100,
        "R0":   np.nanmean(r0)   * 100,
        "F1_1": np.nanmean(f1_1) * 100,
        "F1_0": np.nanmean(f1_0) * 100,
        "GM":   np.nanmean(gm)   * 100,
    }


# ── Load and compute all run-level metrics ────────────────────────────────────

def load_and_compute(results_root: Path) -> pd.DataFrame:
    """
    Load every CSV, compute sliding-window metrics, return one row per run.
    No drift filtering (real data has no known drift points).
    """
    csv_files = list(results_root.glob("*.csv"))
    print(f"Found {len(csv_files)} CSV files in {results_root}")

    records = []
    for path in csv_files:
        try:
            dataset, learner, delta_pct = parse_filename(path.stem)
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

        metrics = compute_window_metrics(events, WINDOW_SIZE)

        row = {
            "dataset":  dataset,
            "learner":  learner,
            "delta_pct": delta_pct,
            "n_events": len(events),
        }
        row.update(metrics)
        records.append(row)

    if not records:
        raise RuntimeError("No valid files found — check RESULTS_ROOT.")

    df = pd.DataFrame(records)
    print(f"Computed metrics for {len(df):,} runs.\n")
    return df


# ── Dataset-specific tables ───────────────────────────────────────────────────

def build_dataset_table(run_df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Build table for one dataset (all learners × all Δ%)."""
    sub = run_df[run_df["dataset"] == dataset]
    mean_df = sub.groupby(["learner", "delta_pct"])[METRICS].mean().reset_index()

    rows = []
    for learner in LEARNER_ORDER:
        row = {"learner": learner}
        for delta_pct in DELTA_VALUES:
            cell = mean_df[
                (mean_df["learner"] == learner) & (mean_df["delta_pct"] == delta_pct)]
            for m in METRICS:
                col = f"{METRIC_LABELS[m]}_{DELTA_LABELS[delta_pct]}"
                row[col] = round(cell[m].values[0], 2) \
                           if not cell.empty else np.nan
        rows.append(row)

    return pd.DataFrame(rows)


# ── Plots ──────────────────────────────────────────────────────────────────────

PALETTE = sns.color_palette("tab20", n_colors=len(LEARNER_ORDER))
COLORS  = dict(zip(LEARNER_ORDER, PALETTE))


def plot_degradation_curves(run_df: pd.DataFrame, out_path: Path):
    """GM degradation curves per dataset."""
    mean_df = run_df.groupby(["dataset", "learner", "delta_pct"])["GM"] \
                    .mean().reset_index()
    
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(6*len(DATASETS), 5),
                             sharey=True)
    if len(DATASETS) == 1:
        axes = [axes]
    
    for ax, dset in zip(axes, DATASETS):
        sub = mean_df[mean_df["dataset"] == dset]
        for learner in LEARNER_ORDER:
            lsub = sub[sub["learner"] == learner].sort_values("delta_pct")
            if lsub.empty: continue
            ax.plot(lsub["delta_pct"], lsub["GM"], marker="o", label=learner,
                    color=COLORS.get(learner), linewidth=2, markersize=6)
        ax.set_title(dset, fontsize=13, fontweight="bold")
        ax.set_xlabel("Δ (% of stream size)", fontsize=11)
        ax.set_xticks(DELTA_VALUES)
        ax.set_xticklabels([f"{d}%" for d in DELTA_VALUES])
        ax.grid(True, alpha=0.3)
    
    axes[0].set_ylabel("GM (%)", fontsize=11)
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=6, fontsize=9, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("G-mean Under Label Delay (Real Datasets)", fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path.name}")


def plot_delta_heatmap(run_df: pd.DataFrame, out_path: Path):
    """Heatmap: learner × Δ%, GM averaged across all datasets."""
    pivot = run_df.groupby(["learner", "delta_pct"])["GM"].mean() \
                  .unstack("delta_pct").reindex(LEARNER_ORDER)
    pivot.columns = [DELTA_LABELS[c] for c in pivot.columns]
    
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="RdYlGn",
                linewidths=0.5, ax=ax, cbar_kws={"label": "GM (%)"})
    ax.set_title("Mean G-mean (%) — all datasets combined",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Δ (% of stream size)", fontsize=11)
    ax.set_ylabel("Learner", fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path.name}")


def plot_all_metrics(run_df: pd.DataFrame, out_path: Path):
    """All metrics vs Δ% for each dataset."""
    mean_df = run_df.groupby(["dataset", "learner", "delta_pct"])[METRICS] \
                    .mean().reset_index()
    
    fig, axes = plt.subplots(len(METRICS), len(DATASETS),
                             figsize=(6*len(DATASETS), 4*len(METRICS)),
                             sharey="row")
    if len(DATASETS) == 1:
        axes = axes.reshape(-1, 1)
    
    for ri, metric in enumerate(METRICS):
        for ci, dset in enumerate(DATASETS):
            ax  = axes[ri][ci]
            sub = mean_df[mean_df["dataset"] == dset]
            for learner in LEARNER_ORDER:
                lsub = sub[sub["learner"] == learner].sort_values("delta_pct")
                if lsub.empty: continue
                ax.plot(lsub["delta_pct"], lsub[metric], marker="o", label=learner,
                        color=COLORS.get(learner), linewidth=1.8, markersize=5)
            ax.set_xticks(DELTA_VALUES)
            ax.set_xticklabels([f"{d}%" for d in DELTA_VALUES])
            ax.grid(True, alpha=0.3)
            if ri == 0:            ax.set_title(dset, fontsize=12, fontweight="bold")
            if ci == 0:            ax.set_ylabel(METRIC_LABELS[metric], fontsize=11)
            if ri == len(METRICS)-1: ax.set_xlabel("Δ (%)", fontsize=10)
    
    # Place legend to the right of the plots
    handles, labels = axes[0][-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right",
               fontsize=9, bbox_to_anchor=(0.98, 0.5))
    fig.suptitle("All Metrics vs Δ% by Dataset", fontsize=14, y=0.995)
    plt.tight_layout(rect=[0, 0, 0.88, 0.99])  # Leave space for legend on right
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path.name}")


# ── Console summary ────────────────────────────────────────────────────────────

def print_summary(run_df: pd.DataFrame):
    print("\n" + "="*70)
    print("GM (%) by learner and Δ% — mean across all datasets")
    print("="*70)
    pivot = run_df.groupby(["learner", "delta_pct"])["GM"].mean() \
                  .unstack("delta_pct").reindex(LEARNER_ORDER).round(2)
    pivot.columns = [DELTA_LABELS[c] for c in pivot.columns]
    print(pivot.to_string())

    print("\n" + "="*70)
    print("Monotonicity check: does GM degrade with increasing Δ%?")
    print("="*70)
    for learner in LEARNER_ORDER:
        sub  = run_df[run_df["learner"] == learner]
        means = sub.groupby("delta_pct")["GM"].mean()
        vals  = [means.get(d, np.nan) for d in DELTA_VALUES]
        mono  = all(vals[i] >= vals[i+1]
                    for i in range(len(vals)-1)
                    if not np.isnan(vals[i]) and not np.isnan(vals[i+1]))
        drop  = round(vals[-1] - vals[0], 2) \
                if not np.isnan(vals[0]) and not np.isnan(vals[-1]) else np.nan
        print(f"  {learner:<20s}  monotone={str(mono):<5s}  "
              f"drop Δ0%→Δ1%={drop:+.2f}%")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("Real Dataset Analysis — Label Delay Effects")
    print("=" * 70)
    print(f"Results root  : {RESULTS_ROOT}")
    print(f"Analysis dir  : {ANALYSIS_DIR}")
    print(f"Window size   : {WINDOW_SIZE:,} events\n")

    # ── Load and compute ──────────────────────────────────────────────────────
    run_df = load_and_compute(RESULTS_ROOT)

    # ── Dataset-specific tables ───────────────────────────────────────────────
    print("Building dataset tables ...")
    all_tables = []
    for dataset in DATASETS:
        if dataset not in run_df["dataset"].values:
            print(f"  SKIP: {dataset} (no data)")
            continue
        
        table = build_dataset_table(run_df, dataset)
        out_cols = [c for c in table.columns]
        table[out_cols].to_csv(ANALYSIS_DIR / f"table_{dataset}.csv", index=False)
        print(f"  Saved: table_{dataset}.csv")
        
        t2 = table[out_cols].copy()
        t2.insert(0, "dataset", dataset)
        all_tables.append(t2)
    
    if all_tables:
        pd.concat(all_tables, ignore_index=True).to_csv(
            ANALYSIS_DIR / "table_all_datasets.csv", index=False)
        print("  Saved: table_all_datasets.csv\n")

    # ── Plots ─────────────────────────────────────────────────────────────────
    print("Generating plots ...")
    plot_degradation_curves(run_df, ANALYSIS_DIR / "degradation_curves.png")
    plot_delta_heatmap(run_df, ANALYSIS_DIR / "delta_heatmap_GM.png")
    plot_all_metrics(run_df, ANALYSIS_DIR / "all_metrics_vs_delta.png")

    # ── Console summary ───────────────────────────────────────────────────────
    print_summary(run_df)

    print(f"\nAll outputs written to: {ANALYSIS_DIR}")
    print("Done.")


if __name__ == "__main__":
    main()
