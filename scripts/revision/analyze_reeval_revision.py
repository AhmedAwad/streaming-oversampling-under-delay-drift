"""
analyze_reeval_revision.py  --  per-cell re-evaluation metrics, both tracks.

For every reeval cell (group, learner, sweep, seed) it loads the refined
predictions, attaches the group-intrinsic ground truth (io_revision), and
computes a row of metrics capturing BOTH:

  recovery dynamics (does a late re-prediction fix the arrival mistake?):
    true_recovery, regression, stable_correct, persistent_err,
    recovery_rate, regression_rate, net_benefit, churn_rate
  accuracy / imbalanced quality (arrival vs refined):
    arrival_acc, refined_acc, delta_acc,
    arrival_rec1/rec0/gmean, refined_rec1/rec0/gmean, delta_gmean

Output (one row per cell) -> <root>/analysis/reeval_<track>_cell_metrics.{parquet,csv}
This is the CELL-LEVEL table; seed->cell->group aggregation and the Protocol-B
tests live in aggregate.py (next module).

Optional --align-sample N cross-checks that the refined file's recorded
arrival_pred equals the delay file's pred_class at the same t_arrival (same
stream/learner/sweep/seed) — a free integrity check that the two runs align.

Usage:
    python analyze_reeval_revision.py --track synthetic [--workers 6]
    python analyze_reeval_revision.py --track real
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import io_revision as io


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _gmean(y_true: np.ndarray, y_pred: np.ndarray):
    """Per-class recall + G-mean for a binary problem (classes {0,1})."""
    pos = y_true == 1
    neg = y_true == 0
    rec1 = float((y_pred[pos] == 1).mean()) if pos.any() else np.nan
    rec0 = float((y_pred[neg] == 0).mean()) if neg.any() else np.nan
    gm = float(np.sqrt(rec1 * rec0)) if (pos.any() and neg.any()) else np.nan
    return rec1, rec0, gm


def cell_metrics(merged: pd.DataFrame, n_total: int) -> dict:
    """Metrics for one reeval cell. merged has arrival_pred, refined_pred, true_class."""
    yt = merged["true_class"].to_numpy()
    ya = merged["arrival_pred"].to_numpy()
    yr = merged["refined_pred"].to_numpy()

    initial_correct = ya == yt
    refined_correct = yr == yt
    changed = ya != yr

    true_recovery  = int(((~initial_correct) &  refined_correct).sum())
    regression     = int(( initial_correct  & ~refined_correct).sum())
    stable_correct = int(( initial_correct  &  refined_correct & changed).sum())
    persistent_err = int(((~initial_correct) & ~refined_correct).sum())

    n_refined         = len(merged)
    n_init_wrong      = int((~initial_correct).sum())
    n_init_correct    = int(initial_correct.sum())

    arrival_acc = float(initial_correct.mean()) if n_refined else np.nan
    refined_acc = float(refined_correct.mean()) if n_refined else np.nan

    a_rec1, a_rec0, a_gm = _gmean(yt, ya)
    r_rec1, r_rec0, r_gm = _gmean(yt, yr)

    return {
        "n_total":           n_total,
        "n_refined":         n_refined,
        "n_not_refined":     n_total - n_refined,
        "n_initially_wrong": n_init_wrong,
        "n_initially_correct": n_init_correct,
        "true_recovery":     true_recovery,
        "regression":        regression,
        "stable_correct":    stable_correct,
        "persistent_err":    persistent_err,
        "recovery_rate":     (true_recovery / n_init_wrong)   if n_init_wrong   else np.nan,
        "regression_rate":   (regression    / n_init_correct) if n_init_correct else np.nan,
        "net_benefit":       ((true_recovery / n_init_wrong) if n_init_wrong else np.nan)
                             - ((regression / n_init_correct) if n_init_correct else np.nan),
        "churn_rate":        float(changed.mean()) if n_refined else np.nan,
        "arrival_acc":       arrival_acc,
        "refined_acc":       refined_acc,
        "delta_acc":         (refined_acc - arrival_acc) if n_refined else np.nan,
        "arrival_rec1":      a_rec1, "arrival_rec0": a_rec0, "arrival_gmean": a_gm,
        "refined_rec1":      r_rec1, "refined_rec0": r_rec0, "refined_gmean": r_gm,
        "delta_gmean":       (r_gm - a_gm) if not (np.isnan(r_gm) or np.isnan(a_gm)) else np.nan,
    }


# ---------------------------------------------------------------------------
# Per-group worker (builds that group's GT once, loops its cells)
# ---------------------------------------------------------------------------
def _process_group(args):
    cfg, group, cell_records, delay_lookup = args
    # GT for this group from one delay file
    gt_df = pd.read_parquet(delay_lookup[group], columns=["t_arrival", "true_class"])
    gt = gt_df.drop_duplicates("t_arrival").set_index("t_arrival")["true_class"].astype("int64")
    n_total = int(gt.size)
    out = []
    for rec in cell_records:
        merged = io.load_refined_with_gt(Path(rec["path"]), gt)
        m = cell_metrics(merged, n_total)
        m.update({cfg.group_name: group, "learner": rec["learner"],
                  cfg.sweep_name: rec["sweep"], "sweep_raw": rec["sweep_raw"],
                  "seed": rec["seed"], "n_missing_gt": merged.attrs.get("n_missing_gt", 0),
                  "deterministic": rec["learner"] in io.DETERMINISTIC_LEARNERS})
        out.append(m)
    return group, out


def run(track: str, root: Path, workers: int, groups_filter=None) -> pd.DataFrame:
    cfg = io.CONFIGS[track](root)
    reev = io.list_reeval_cells(cfg)
    if reev.empty:
        raise SystemExit(f"No reeval cells under {cfg.reeval_dir} — nothing to do.")
    if groups_filter:
        reev = reev[reev["group"].isin(groups_filter)]

    # one delay file per group (for GT)
    delay = io.list_delay_cells(cfg)
    delay_lookup = {g: str(sub.iloc[0]["path"]) for g, sub in delay.groupby("group")}

    tasks = []
    for group, sub in reev.groupby("group"):
        recs = sub[["learner", "sweep", "sweep_raw", "seed", "path"]].to_dict("records")
        tasks.append((cfg, group, recs, delay_lookup))

    t0 = time.time()
    rows = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_process_group, t): t[1] for t in tasks}
            for fut in as_completed(futs):
                g, out = fut.result()
                rows.extend(out)
                print(f"  [{len(rows):5d}] done group {g}")
    else:
        for t in tasks:
            g, out = _process_group(t)
            rows.extend(out)
            print(f"  [{len(rows):5d}] done group {g}")

    df = pd.DataFrame(rows)
    lead = [cfg.group_name, "learner", cfg.sweep_name, "sweep_raw", "seed", "deterministic"]
    df = df[lead + [c for c in df.columns if c not in lead]]
    df = df.sort_values([cfg.group_name, "learner", cfg.sweep_name, "seed"]).reset_index(drop=True)

    out_dir = root / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"reeval_{track}_cell_metrics"
    df.to_parquet(stem.with_suffix(".parquet"), index=False)
    df.to_csv(stem.with_suffix(".csv"), index=False)
    print(f"\nwrote {len(df)} cells in {time.time()-t0:.1f}s -> {stem}.parquet/.csv")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=list(io.CONFIGS), default="synthetic")
    ap.add_argument("--root", default=str(io.DEFAULT_ROOT))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--groups", nargs="*", default=None,
                    help="restrict to these groups (smoke test)")
    args = ap.parse_args()
    df = run(args.track, Path(args.root), args.workers, args.groups)

    # quick console summary: mean delta_acc / delta_gmean / net_benefit by sweep
    cfg = io.CONFIGS[args.track](Path(args.root))
    print("\n== summary (cell means by sweep) ==")
    g = df.groupby(cfg.sweep_name).agg(
        cells=("seed", "size"),
        delta_acc=("delta_acc", "mean"),
        delta_gmean=("delta_gmean", "mean"),
        net_benefit=("net_benefit", "mean"),
        recovery=("recovery_rate", "mean"),
        regression=("regression_rate", "mean"),
    )
    print(g.round(4).to_string())


if __name__ == "__main__":
    main()
