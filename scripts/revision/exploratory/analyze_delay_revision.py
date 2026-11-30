"""
analyze_delay_revision.py  --  per-cell prequential-delayed windowed metrics,
seed-aware, both tracks.  Replicates the ORIGINAL protocol from
scripts/synthetic/analyze_validation_v4.py EXACTLY, but:
  - reads the new multi-seed Parquet via io_revision,
  - vectorises the sliding window (cumulative sums) instead of a per-event Python
    loop — mathematically identical (divide by n, nan treated as 0 via nansum),
    ~1000x faster.

Protocol (paper Section 4 CM-reset equivalent):
  - drift type from stream name (contains 'G' -> gradual).
  - post-drift filter: keep t_arrival >= 50_000 (sudden) / 55_000 (gradual).
  - sliding window W = 50_000 (sudden) / 45_000 (gradual) over the kept events,
    in file order (= runner write order, preserved through CSV->Parquet).
  - per-event windowed R1,R0,F1_1,F1_0,GM; cell value = mean over all kept events
    (nan windows contribute 0, denominator = n), x100.

Output -> <root>/analysis/delay_<track>_cell_metrics.{parquet,csv}, one row per
(group, learner, sweep, seed).  aggregate.py --kind delay consumes it.

Usage:
    python analyze_delay_revision.py --track synthetic [--workers 6]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # scripts/revision
import io_revision as io

METRICS = ["R1", "R0", "F1_1", "F1_0", "GM"]
WINDOW_SUDDEN, WINDOW_GRADUAL = 50_000, 45_000
THRESH_SUDDEN, THRESH_GRADUAL = 50_000, 55_000


def is_gradual(stream: str) -> bool:
    # gradual streams are the 'G' variants (seaG, sineG)
    return "G" in stream.split("_")[0]


def window_metrics(tc: np.ndarray, pc: np.ndarray, W: int) -> dict:
    """Vectorised sliding-window metrics; matches analyze_validation_v4 exactly."""
    n = len(tc)
    if n == 0:
        return {m: np.nan for m in METRICS}
    tp = ((tc == 1) & (pc == 1)).astype(np.int64)
    tn = ((tc == 0) & (pc == 0)).astype(np.int64)
    fp = ((tc == 0) & (pc == 1)).astype(np.int64)
    fn = ((tc == 1) & (pc == 0)).astype(np.int64)
    Ctp = np.concatenate([[0], np.cumsum(tp)])
    Ctn = np.concatenate([[0], np.cumsum(tn)])
    Cfp = np.concatenate([[0], np.cumsum(fp)])
    Cfn = np.concatenate([[0], np.cumsum(fn)])
    i = np.arange(n)
    lo = np.maximum(0, i - W + 1)
    wtp = Ctp[i + 1] - Ctp[lo]
    wtn = Ctn[i + 1] - Ctn[lo]
    wfp = Cfp[i + 1] - Cfp[lo]
    wfn = Cfn[i + 1] - Cfn[lo]
    with np.errstate(divide="ignore", invalid="ignore"):
        r1 = wtp / (wtp + wfn)
        r0 = wtn / (wtn + wfp)
        f1_1 = (2 * wtp) / (2 * wtp + wfp + wfn)
        f1_0 = (2 * wtn) / (2 * wtn + wfn + wfp)
        gm = np.sqrt(r0 * r1)
    out = {}
    for name, arr in zip(METRICS, [r1, r0, f1_1, f1_0, gm]):
        out[name] = float(np.nansum(arr) / n * 100.0)
    return out


def _process_group(args):
    cfg, group, recs = args
    grad = is_gradual(group)
    W = WINDOW_GRADUAL if grad else WINDOW_SUDDEN
    thr = THRESH_GRADUAL if grad else THRESH_SUDDEN
    out = []
    for rec in recs:
        df = pd.read_parquet(rec["path"], columns=["t_arrival", "true_class", "pred_class"])
        df = df[df["t_arrival"] >= thr]
        m = window_metrics(df["true_class"].to_numpy(), df["pred_class"].to_numpy(), W)
        m.update({cfg.group_name: group, "learner": rec["learner"],
                  cfg.sweep_name: rec["sweep"], "sweep_raw": rec["sweep_raw"],
                  "seed": rec["seed"], "is_gradual": grad, "n_events": int(len(df)),
                  "deterministic": rec["learner"] in io.DETERMINISTIC_LEARNERS})
        out.append(m)
    return group, out


def run(track, root, workers, groups_filter=None):
    cfg = io.CONFIGS[track](root)
    delay = io.list_delay_cells(cfg)
    if delay.empty:
        raise SystemExit(f"No delay cells under {cfg.delay_dir}")
    if groups_filter:
        delay = delay[delay["group"].isin(groups_filter)]
    tasks = [(cfg, g, sub[["learner", "sweep", "sweep_raw", "seed", "path"]].to_dict("records"))
             for g, sub in delay.groupby("group")]
    t0 = time.time()
    rows = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_process_group, t): t[1] for t in tasks}
            for fut in as_completed(futs):
                g, out = fut.result(); rows.extend(out)
                print(f"  [{len(rows):5d}] done group {g}")
    else:
        for t in tasks:
            g, out = _process_group(t); rows.extend(out)
            print(f"  [{len(rows):5d}] done group {g}")
    df = pd.DataFrame(rows)
    lead = [cfg.group_name, "learner", cfg.sweep_name, "sweep_raw", "seed", "deterministic", "is_gradual", "n_events"]
    df = df[lead + [c for c in df.columns if c not in lead]]
    df = df.sort_values([cfg.group_name, "learner", cfg.sweep_name, "seed"]).reset_index(drop=True)
    out_dir = root / "analysis"; out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"delay_{track}_cell_metrics"
    df.to_parquet(stem.with_suffix(".parquet"), index=False)
    df.to_csv(stem.with_suffix(".csv"), index=False)
    print(f"\nwrote {len(df)} cells in {time.time()-t0:.1f}s -> {stem}.parquet/.csv")
    return df, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=list(io.CONFIGS), default="synthetic")
    ap.add_argument("--root", default=str(io.DEFAULT_ROOT))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--groups", nargs="*", default=None)
    args = ap.parse_args()
    df, cfg = run(args.track, Path(args.root), args.workers, args.groups)
    print("\n== GM by sweep (cell mean across all cells) ==")
    print(df.groupby(cfg.sweep_name)["GM"].agg(["size", "mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
