"""
regime_analysis.py -- (1) real track: G-mean per stream regime, each oversampler vs its
own base; (2) synthetic track: matched cheap-base (HAT) comparison incl. CSMOTE_HAT/RB_HAT.

Real metrics per cell (whole stream, no post-drift filter):
  GM_win  : paper protocol (scripts/real/analyze_real.py) - sliding window W=50,000,
            mean over events, empty-class windows count as 0.
  GM_all  : whole-stream G-mean = sqrt(recall_0 * recall_1).
  Rmin    : whole-stream recall of the dataset's minority class.
Synthetic metrics: exactly analyze_delay_revision (post-drift filter + window).

Outputs -> <root>/analysis/regime_real_cell_metrics.csv, regime_real_summary.csv,
           matched_base_synthetic_summary.csv
"""
from __future__ import annotations

import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # scripts/revision
import io_revision as io
import analyze_delay_revision as adr

ROOT = io.DEFAULT_ROOT
OUT = ROOT / "analysis"
REGIME = {"Elec": "churny", "Insects": "churny", "PAKDD": "stable prior", "CreditCard": "stable prior",
          "KDDCup": "bursty minority", "Covertype": "bursty minority"}
# oversampler -> its own base (reference) learner
BASE = {"CSMOTE": "ARF", "VFCSMOTE_ARF": "ARF", "VFCSMOTE_HAT": "HAT", "VFCSMOTE_KNN": "KNN",
        "VFCSMOTE_NV": "NV", "VFCSMOTE_SWT": "SWT", "OOB": "OzaBag", "UOB": "OzaBag", "RB": "SWT",
        "CSMOTE_HAT": "HAT", "RB_HAT": "HAT"}


def _real_cell(rec):
    df = pd.read_parquet(rec["path"], columns=["true_class", "pred_class"])
    tc, pc = df["true_class"].to_numpy(), df["pred_class"].to_numpy()
    r = [float((pc[tc == c] == c).mean()) if (tc == c).any() else np.nan for c in (0, 1)]
    mino = int((tc == 1).mean() < 0.5)
    w = adr.window_metrics(tc, pc, 50_000)
    return {"dataset": rec["group"], "learner": rec["learner"], "delta_pct": rec["sweep"],
            "seed": rec["seed"], "GM_win": w["GM"], "GM_all": 100 * np.sqrt(r[0] * r[1]),
            "Rmin": 100 * r[mino], "Rmaj": 100 * r[1 - mino]}


def real():
    cfg = io.real_config(ROOT)
    cells = io.list_delay_cells(cfg)
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_real_cell, cells.to_dict("records"), chunksize=40))
    df = pd.DataFrame(rows)
    df["regime"] = df.dataset.map(REGIME)
    cost = pd.concat(pd.read_csv(f).assign(dataset=os.path.basename(f).split("__")[0])
                     for f in glob.glob(str(cfg.delay_dir / "*__costStats.csv")))
    cost["ms_per_inst"] = cost.cpu_ms / cost.n_instances
    df = df.merge(cost[["dataset", "learner", "delta_pct", "seed", "ms_per_inst"]],
                  on=["dataset", "learner", "delta_pct", "seed"], how="left")
    df.to_csv(OUT / "regime_real_cell_metrics.csv", index=False)
    return df


def _syn_hat_cell(path):
    cfg = io.synthetic_config(ROOT)
    meta = cfg.parse(os.path.basename(path))
    grad = adr.is_gradual(meta["group"])
    df = pd.read_csv(path, usecols=["t_arrival", "true_class", "pred_class"])
    df = df[df.t_arrival >= (adr.THRESH_GRADUAL if grad else adr.THRESH_SUDDEN)]
    m = adr.window_metrics(df.true_class.to_numpy(), df.pred_class.to_numpy(),
                           adr.WINDOW_GRADUAL if grad else adr.WINDOW_SUDDEN)
    return {"stream": meta["group"], "learner": meta["learner"], "rho": meta["sweep"],
            "seed": meta["seed"], **m}


def synthetic():
    old = pd.read_parquet(OUT / "delay_synthetic_cell_metrics.parquet")
    files = [f for f in glob.glob(str(ROOT / "syn_delay_hat" / "*.csv")) if "Stats" not in f]
    with ProcessPoolExecutor(max_workers=8) as ex:
        new = pd.DataFrame(list(ex.map(_syn_hat_cell, files)))
    met = pd.concat([old[["stream", "learner", "rho", "seed", "GM", "R1", "R0"]],
                     new[["stream", "learner", "rho", "seed", "GM", "R1", "R0"]]])
    cost = pd.concat([pd.read_csv(f).assign(stream=os.path.basename(f).split("__")[1])
                      for d in ("syn_delay", "syn_delay_hat")
                      for f in glob.glob(str(ROOT / d / "*costStats.csv"))])
    cost["ms_per_inst"] = cost.cpu_ms / cost.n_instances
    cost["syn_per_inst"] = cost.n_replayed / cost.n_instances
    met = met.merge(cost[["stream", "learner", "rho", "seed", "ms_per_inst", "syn_per_inst", "pending_max"]],
                    on=["stream", "learner", "rho", "seed"], how="left")
    return met


def gain_table(cell, group, sweep, metric):
    """Mean over seeds per (group, learner, sweep), then oversampler minus own base."""
    m = cell.groupby([group, "learner", sweep])[metric].mean().unstack("learner")
    out = {}
    for o, b in BASE.items():
        if o in m and b in m:
            out[f"{o} - {b}"] = m[o] - m[b]
    return m, pd.DataFrame(out)


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    OUT.mkdir(exist_ok=True)
    r = real()
    order = ["Elec", "Insects", "PAKDD", "CreditCard", "KDDCup", "Covertype"]
    print("seeds per cell:", r.groupby(["dataset", "learner", "delta_pct"]).size().unique())
    for metric in ("GM_all", "GM_win", "Rmin"):
        m, g = gain_table(r, "dataset", "delta_pct", metric)
        lvl = m.groupby("dataset").mean().loc[order]          # mean over delta
        print(f"\n=== REAL {metric}: level per dataset (mean over delta, seeds) ===")
        print(lvl.round(1).to_string())
        print(f"--- REAL {metric}: gain over own base (points) ---")
        print(g.groupby("dataset").mean().loc[order].round(1).to_string())
    m, g = gain_table(r, "dataset", "delta_pct", "GM_all")
    print("\n--- REAL GM_all gain over own base, by delta (mean over datasets) ---")
    print(g.groupby("delta_pct").mean().round(1).to_string())
    summ = r.groupby(["regime", "dataset", "learner", "delta_pct"])[["GM_all", "GM_win", "Rmin", "Rmaj", "ms_per_inst"]].agg(["mean", "std"])
    summ.columns = ["_".join(c) for c in summ.columns]
    summ.reset_index().to_csv(OUT / "regime_real_summary.csv", index=False)

    s = synthetic()
    keep = ["HAT", "VFCSMOTE_HAT", "CSMOTE_HAT", "RB_HAT", "OzaBag", "OOB", "UOB", "ARF", "CSMOTE", "VFCSMOTE_ARF", "RB"]
    s["family"] = s.stream.str.split("_").str[0]
    s["ratio"] = s.stream.str.split("_").str[1]
    ss = s[s.learner.isin(keep)]
    print("\n=== SYNTHETIC GM (paper protocol), mean over streams+seeds, by rho ===")
    print(ss.groupby(["learner", "rho"]).GM.mean().unstack("rho").loc[keep].round(1).to_string())
    print("\n=== SYNTHETIC GM by imbalance ratio (mean over rho) ===")
    print(ss.groupby(["learner", "ratio"]).GM.mean().unstack("ratio").loc[keep].round(1).to_string())
    print("\n=== SYNTHETIC cost: CPU ms/instance and synthetics/instance (rho=0) ===")
    print(ss[ss.rho == 0].groupby("learner")[["ms_per_inst", "syn_per_inst"]].mean().loc[keep].round(3).to_string())
    m, g = gain_table(s, "stream", "rho", "GM")
    print("\n--- SYNTHETIC GM gain over own base, by rho (mean over 12 streams) ---")
    print(g.groupby("rho").mean().round(1).to_string())
    print("\n--- SYNTHETIC GM gain over own base: streams won / 12 (mean over rho) ---")
    gs = g.groupby("stream").mean()
    print(pd.DataFrame({"mean_gain": gs.mean().round(1), "wins": (gs > 0).sum()}).to_string())
    out = ss.groupby(["stream", "learner", "rho"])[["GM", "R1", "R0", "ms_per_inst", "syn_per_inst"]].mean().reset_index()
    out.to_csv(OUT / "matched_base_synthetic_summary.csv", index=False)
