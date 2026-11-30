"""
synthetic_recompute.py -- V1's synthetic tables recomputed on the revision data
(12 multi-drift streams, 10 seeds, whole-stream G-mean as in V1 Section 4.5).

  RQ2  dG = G_refined - G_arrival per (learner, rho), Wilcoxon over 12 streams
  RQ3  DiD = dG_oversampler - dG_base, Wilcoxon over 12 streams, Holm over all cells
  RQ4  Pareto front on (replays/N, refined G) as in V1, and on (CPU ms/instance, refined G)

Input : <root>/analysis/reeval_synthetic_cell_metrics.parquet, syn_delay cost/replay stats
Output: <root>/analysis/v1check_synthetic_{levels,did,pareto}.csv
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # scripts/revision
import io_revision as io

ROOT = io.DEFAULT_ROOT
OUT = ROOT / "analysis"
PAIRS = [("VFCSMOTE_ARF", "ARF"), ("VFCSMOTE_HAT", "HAT"), ("VFCSMOTE_KNN", "KNN"),
         ("VFCSMOTE_NV", "NV"), ("VFCSMOTE_SWT", "SWT"), ("CSMOTE", "ARF"),
         ("RB", "SWT"), ("OOB", "OzaBag"), ("UOB", "OzaBag")]


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def pareto(df, cost, gain):
    keep = []
    for i, r in df.iterrows():
        dom = ((df[cost] <= r[cost]) & (df[gain] >= r[gain]) &
               ((df[cost] < r[cost]) | (df[gain] > r[gain]))).any()
        keep.append(not dom)
    return keep


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    cell = pd.read_parquet(OUT / "reeval_synthetic_cell_metrics.parquet")
    # seed -> (stream, learner, rho)
    g = cell.groupby(["stream", "learner", "rho"])[["arrival_gmean", "refined_gmean", "delta_gmean"]].mean().reset_index()

    lvl = g.groupby(["learner", "rho"])[["arrival_gmean", "refined_gmean", "delta_gmean"]].mean().unstack("rho")
    print("=== refined G-mean by rho (mean over 12 streams) ===")
    ref = lvl["refined_gmean"].assign(mean=lambda d: d.mean(axis=1)).sort_values("mean", ascending=False)
    print(ref.round(3).to_string())
    print("\n=== arrival G-mean by rho ===")
    print(lvl["arrival_gmean"].loc[ref.index].round(3).to_string())

    print("\n=== RQ2: dG per learner x rho: mean, streams with dG>0 (of 12), Wilcoxon p ===")
    rows = []
    for (lr, rho), sub in g.groupby(["learner", "rho"]):
        d = sub.delta_gmean.values
        p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        rows.append((lr, rho, d.mean(), int((d > 0).sum()), p))
    rq2 = pd.DataFrame(rows, columns=["learner", "rho", "mean_dG", "n_pos", "p"])
    rq2["p_holm"] = holm(rq2.p)
    print(rq2.pivot(index="learner", columns="rho", values="mean_dG").loc[ref.index].round(4).to_string())
    print("cells with dG>0 on all 12 streams: %d / %d ; Holm-significant: %d" %
          ((rq2.n_pos == 12).sum(), len(rq2), (rq2.p_holm < 0.05).sum()))

    print("\n=== RQ3: DiD = dG_oversampler - dG_base (12 streams), Holm over 27 cells ===")
    w = g.pivot_table(index=["stream", "rho"], columns="learner", values="delta_gmean")
    rows = []
    for o, b in PAIRS:
        for rho, sub in (w[o] - w[b]).groupby("rho"):
            d = sub.values
            rows.append((o, b, rho, d.mean(), int((d > 0).sum()), int((d < 0).sum()),
                         wilcoxon(d).pvalue if np.any(d != 0) else 1.0))
    did = pd.DataFrame(rows, columns=["oversampler", "base", "rho", "mean_DiD", "pos", "neg", "p"])
    did["p_holm"] = holm(did.p)
    did["sig"] = np.where(did.p_holm < 0.05, "**", np.where(did.p < 0.05, "*", ""))
    print(did.round(4).to_string(index=False))
    did.to_csv(OUT / "v1check_synthetic_did.csv", index=False)

    # cost: replays/N and CPU ms/instance from the delay track (same learners, same rho)
    cost = pd.concat(pd.read_csv(f) for f in glob.glob(str(ROOT / "syn_delay" / "*costStats.csv")))
    cost["replay_ratio"] = cost.n_replayed / cost.n_instances
    cost["ms_per_inst"] = cost.cpu_ms / cost.n_instances
    c = cost[cost.rho > 0].groupby(["learner", "rho"])[["replay_ratio", "ms_per_inst"]].mean()
    par = lvl["refined_gmean"].stack().rename("refined_gmean").to_frame().join(c).reset_index()
    out = []
    for rho, sub in par.groupby("rho"):
        sub = sub.copy()
        sub["pareto_replays"] = pareto(sub, "replay_ratio", "refined_gmean")
        sub["pareto_cpu"] = pareto(sub, "ms_per_inst", "refined_gmean")
        out.append(sub)
    par = pd.concat(out)
    par.to_csv(OUT / "v1check_synthetic_pareto.csv", index=False)
    print("\n=== RQ4: Pareto-optimal learners per rho ===")
    for rho, sub in par.groupby("rho"):
        print(f"rho={rho}: on replays -> {sorted(sub[sub.pareto_replays].learner)}")
        print(f"          on CPU     -> {sorted(sub[sub.pareto_cpu].learner)}")
    print("\n=== cost table (mean over rho>0) ===")
    print(par.groupby("learner")[["refined_gmean", "replay_ratio", "ms_per_inst"]].mean().loc[ref.index].round(3).to_string())
    lvl.columns = [f"{a}_rho{b}" for a, b in lvl.columns]
    lvl.reset_index().to_csv(OUT / "v1check_synthetic_levels.csv", index=False)
