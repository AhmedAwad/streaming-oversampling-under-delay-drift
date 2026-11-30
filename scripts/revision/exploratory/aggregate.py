"""
aggregate.py  --  seed->cell->group aggregation, Protocol-B statistics, and a
v1-vs-revision conclusion comparison.  Track-agnostic: consumes a cell-metrics
table (one row per group/learner/sweep/seed) from analyze_reeval_revision.py (or,
later, the delay analyzer) and a column mapping.

Reporting protocol (agreed, Revision.md Update 1):
  1. seed -> cell : mean (and SD) across seeds per (group, learner, sweep).
                    Deterministic learners (NV/KNN) have identical seeds -> SD 0.
  2. reporting unit = the GROUPS (12 synthetic streams). Every reported value is
     mean +/- SD ACROSS GROUPS of the per-group seed-means.

Protocol B statistics (no extra deps; scipy + statsmodels):
  - Friedman omnibus across learners per sweep (are learners different?).
  - Per-learner Wilcoxon signed-rank of the per-group value vs 0 (does this learner
    significantly benefit?), Holm-corrected over the learner family within a sweep.

v1-vs-revision comparison (isolates the reviewer's methodology):
  - v1 emulation   : single seed (REP_SEED), UNCORRECTED Wilcoxon.
  - revision       : 10-seed mean, Holm-CORRECTED Wilcoxon.
  Reports: learner-rank correlation (Spearman/Kendall) + rank flips, and which
  per-learner significance verdicts change (sig<->ns).

Usage:
    python aggregate.py --track synthetic --kind reeval --metric delta_gmean
"""
from __future__ import annotations

import argparse
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare, spearmanr, kendalltau
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # scripts/revision
import io_revision as io

REP_SEED = 1009          # single-seed stand-in for the v1 protocol
ALPHA = 0.05


# ---------------------------------------------------------------------------
def _collapse_seeds(df, group_col, sweep_col, metric, seeds="all"):
    """
    Per (group, learner, sweep): aggregate the metric across seeds.
    seeds='all'  -> mean over all seeds (revision)
    seeds=<int>  -> keep only that seed (v1 emulation); deterministic learners,
                    which may not carry that exact seed, fall back to their single
                    representative value (all seeds identical).
    Returns a tidy frame: group, learner, sweep, value.
    """
    if seeds == "all":
        g = (df.groupby([group_col, "learner", sweep_col])[metric]
               .mean().reset_index().rename(columns={metric: "value"}))
        return g
    # single-seed slice
    sub = df[df["seed"] == seeds]
    present = set(zip(sub[group_col], sub["learner"], sub[sweep_col]))
    # deterministic learners / any cell missing REP_SEED -> take first available seed
    missing = df[~df.set_index([group_col, "learner", sweep_col]).index.isin(present)]
    if not missing.empty:
        fallback = (missing.sort_values("seed")
                    .groupby([group_col, "learner", sweep_col], as_index=False).first())
        sub = pd.concat([sub, fallback], ignore_index=True)
    g = (sub.groupby([group_col, "learner", sweep_col])[metric]
           .mean().reset_index().rename(columns={metric: "value"}))
    return g


def _across_groups(cell, sweep_col):
    """Per (learner, sweep): mean/SD/n ACROSS groups + average rank (higher=better)."""
    agg = (cell.groupby(["learner", sweep_col])["value"]
             .agg(mean="mean", sd="std", n="size").reset_index())
    # average rank across groups, per sweep (rank 1 = best within each group)
    ranks = []
    for sw, sub in cell.groupby(sweep_col):
        piv = sub.pivot_table(index="group", columns="learner", values="value")
        r = piv.rank(axis=1, ascending=False).mean(axis=0)
        ranks.append(r.rename("avg_rank").reset_index().assign(**{sweep_col: sw}))
    rank_df = pd.concat(ranks, ignore_index=True)[["learner", sweep_col, "avg_rank"]]
    return agg.merge(rank_df, on=["learner", sweep_col], how="left")


def _wilcoxon_vs_zero(cell, sweep_col, correct):
    """Per (learner, sweep): Wilcoxon signed-rank of per-group value vs 0.
    correct=True -> Holm over the learner family within each sweep."""
    rows = []
    for sw, sub in cell.groupby(sweep_col):
        recs = []
        for lrn, g2 in sub.groupby("learner"):
            v = g2["value"].to_numpy()
            v = v[~np.isnan(v)]
            if len(v) < 3 or np.allclose(v, 0):
                p, stat = np.nan, np.nan
            else:
                try:
                    stat, p = wilcoxon(v, alternative="two-sided", zero_method="wilcox")
                except ValueError:
                    p, stat = np.nan, np.nan
            recs.append({"learner": lrn, sweep_col: sw, "median": float(np.median(v)) if len(v) else np.nan,
                         "p_raw": p})
        rdf = pd.DataFrame(recs)
        mask = rdf["p_raw"].notna()
        rdf["p_adj"] = np.nan
        if correct and mask.any():
            rdf.loc[mask, "p_adj"] = multipletests(rdf.loc[mask, "p_raw"], method="holm")[1]
        else:
            rdf.loc[mask, "p_adj"] = rdf.loc[mask, "p_raw"]
        rdf["significant"] = rdf["p_adj"] < ALPHA
        rows.append(rdf)
    return pd.concat(rows, ignore_index=True)


def _pairwise(cell, sweep_col, correct):
    """Per sweep: Wilcoxon signed-rank between every learner PAIR on the paired
    per-group values. correct=True -> Holm over all pairs within the sweep.
    Returns a frame with p_raw, p_adj, sig per (sweep, a, b)."""
    rows = []
    for sw, sub in cell.groupby(sweep_col):
        piv = sub.pivot_table(index="group", columns="learner", values="value")
        learners = list(piv.columns)
        pairs, praw = [], []
        for a, b in combinations(learners, 2):
            d = (piv[a] - piv[b]).dropna().to_numpy()
            if len(d) >= 3 and not np.allclose(d, 0):
                try:
                    _, p = wilcoxon(d, alternative="two-sided", zero_method="wilcox")
                except ValueError:
                    p = np.nan
            else:
                p = np.nan
            pairs.append((a, b)); praw.append(p)
        praw = np.asarray(praw, float)
        padj = np.full_like(praw, np.nan)
        mask = ~np.isnan(praw)
        if correct and mask.any():
            padj[mask] = multipletests(praw[mask], method="holm")[1]
        else:
            padj[mask] = praw[mask]
        for (a, b), pr, pa in zip(pairs, praw, padj):
            rows.append({sweep_col: sw, "a": a, "b": b, "p_raw": pr, "p_adj": pa,
                         "sig": bool(pa < ALPHA)})
    return pd.DataFrame(rows)


# Nemenyi critical values q_alpha (alpha=0.05), studentized range / sqrt(2),
# indexed by k = number of treatments (Demsar 2006, Table 5).
NEMENYI_Q05 = {2:1.960, 3:2.343, 4:2.569, 5:2.728, 6:2.850, 7:2.949, 8:3.031,
               9:3.102, 10:3.164, 11:3.219, 12:3.268, 13:3.313, 14:3.354,
               15:3.391, 16:3.426, 17:3.458, 18:3.489, 19:3.517, 20:3.544}

# Planned efficacy family: does oversampling help each base learner?
PLANNED_PAIRS = [(f"VFCSMOTE_{b}", b) for b in ("ARF", "HAT", "KNN", "NV", "SWT")]


def _avg_ranks(cell, sweep_col, sweep_val):
    """Average rank per learner (rank 1 = best = highest value) across groups."""
    sub = cell[cell[sweep_col] == sweep_val]
    piv = sub.pivot_table(index="group", columns="learner", values="value")
    return piv.rank(axis=1, ascending=False).mean(axis=0), piv.shape[0]


def _nemenyi(cell, sweep_col):
    """Friedman + Nemenyi all-pairs post-hoc per sweep. Returns dict per sweep:
    {avg_rank: Series, N, k, CD, sig_pairs: list[(a,b,diff)]}."""
    res = {}
    for sw in sorted(cell[sweep_col].unique()):
        ar, N = _avg_ranks(cell, sweep_col, sw)
        k = ar.size
        CD = NEMENYI_Q05[k] * np.sqrt(k * (k + 1) / (6.0 * N))
        d = ar.to_dict()
        sig = [(a, b, abs(d[a] - d[b])) for a, b in combinations(ar.index, 2)
               if abs(d[a] - d[b]) > CD]
        res[sw] = {"avg_rank": ar.sort_values(), "N": N, "k": k, "CD": CD, "sig_pairs": sig}
    return res


def _planned_holm(cell, sweep_col, pairs):
    """Per sweep: Wilcoxon signed-rank for each planned (a,b) pair across groups,
    Holm-corrected over the family. value(a)-value(b); positive => a better."""
    rows = []
    for sw in sorted(cell[sweep_col].unique()):
        sub = cell[cell[sweep_col] == sw]
        piv = sub.pivot_table(index="group", columns="learner", values="value")
        praw, meta = [], []
        for a, b in pairs:
            if a not in piv or b not in piv:
                praw.append(np.nan); meta.append((a, b, np.nan)); continue
            diff = (piv[a] - piv[b]).dropna().to_numpy()
            med = float(np.median(diff)) if len(diff) else np.nan
            if len(diff) >= 3 and not np.allclose(diff, 0):
                try:
                    _, p = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
                except ValueError:
                    p = np.nan
            else:
                p = np.nan
            praw.append(p); meta.append((a, b, med))
        praw = np.asarray(praw, float); padj = np.full_like(praw, np.nan)
        mask = ~np.isnan(praw)
        if mask.any():
            padj[mask] = multipletests(praw[mask], method="holm")[1]
        for (a, b, med), pr, pa in zip(meta, praw, padj):
            rows.append({sweep_col: sw, "better": a, "base": b, "median_diff": med,
                         "p_raw": pr, "p_holm": pa, "sig": bool(pa < ALPHA)})
    return pd.DataFrame(rows)


def _plot_cd(nem, sweep_col, metric, out_path):
    """Classic Demsar critical-difference diagram per sweep (stacked subplots)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sweeps = sorted(nem.keys())
    fig, axes = plt.subplots(len(sweeps), 1, figsize=(10, 2.2 * len(sweeps)))
    if len(sweeps) == 1:
        axes = [axes]
    for ax, sw in zip(axes, sweeps):
        info = nem[sw]; ar = info["avg_rank"]; k = info["k"]; CD = info["CD"]
        lo, hi = 1, k
        ax.set_xlim(lo - 0.5, hi + 0.5); ax.set_ylim(0, 1)
        ax.hlines(0.75, lo, hi, color="k", lw=1)
        for x in range(lo, hi + 1):
            ax.vlines(x, 0.73, 0.77, color="k", lw=1); ax.text(x, 0.80, str(x), ha="center", fontsize=8)
        # CD bar
        ax.hlines(0.9, lo, lo + CD, color="k", lw=2)
        ax.text(lo + CD / 2, 0.93, f"CD={CD:.2f}", ha="center", fontsize=8)
        # learner labels, split left/right by rank
        order = list(ar.index); vals = ar.values
        n = len(order)
        for idx, (lrn, rank) in enumerate(zip(order, vals)):
            left = idx < n / 2
            y = 0.6 - (idx if left else n - 1 - idx) * (0.55 / (n / 2 + 1))
            xend = lo if left else hi
            ax.plot([rank, rank], [0.75, y], color="gray", lw=0.6)
            ax.plot([rank, xend], [y, y], color="gray", lw=0.6)
            ax.text(xend + (-0.1 if left else 0.1), y, f"{lrn} ({rank:.1f})",
                    ha="right" if left else "left", va="center", fontsize=7)
        ax.set_title(f"{sweep_col}={sw}  (N={info['N']} streams, k={k})", fontsize=9)
        ax.axis("off")
    fig.suptitle(f"Critical-difference diagram — {metric} (Nemenyi, alpha=0.05)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=140); plt.close(fig)


def _friedman(cell, sweep_col):
    """Friedman omnibus across learners per sweep (groups = blocks)."""
    out = []
    for sw, sub in cell.groupby(sweep_col):
        piv = sub.pivot_table(index="group", columns="learner", values="value").dropna(axis=0)
        if piv.shape[0] >= 3 and piv.shape[1] >= 3:
            stat, p = friedmanchisquare(*[piv[c].to_numpy() for c in piv.columns])
        else:
            stat, p = np.nan, np.nan
        out.append({sweep_col: sw, "n_groups": piv.shape[0], "n_learners": piv.shape[1],
                    "friedman_stat": stat, "friedman_p": p})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
def run(track, kind, metric, root, pairwise=False):
    cfg = io.CONFIGS[track](root)
    sweep_col = cfg.sweep_name
    group_col = cfg.group_name
    tbl = root / "analysis" / f"{kind}_{track}_cell_metrics.parquet"
    df = pd.read_parquet(tbl)
    # normalise the group column name to 'group' for internal pivots
    df = df.rename(columns={group_col: "group"})

    # ----- revision (10-seed, corrected) -----
    cell_rev = _collapse_seeds(df, "group", sweep_col, metric, seeds="all")
    rep_rev = _across_groups(cell_rev, sweep_col)
    wil_rev = _wilcoxon_vs_zero(cell_rev, sweep_col, correct=True)
    fried = _friedman(cell_rev, sweep_col)

    # ----- v1 emulation (single seed, uncorrected) -----
    cell_v1 = _collapse_seeds(df, "group", sweep_col, metric, seeds=REP_SEED)
    rep_v1 = _across_groups(cell_v1, sweep_col)
    wil_v1 = _wilcoxon_vs_zero(cell_v1, sweep_col, correct=False)

    # ----- merge into one comparison table -----
    rep = rep_rev.merge(rep_v1[["learner", sweep_col, "mean", "avg_rank"]],
                        on=["learner", sweep_col], suffixes=("_rev", "_v1"))
    sig = wil_rev[["learner", sweep_col, "p_adj", "significant"]].rename(
            columns={"p_adj": "p_rev", "significant": "sig_rev"}).merge(
          wil_v1[["learner", sweep_col, "p_raw", "significant"]].rename(
            columns={"p_raw": "p_v1", "significant": "sig_v1"}),
          on=["learner", sweep_col])
    comp = rep.merge(sig, on=["learner", sweep_col])
    comp["rank_shift"] = comp["avg_rank_v1"] - comp["avg_rank_rev"]
    comp["sig_flip"] = comp["sig_v1"] != comp["sig_rev"]

    # ----- pairwise between-learners (delay: absolute metrics) -----
    pw_summary = None
    if pairwise:
        pw_rev = _pairwise(cell_rev, sweep_col, correct=True).rename(
            columns={"p_adj": "p_rev", "sig": "sig_rev"})
        pw_v1 = _pairwise(cell_v1, sweep_col, correct=False).rename(
            columns={"p_raw": "p_v1", "sig": "sig_v1"})
        pw = pw_rev[[sweep_col, "a", "b", "p_rev", "sig_rev"]].merge(
             pw_v1[[sweep_col, "a", "b", "p_v1", "sig_v1"]], on=[sweep_col, "a", "b"])
        pw["flip"] = pw["sig_v1"] != pw["sig_rev"]
        pw.to_csv(root / "analysis" / f"{kind}_{track}_{metric}_pairwise.csv", index=False)
        pw_summary = (pw.groupby(sweep_col)
                        .agg(n_pairs=("flip", "size"),
                             sig_v1=("sig_v1", "sum"), sig_rev=("sig_rev", "sum"),
                             flips=("flip", "sum"),
                             lost=("flip", lambda s: int(((pw.loc[s.index, "sig_v1"]) & (~pw.loc[s.index, "sig_rev"])).sum())),
                             gained=("flip", lambda s: int(((~pw.loc[s.index, "sig_v1"]) & (pw.loc[s.index, "sig_rev"])).sum())))
                        .reset_index())

    out_dir = root / "analysis"
    comp = comp.sort_values([sweep_col, "avg_rank_rev"])
    comp.to_csv(out_dir / f"{kind}_{track}_{metric}_v1_vs_revision.csv", index=False)
    fried.to_csv(out_dir / f"{kind}_{track}_{metric}_friedman.csv", index=False)

    # ----- console verdict -----
    print(f"\n==== {track}/{kind}  metric={metric}  (v1=seed{REP_SEED} uncorrected  vs  revision=10-seed Holm) ====")
    print("\nFriedman omnibus (learners differ?):")
    print(fried.round(4).to_string(index=False))
    for sw in sorted(comp[sweep_col].unique()):
        c = comp[comp[sweep_col] == sw]
        rho_ranks = c.set_index("learner")[["avg_rank_v1", "avg_rank_rev"]]
        sr = spearmanr(rho_ranks["avg_rank_v1"], rho_ranks["avg_rank_rev"]).correlation
        kt = kendalltau(rho_ranks["avg_rank_v1"], rho_ranks["avg_rank_rev"]).correlation
        top_v1 = c.sort_values("avg_rank_v1")["learner"].iloc[0]
        top_rev = c.sort_values("avg_rank_rev")["learner"].iloc[0]
        print(f"\n--- {sweep_col}={sw} ---")
        print(f"  rank corr v1 vs revision:  Spearman={sr:.3f}  Kendall={kt:.3f}")
        print(f"  best learner:  v1={top_v1}   revision={top_rev}   {'(SAME)' if top_v1==top_rev else '(CHANGED)'}")
        if not pairwise:
            n_flip = int(c["sig_flip"].sum())
            print(f"  significance flips (vs 0): {n_flip} of {len(c)} learners")
            for _, r in c[c["sig_flip"]].iterrows():
                print(f"     {r['learner']:14} v1_sig={bool(r['sig_v1'])} (p={r['p_v1']:.3g}) -> "
                      f"rev_sig={bool(r['sig_rev'])} (p_adj={r['p_rev']:.3g})")
        max_shift = c.reindex(c["rank_shift"].abs().sort_values(ascending=False).index).iloc[0]
        print(f"  largest rank shift: {max_shift['learner']} ({max_shift['avg_rank_v1']:.2f} -> {max_shift['avg_rank_rev']:.2f})")
    if pw_summary is not None:
        print("\n== pairwise between-learners (does correction change which pairs differ?) ==")
        print("   sig_v1 = significant pairs, single-seed UNCORRECTED;  sig_rev = 10-seed HOLM-corrected")
        print(pw_summary.to_string(index=False))
        tot = pw_summary[["sig_v1", "sig_rev", "flips", "lost", "gained"]].sum()
        print(f"   TOTAL across sweeps: sig_v1={int(tot.sig_v1)}  sig_rev={int(tot.sig_rev)}  "
              f"flips={int(tot.flips)}  (lost={int(tot.lost)}, gained={int(tot.gained)})")
    print(f"\nwrote {out_dir / f'{kind}_{track}_{metric}_v1_vs_revision.csv'}")
    return comp, fried


def run_posthoc(track, kind, metric, root):
    """Defensible post-hoc for absolute metrics (delay GM): Friedman omnibus ->
    Nemenyi all-pairs CD (omnibus), + Holm-Wilcoxon on the planned oversampler-vs-
    base family (targeted efficacy). Writes CSVs + a CD diagram."""
    cfg = io.CONFIGS[track](root)
    sweep_col = cfg.sweep_name
    df = pd.read_parquet(root / "analysis" / f"{kind}_{track}_cell_metrics.parquet")
    df = df.rename(columns={cfg.group_name: "group"})
    cell = _collapse_seeds(df, "group", sweep_col, metric, seeds="all")

    fried = _friedman(cell, sweep_col)
    nem = _nemenyi(cell, sweep_col)
    planned = _planned_holm(cell, sweep_col, PLANNED_PAIRS)

    out = root / "analysis"
    planned.to_csv(out / f"{kind}_{track}_{metric}_planned_holm.csv", index=False)
    nem_rows = []
    for sw, info in nem.items():
        for a, b, d in info["sig_pairs"]:
            nem_rows.append({sweep_col: sw, "a": a, "b": b, "rank_diff": round(d, 3),
                             "CD": round(info["CD"], 3)})
    pd.DataFrame(nem_rows).to_csv(out / f"{kind}_{track}_{metric}_nemenyi_sig_pairs.csv", index=False)
    fig_path = out / f"{kind}_{track}_{metric}_cd_diagram.png"
    _plot_cd(nem, sweep_col, metric, fig_path)

    print(f"\n==== {track}/{kind}  {metric}  POST-HOC (Friedman + Nemenyi CD + planned Holm) ====")
    print("\nFriedman omnibus:")
    print(fried.round(4).to_string(index=False))
    print("\nNemenyi all-pairs (omnibus ranking):")
    for sw, info in nem.items():
        ar = info["avg_rank"]
        print(f"  {sweep_col}={sw}: N={info['N']} k={info['k']} CD={info['CD']:.2f} -> "
              f"{len(info['sig_pairs'])}/{info['k']*(info['k']-1)//2} pairs sig | "
              f"best={ar.index[0]}({ar.iloc[0]:.1f}) worst={ar.index[-1]}({ar.iloc[-1]:.1f})")
    print("\nPlanned family — does oversampling beat the base learner? (Holm over 5):")
    for sw in sorted(planned[sweep_col].unique()):
        print(f"  {sweep_col}={sw}:")
        for _, r in planned[planned[sweep_col] == sw].iterrows():
            verdict = "HELPS" if (r["sig"] and r["median_diff"] > 0) else \
                      ("HURTS" if (r["sig"] and r["median_diff"] < 0) else "ns")
            print(f"     {r['better']:14} vs {r['base']:4}  medianΔGM={r['median_diff']:+6.2f}  "
                  f"p_holm={r['p_holm']:.3g}  -> {verdict}")
    print(f"\nwrote CD diagram -> {fig_path}")
    print(f"wrote planned_holm + nemenyi_sig_pairs CSVs")
    return nem, planned, fried


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=list(io.CONFIGS), default="synthetic")
    ap.add_argument("--kind", default="reeval", choices=["reeval", "delay"])
    ap.add_argument("--metric", default="delta_gmean")
    ap.add_argument("--root", default=str(io.DEFAULT_ROOT))
    ap.add_argument("--pairwise", action="store_true",
                    help="add pairwise between-learners test (for absolute metrics like delay GM)")
    ap.add_argument("--posthoc", action="store_true",
                    help="Friedman + Nemenyi CD + planned-family Holm (the defensible delay protocol)")
    args = ap.parse_args()
    if args.posthoc:
        run_posthoc(args.track, args.kind, args.metric, Path(args.root))
    else:
        run(args.track, args.kind, args.metric, Path(args.root), pairwise=args.pairwise)


if __name__ == "__main__":
    main()
