"""
real_framework.py -- links the framework axes to the real-track results (12 datasets).

Axes per dataset:
  drift density       : error drifts per 1,000 instances (Hoeffding tree + ADWIN on 0/1 loss, as V1)
                        prior changes per 1,000 instances (ADWIN on the label stream)
  minority share      : % of minority-class instances
  minority learnability (proxy, new): minority-class recall of the bare learners with no delay --
                        `learn_best` = best of the six bare learners, `learn_base` = the pair's own base.
Outcomes per dataset (from real_final_cells.parquet; whole-stream G-mean, mean over seeds):
  gain of each oversampler over its own base (arrival G-mean, mean over the 4 delays)
  winner: learner with the highest arrival G-mean (mean over delays), and its family

Outputs: results/tables/revision/real_framework_{axes,spearman,rule}.{csv,tex}
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_final as rf

PROFILE = rf.ROOT / "real_candidates" / "profiles" / "combined_profile.csv"
NAME = {"amazon-employee": "AmazonEmployee", "census": "Census", "poker-lsn-1-2vsAll": "Poker",
        "SPAM": "Spam", "twitter": "Twitter"}
HEAVY = ["ARF", "SWT", "VFCSMOTE_ARF", "VFCSMOTE_SWT"]
FAMILY = {**{l: "bare, drift-adaptive" for l in ["ARF", "HAT", "KNN", "SWT", "OzaBag"]}, "NV": "NB",
          **{l: "synthesis (VFC-SMOTE / C-SMOTE)" for l in rf.VFC + ["CSMOTE", "CSMOTE_HAT"]},
          "OOB": "OOB / UOB", "UOB": "OOB / UOB"}

if __name__ == "__main__":
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    prof = pd.read_csv(PROFILE)
    prof["dataset"] = prof.dataset.replace(NAME)
    prof = prof[prof.dataset.isin(rf.DATASETS)].set_index("dataset")[["n_instances", "drifts_per_1k", "changes_per_1k", "minority_pct"]]

    cells = pd.read_parquet(rf.CACHE)
    cells = cells[cells.learner.isin(rf.BARE + rf.VFC + rf.OTHER)]
    cells = cells[~((cells.dataset == "AmazonEmployee") & cells.learner.isin(HEAVY))]
    d = cells.dropna(subset=["arrival_gmean"])
    s = d.groupby(["dataset", "learner", "delta"])[["arrival_gmean", "arrival_rec_min"]].mean().reset_index()
    G = s.groupby(["dataset", "learner"]).arrival_gmean.mean().unstack("learner").reindex(rf.DATASETS)
    R0 = s[s.delta == 0].pivot(index="dataset", columns="learner", values="arrival_rec_min").reindex(rf.DATASETS)

    ax = prof.reindex(rf.DATASETS).copy()
    ax["learn_best"] = R0[rf.BARE].max(axis=1)
    ax["learn_median"] = R0[rf.BARE].median(axis=1)
    gains = pd.DataFrame({f"{rf.lab(o)} - {rf.lab(b)}": G[o] - G[b] for o, b in rf.PAIRS})
    ax["best_learner"] = G.idxmax(axis=1).map(rf.lab)
    ax["best_family"] = G.idxmax(axis=1).map(FAMILY)
    ax["best_G"] = G.max(axis=1)
    ax["best_bare"] = G[rf.BARE].idxmax(axis=1).map(rf.lab)
    ax["best_bare_G"] = G[rf.BARE].max(axis=1)
    ax["OOB_gain"] = G["OOB"] - G["OzaBag"]
    ax["best_synthesis_gain"] = pd.concat([G[o] - G[b] for o, b in rf.PAIRS if FAMILY[o].startswith("synth")], axis=1).max(axis=1)
    ax["best_minus_best_bare"] = ax.best_G - ax.best_bare_G
    out = ax.sort_values("drifts_per_1k", ascending=False)
    out.round(3).to_csv(rf.TAB / "real_framework_axes.csv")
    out.round(3).to_latex(rf.TAB / "real_framework_axes.tex", float_format="%.3f")
    print("=== axes and outcome per dataset (sorted by error-drift density) ===\n", out.round(3).to_string())

    # ---- Spearman: gain of each oversampler over its base vs each axis (12 datasets; |rho| > 0.58 ~ p < 0.05)
    rows = []
    for o, b in rf.PAIRS:
        g = (G[o] - G[b])
        axes = {"error drift /1k": ax.drifts_per_1k, "prior change /1k": ax.changes_per_1k, "minority %": ax.minority_pct,
                "learnability (best bare)": ax.learn_best, "learnability (own base)": R0[b]}
        for name, x in axes.items():
            ok = g.notna() & x.notna()
            r, p = spearmanr(x[ok], g[ok])
            rows.append((rf.lab(o), rf.lab(b), name, int(ok.sum()), r, p))
    sp = pd.DataFrame(rows, columns=["oversampler", "base", "axis", "n", "spearman", "p"])
    sp["p_holm"] = rf.holm(sp.p)
    wide = sp.pivot(index="oversampler", columns="axis", values="spearman").reindex([rf.lab(o) for o, _ in rf.PAIRS])
    sp.round(4).to_csv(rf.TAB / "real_framework_spearman.csv", index=False)
    wide.round(2).to_latex(rf.TAB / "real_framework_spearman.tex", float_format="%.2f")
    print("\n=== Spearman correlation: gain over own base vs axis (across datasets) ===\n", wide.round(2).to_string())
    print("\nraw p < 0.05:\n", sp[sp.p < 0.05].round(4).to_string(index=False))
    print("Holm-significant cells: %d of %d" % ((sp.p_holm < 0.05).sum(), len(sp)))

    # ---- V1 decision rule, tested: learnability binding -> OOB/UOB ; else high drift -> adaptive bare ; else NB
    med_d = ax.drifts_per_1k.median()
    print("\n=== V1 rule check for a range of learnability thresholds (high drift = above the median, %.2f per 1k) ===" % med_d)
    rule_rows = []
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
        pred = np.where(ax.learn_best < thr, "OOB / UOB", np.where(ax.drifts_per_1k > med_d, "bare, drift-adaptive", "NB"))
        hit = pred == ax.best_family.to_numpy()
        # regret: G-mean lost by following the rule (best learner of the predicted family vs overall best)
        fam_best = pd.DataFrame({f: G[[l for l in G.columns if FAMILY[l] == f]].max(axis=1) for f in set(FAMILY.values())})
        regret = ax.best_G.to_numpy() - np.array([fam_best.loc[dset, f] for dset, f in zip(ax.index, pred)])
        rule_rows.append((thr, int(hit.sum()), len(hit), float(np.nanmean(regret)), float(np.nanmax(regret)),
                          ", ".join(ax.index[~hit])))
    rule = pd.DataFrame(rule_rows, columns=["learnability_threshold", "datasets_matched", "n", "mean_regret_G", "max_regret_G", "mismatched"])
    rule.round(3).to_csv(rf.TAB / "real_framework_rule.csv", index=False)
    print(rule.round(3).to_string(index=False))
    fam_best = pd.DataFrame({f: G[[l for l in G.columns if FAMILY[l] == f]].max(axis=1) for f in sorted(set(FAMILY.values()))})
    always = (ax.best_G.to_numpy()[:, None] - fam_best.reindex(ax.index)).agg(["mean", "max"]).T
    print("\n--- regret of always choosing one family (G-mean below the per-dataset best) ---\n", always.round(3).to_string())
    one = (ax.best_G.to_numpy()[:, None] - G.reindex(ax.index)).agg(["mean", "max"]).T.sort_values("mean")
    one.index = [rf.lab(i) for i in one.index]
    print("\n--- regret of always choosing one learner (11 datasets for the heavy four) ---\n", one.round(3).to_string())
