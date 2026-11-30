"""
real_delay_vs_drift.py -- formal test of "drift matters for how much the delay hurts and for the choice of base
learner, not for whether to oversample" (12 real datasets; existing results only).

  A. delay loss  = arrival G-mean at no delay minus at the largest delay (1%), per learner and dataset
     vs drift density (error drifts / prior changes per 1,000 instances) and vs learnability (prefix, 10%)
  B. base choice = G-mean of the best drift-adaptive bare learner (ARF, SWT, HAT, KNN, OzaBag) minus naive Bayes,
     no delay, vs drift density
  C. oversampling gain over own base vs drift density (repeated from real_framework.py for completeness)
Spearman across datasets; Holm within each family. Output: results/tables/revision/real_delay_vs_drift.csv
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_final as rf, real_framework as fw

if __name__ == "__main__":
    pd.set_option("display.width", 220)
    prof = pd.read_csv(fw.PROFILE); prof["dataset"] = prof.dataset.replace(fw.NAME); prof = prof.set_index("dataset").reindex(rf.DATASETS)
    c = pd.read_parquet(rf.CACHE)
    L = rf.BARE + rf.VFC + rf.OTHER
    c = c[c.learner.isin(L)]
    c = c[~((c.dataset == "AmazonEmployee") & c.learner.isin(fw.HEAVY))].dropna(subset=["arrival_gmean"])
    s = c.groupby(["dataset", "learner", "delta"]).arrival_gmean.mean().unstack("delta")
    loss = (s[0.0] - s[1.0]).unstack("learner").reindex(rf.DATASETS)[L]
    G0 = s[0.0].unstack("learner").reindex(rf.DATASETS); Gm = s.mean(axis=1).unstack("learner").reindex(rf.DATASETS)
    pre = pd.read_parquet(rf.ROOT / "analysis" / "real_prefix_cells.parquet")
    pre = pre[(pre.delta == 0) & pre.learner.isin(rf.BARE) & ~((pre.dataset == "AmazonEmployee") & pre.learner.isin(fw.HEAVY))]
    learn = pre.groupby(["dataset", "learner"]).rec_pre10.mean().unstack("learner").max(axis=1).reindex(rf.DATASETS)
    axes = {"error drift /1k": prof.drifts_per_1k, "prior change /1k": prof.changes_per_1k, "learnability (prefix 10%)": learn}

    def sp(x, y):
        ok = x.notna() & y.notna(); r, p = spearmanr(x[ok], y[ok]); return int(ok.sum()), r, p
    rows = []
    tab = pd.DataFrame({"error drift /1k": prof.drifts_per_1k, "prior change /1k": prof.changes_per_1k, "learnability": learn,
                        "mean delay loss": loss.mean(axis=1), "median delay loss": loss.median(axis=1),
                        "best adaptive - NB": G0[fw_ad].max(axis=1) - G0["NV"] if (fw_ad := ["ARF", "SWT", "HAT", "KNN", "OzaBag"]) else None})
    print("=== per dataset ===\n", tab.sort_values("error drift /1k", ascending=False).round(3).to_string())
    for an, x in axes.items():
        rows.append(("A delay loss", "mean over 15 learners", an, *sp(x, loss.mean(axis=1))))
        rows.append(("A delay loss", "median over 15 learners", an, *sp(x, loss.median(axis=1))))
        for l in L:
            rows.append(("A delay loss (per learner)", rf.lab(l), an, *sp(x, loss[l])))
        rows.append(("B base choice", "best adaptive bare - NB (no delay)", an, *sp(x, tab["best adaptive - NB"])))
        for o, b in rf.PAIRS:
            rows.append(("C oversampling gain", "%s - %s" % (rf.lab(o), rf.lab(b)), an, *sp(x, Gm[o] - Gm[b])))
    r = pd.DataFrame(rows, columns=["family", "quantity", "axis", "n", "spearman", "p"])
    r["p_holm"] = np.nan
    for _, idx in r.groupby(["family", "axis"]).groups.items():
        r.loc[idx, "p_holm"] = rf.holm(r.loc[idx, "p"])
    r.round(4).to_csv(rf.TAB / "real_delay_vs_drift.csv", index=False)
    print("\n=== A/B summary rows ===\n", r[r.family.isin(["A delay loss", "B base choice"])].round(4).to_string(index=False))
    pl = r[r.family == "A delay loss (per learner)"]
    w = pl.pivot(index="quantity", columns="axis", values="spearman").reindex([rf.lab(l) for l in L])
    print("\n=== A per learner: Spearman(delay loss, axis) ===\n", w.round(2).to_string())
    for an in axes:
        q = pl[pl.axis == an]
        print("%-26s positive in %d of %d learners; raw p<0.05 in %d; Holm-significant in %d; median rho %.2f"
              % (an, (q.spearman > 0).sum(), len(q), (q.p < 0.05).sum(), (q.p_holm < 0.05).sum(), q.spearman.median()))
    print("\n=== C oversampling gain vs axis ===\n", r[r.family == "C oversampling gain"].pivot(index="quantity", columns="axis", values="spearman").round(2).to_string())
    # robustness: without Covertype (class-ordered, bursty stream: large delay loss at low detected drift)
    keep = [d for d in rf.DATASETS if d != "Covertype"]
    for an, x in axes.items():
        n, rr, p = sp(x[keep], loss.mean(axis=1)[keep]); print("without Covertype: mean delay loss vs %-26s rho %.2f  p %.4f (n=%d)" % (an, rr, p, n))
    # zero-drift vs drifting datasets
    z = prof.drifts_per_1k == 0
    print("\nmean delay loss: zero detected drift (%s) = %.3f ; others = %.3f" % (", ".join(prof.index[z]), loss.mean(axis=1)[z].mean(), loss.mean(axis=1)[~z].mean()))
