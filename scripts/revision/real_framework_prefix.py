"""
real_framework_prefix.py -- independent learnability proxy for the framework (reviewer point R3).

The proxy is measured on a PREFIX of each stream (first 10% or 20% of the instances, by arrival order) and the
outcome on the REST, so predictor and outcome share no instances.
  learnability (prefix) = minority-class recall with no delay on the prefix
        own base      : the oversampler's own base learner            (option 1)
        NB            : naive Bayes, a learner outside most pairs     (option 2)
        best bare     : best of the six bare learners
  outcome               = gain in G-mean over the own base on the rest (mean over 4 delays and seeds)
        raw gain, and gain as a share of the available room (G_o - G_b) / (1 - G_b)   (option 3)

Decision rules, all applied with prefix information only and scored on the rest
(regret = G-mean of the best single learner on the rest minus G-mean of the chosen learner):
  always X        : one learner everywhere
  prefix-best     : the learner with the best G-mean on the prefix
  two-branch      : learnability < threshold -> OOB ; else the bare learner with the best prefix G-mean
  three-branch(V1): learnability < threshold -> best-on-prefix of OOB/UOB ; else drift density above the median ->
                    best-on-prefix drift-adaptive bare learner ; else NB
Thresholds are chosen (a) leave-one-dataset-out and (b) on the original six, tested on the added six.

Outputs: results/tables/revision/real_framework_prefix_{spearman,rules}.csv ; cache <root>/analysis/real_prefix_cells.parquet
Usage: python real_framework_prefix.py [--rebuild]
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_final as rf
import real_framework as fw

CACHE = rf.ROOT / "analysis" / "real_prefix_cells.parquet"
CUTS = (0.10, 0.20)
ORIG = ["Elec", "Insects", "PAKDD", "CreditCard", "KDDCup", "Covertype"]
ADDED = [d for d in rf.DATASETS if d not in ORIG]
CAND = rf.BARE + rf.VFC + rf.OTHER                      # learners a rule may choose from
ADAPT = ["ARF", "HAT", "KNN", "SWT", "OzaBag"]


def _g(tc, pc):
    p1, p0 = tc == 1, tc == 0
    r1 = (pc[p1] == 1).mean() if p1.any() else np.nan
    r0 = (pc[p0] == 0).mean() if p0.any() else np.nan
    return r1, r0


def _cell(path):
    m = rf.CFG.parse(os.path.basename(path))
    df = pd.read_parquet(path, columns=["t_arrival", "true_class", "pred_class"]).sort_values("t_arrival", kind="stable")
    tc, pc = df.true_class.to_numpy(), df.pred_class.to_numpy()
    n = len(tc); mino = int((tc == 1).mean() < 0.5)
    out = {"dataset": m["group"], "learner": m["learner"], "delta": m["sweep"], "seed": m["seed"]}
    for c in CUTS:
        k = int(n * c); tag = "%d" % round(c * 100)
        r = _g(tc[:k], pc[:k]); out["rec_pre" + tag] = r[1 - mino] if mino == 0 else r[0]
        out["g_pre" + tag] = float(np.sqrt(r[0] * r[1]))
        r = _g(tc[k:], pc[k:]); out["g_rest" + tag] = float(np.sqrt(r[0] * r[1]))
    return out


def build(rebuild=False):
    if CACHE.exists() and not rebuild:
        return pd.read_parquet(CACHE)
    files = sorted(rf._complete(rf.DELAY_DIRS, False).values())
    with ProcessPoolExecutor(max_workers=8) as ex:
        df = pd.DataFrame(list(ex.map(_cell, files, chunksize=32)))
    df.to_parquet(CACHE, index=False)
    return df


def sp(x, y):
    ok = x.notna() & y.notna()
    r, p = spearmanr(x[ok], y[ok])
    return int(ok.sum()), r, p


if __name__ == "__main__":
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    c = build("--rebuild" in sys.argv)
    c = c[c.learner.isin(CAND)]
    c = c[~((c.dataset == "AmazonEmployee") & c.learner.isin(fw.HEAVY))]
    prof = pd.read_csv(fw.PROFILE); prof["dataset"] = prof.dataset.replace(fw.NAME)
    drift = prof.set_index("dataset").drifts_per_1k.reindex(rf.DATASETS)

    sp_rows, rule_rows = [], []
    for cut in CUTS:
        tag = "%d" % round(cut * 100)
        s = c.groupby(["dataset", "learner", "delta"])[["rec_pre" + tag, "g_pre" + tag, "g_rest" + tag]].mean().reset_index()
        L = s[s.delta == 0].pivot(index="dataset", columns="learner", values="rec_pre" + tag).reindex(rf.DATASETS)   # learnability
        GP = s.groupby(["dataset", "learner"])["g_pre" + tag].mean().unstack("learner").reindex(rf.DATASETS)         # prefix G
        GR = s.groupby(["dataset", "learner"])["g_rest" + tag].mean().unstack("learner").reindex(rf.DATASETS)        # rest G
        learn_best = L[rf.BARE].max(axis=1)
        if cut == CUTS[0]:
            print("=== learnability measured on the prefix (minority recall, no delay) ===")
        print(("first %s%%: " % tag) + "  ".join("%s %.2f" % (d, v) for d, v in learn_best.items()))

        # ---------- options 1-3: Spearman, proxy on prefix vs gain on rest
        for o, b in rf.PAIRS:
            gain = GR[o] - GR[b]
            room = gain / (1 - GR[b])
            for pname, x in (("own base", L[b]), ("NB", L["NV"]), ("best bare", learn_best), ("error drift /1k", drift)):
                for oname, y in (("gain", gain), ("gain / room", room)):
                    n, r, p = sp(x, y)
                    sp_rows.append((tag, rf.lab(o), rf.lab(b), pname, oname, n, r, p))

        # ---------- decision rules (prefix information only), scored on the rest
        best_rest = GR[CAND].max(axis=1)
        pick_pref = lambda cols: GP[cols].idxmax(axis=1)               # best-on-prefix learner among cols
        val = lambda choice: pd.Series([GR.loc[d, l] for d, l in choice.items()], index=choice.index)
        med = drift.median()

        def two(thr, ds):
            ch = pd.Series(np.where(learn_best[ds] < thr, "OOB", pick_pref(rf.BARE)[ds]), index=ds)
            return ch
        def three(thr, ds):
            ch = pd.Series(np.where(learn_best[ds] < thr, pick_pref(["OOB", "UOB"])[ds],
                                    np.where(drift[ds] > med, pick_pref(ADAPT)[ds], "NV")), index=ds)
            return ch
        regret = lambda ch: (best_rest[ch.index] - val(ch))
        grid = sorted(set(np.round(learn_best.dropna().to_numpy(), 4)) | {0.0, 1.01})
        fit = lambda rule, ds: min(grid, key=lambda t: regret(rule(t + 1e-9, ds)).mean())

        for name, ch in ([("always " + rf.lab(l), pd.Series(l, index=rf.DATASETS)) for l in ("OOB", "UOB", "NV", "HAT", "ARF")]
                         + [("prefix-best (any learner)", pick_pref(CAND)), ("prefix-best bare learner", pick_pref(rf.BARE))]):
            rg = regret(ch)
            rule_rows.append((tag, name, "none", "all 12", int(rg.notna().sum()), rg.mean(), rg.max(), int((rg < 0.01).sum()), ""))
        for rname, rule in (("two-branch", two), ("three-branch (V1)", three)):
            # (a) leave one dataset out
            rg, picks = [], []
            for d in rf.DATASETS:
                t = fit(rule, [x for x in rf.DATASETS if x != d])
                ch = rule(t + 1e-9, [d]); rg.append(regret(ch).iloc[0]); picks.append("%s:%s" % (d, rf.lab(ch.iloc[0])))
            rg = pd.Series(rg)
            rule_rows.append((tag, rname, "leave-one-dataset-out", "all 12", 12, rg.mean(), rg.max(), int((rg < 0.01).sum()), "; ".join(picks)))
            # (b) fit on the original six, test on the added six
            t = fit(rule, ORIG); ch = rule(t + 1e-9, ADDED); rg = regret(ch)
            rule_rows.append((tag, rname, "fit on original six (thr %.2f)" % t, "added six", 6, rg.mean(), rg.max(), int((rg < 0.01).sum()),
                              "; ".join("%s:%s" % (d, rf.lab(l)) for d, l in ch.items())))
            # (c) in-sample best threshold, for reference
            t = fit(rule, rf.DATASETS); rg = regret(rule(t + 1e-9, rf.DATASETS))
            rule_rows.append((tag, rname, "in-sample (thr %.2f)" % t, "all 12", 12, rg.mean(), rg.max(), int((rg < 0.01).sum()), ""))
        for l in ("OOB",):
            rg = regret(pd.Series(l, index=ADDED))
            rule_rows.append((tag, "always " + l, "none", "added six", 6, rg.mean(), rg.max(), int((rg < 0.01).sum()), ""))

    spd = pd.DataFrame(sp_rows, columns=["prefix_pct", "oversampler", "base", "proxy", "outcome", "n", "spearman", "p"])
    spd["p_holm"] = np.nan
    for (t, pr, oc), idx in spd.groupby(["prefix_pct", "proxy", "outcome"]).groups.items():
        spd.loc[idx, "p_holm"] = rf.holm(spd.loc[idx, "p"])
    spd.round(4).to_csv(rf.TAB / "real_framework_prefix_spearman.csv", index=False)
    order = [rf.lab(o) for o, _ in rf.PAIRS]
    for tag in ("10", "20"):
        for oc in ("gain", "gain / room"):
            w = spd[(spd.prefix_pct == tag) & (spd.outcome == oc)].pivot(index="oversampler", columns="proxy", values="spearman").reindex(order)
            w = w[["own base", "NB", "best bare", "error drift /1k"]]
            print("\n=== Spearman: proxy on the first %s%% vs %s on the rest ===\n" % (tag, oc), w.round(2).to_string())
    sig = spd[spd.p_holm < 0.05]
    print("\nHolm-significant (per proxy x outcome x prefix family of 9 pairs):\n",
          sig[["prefix_pct", "oversampler", "proxy", "outcome", "n", "spearman", "p", "p_holm"]].round(4).to_string(index=False))

    rules = pd.DataFrame(rule_rows, columns=["prefix_pct", "rule", "threshold", "scored_on", "n", "mean_regret", "max_regret", "within_0.01_of_best", "choices"])
    rules.round(4).to_csv(rf.TAB / "real_framework_prefix_rules.csv", index=False)
    print("\n=== decision rules: prefix information only, scored on the rest of the stream ===")
    print(rules.drop(columns="choices").round(3).to_string(index=False))
    print("\nchoices of the fitted rules:")
    for _, r in rules[rules.choices != ""].iterrows():
        print("  [%s%% | %s | %s] %s" % (r.prefix_pct, r.rule, r.threshold, r.choices))
