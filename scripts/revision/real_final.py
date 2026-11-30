"""
real_final.py -- real-track tables for the revision (12 datasets), the counterpart of synthetic_final.py.

Protocol (same as the synthetic track):
  metric  : whole-stream G-mean = sqrt(R0 * R1), no window
  datasets: 12 (original six + GMSC, AmazonEmployee, Census, Poker, Spam, Twitter)
  delays  : delta in {0, 0.1, 0.5, 1.0} % of the stream length; re-evaluation at 0.1, 0.5, 1.0 %
  seeds   : 10 per stochastic learner (1 for deterministic ones), averaged per dataset
  tests   : (a) across datasets: two-sided Wilcoxon signed-rank on dataset means, Holm-corrected per family,
                matched-pairs rank-biserial correlation as effect size;
            (b) within dataset: per (dataset, delta) cell, oversampler seeds vs base seeds
                (Mann-Whitney U; one-sample t-test when one side is deterministic; exact sign when both are),
                Holm-corrected per pair -> win / tie / loss counts.
  RQ1 arrival G vs delta | RQ2 dG = refined - arrival | RQ3 DiD = dG_over - dG_base | RQ4 cost relative to base

A run counts only if its result file AND its costStats file exist (failed runs leave a partial result file
but no costStats). Later folders override earlier ones (redo folders replace the first attempt).
The four heavy learners on AmazonEmployee (ARF, SWT and their VFC-SMOTE versions) have no complete runs.

Outputs: results/tables/revision/real_*.{csv,tex}; cache <root>/analysis/real_final_cells.parquet
Usage:   python real_final.py [--rebuild]
"""
from __future__ import annotations

import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, ttest_1samp, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import io_revision as io

ROOT = io.DEFAULT_ROOT
REPO = Path(__file__).resolve().parents[2]
TAB = REPO / "results" / "tables" / "revision"
CACHE = ROOT / "analysis" / "real_final_cells.parquet"
CFG = io.real_config(ROOT)

# order matters: later folders override earlier ones
DELAY_DIRS = (["real_delay", "real2_delay_det", "real2_delay_sto", "real2_delay_sto_redo_amazon",
               "real2_delay_sto_redo_census", "amzcs_delay_d0.005", "amzcs_delay_d0.01"]
              + sorted(os.path.basename(p) for p in glob.glob(str(ROOT / "mb_delay_*"))))
REEVAL_DIRS = (["real_reeval", "real2_reeval_det", "real2_reeval_det_amazon", "real2_reeval_sto",
                "real2_reeval_sto_amazon", "amzcs_reeval_d0.001", "amzcs_reeval_d0.005", "amzcs_reeval_d0.01"]
               + sorted(os.path.basename(p) for p in glob.glob(str(ROOT / "mb_reeval_*"))))

DATASETS = ["Elec", "Insects", "PAKDD", "CreditCard", "KDDCup", "Covertype",
            "GMSC", "AmazonEmployee", "Census", "Poker", "Spam", "Twitter"]
BARE = ["ARF", "HAT", "KNN", "NV", "SWT", "OzaBag"]
VFC = ["VFCSMOTE_ARF", "VFCSMOTE_HAT", "VFCSMOTE_KNN", "VFCSMOTE_NV", "VFCSMOTE_SWT"]
OTHER = ["CSMOTE", "CSMOTE_HAT", "OOB", "UOB"]
INACTIVE = ["RB", "RB_HAT"]
ORDER = BARE + VFC + OTHER + INACTIVE
PAIRS = [("VFCSMOTE_ARF", "ARF"), ("VFCSMOTE_HAT", "HAT"), ("VFCSMOTE_KNN", "KNN"),
         ("VFCSMOTE_NV", "NV"), ("VFCSMOTE_SWT", "SWT"), ("CSMOTE", "ARF"),
         ("CSMOTE_HAT", "HAT"), ("OOB", "OzaBag"), ("UOB", "OzaBag")]
LABEL = {"VFCSMOTE_ARF": "VFC-SMOTE (ARF)", "VFCSMOTE_HAT": "VFC-SMOTE (HAT)",
         "VFCSMOTE_KNN": "VFC-SMOTE (KNN)", "VFCSMOTE_NV": "VFC-SMOTE (NB)",
         "VFCSMOTE_SWT": "VFC-SMOTE (SWT)", "CSMOTE": "C-SMOTE (ARF)", "CSMOTE_HAT": "C-SMOTE (HAT)",
         "RB": "RB (inactive)", "RB_HAT": "RB (HAT, inactive)", "NV": "NB"}
lab = lambda l: LABEL.get(l, l)
KEY = ["dataset", "learner", "delta", "seed"]


# ---------------------------------------------------------------- cell metrics
def _gm(tc, pc):
    r0 = (pc[tc == 0] == 0).mean(); r1 = (pc[tc == 1] == 1).mean()
    return float(np.sqrt(r0 * r1)), float(r1), float(r0)


def _delay_cell(path):
    m = CFG.parse(os.path.basename(path))
    df = pd.read_parquet(path, columns=["true_class", "pred_class"])
    tc = df.true_class.to_numpy()
    g, r1, r0 = _gm(tc, df.pred_class.to_numpy())
    mino = int((tc == 1).mean() < 0.5)
    c = pd.read_csv(path[:-len(".parquet")] + "__costStats.csv").iloc[0]
    return {"dataset": m["group"], "learner": m["learner"], "delta": m["sweep"], "seed": m["seed"],
            "n_rows": len(df), "arrival_gmean": g, "arrival_rec_min": (r1, r0)[1 - mino],
            "minority_share": float((tc == mino).mean()),
            "n_instances": int(c.n_instances), "cpu_ms": float(c.cpu_ms), "wall_ms": float(c.wall_ms),
            "n_replayed": float(c.get("n_replayed", np.nan))}


def _gt(path):
    df = pd.read_parquet(path, columns=["t_arrival", "true_class"])
    return df.drop_duplicates("t_arrival").set_index("t_arrival")["true_class"].astype("int64")


def _reeval_group(args):
    gt_path, paths = args
    gt = _gt(gt_path)
    out = []
    for path in paths:
        m = CFG.parse(os.path.basename(path))
        df = pd.read_parquet(path, columns=["t_arrival", "arrival_pred", "refined_pred"])
        tc = df.t_arrival.map(gt)
        miss = int(tc.isna().sum())
        if miss:
            df = df[tc.notna().to_numpy()]; tc = tc.dropna()
        tc = tc.to_numpy().astype("int64")
        ga, _, _ = _gm(tc, df.arrival_pred.to_numpy()); gr, _, _ = _gm(tc, df.refined_pred.to_numpy())
        c = pd.read_csv(path[:-len("__refined.parquet")] + "__costStats.csv").iloc[0]
        out.append({"dataset": m["group"], "learner": m["learner"], "delta": m["sweep"], "seed": m["seed"],
                    "n_refined": len(df), "n_missing_gt": miss, "arrival_gmean_reeval": ga, "refined_gmean": gr,
                    "reeval_cpu_ms": float(c.cpu_ms)})
    return out


def _complete(dirs, refined):
    """filename -> path of complete runs; later folders override earlier ones."""
    sel = {}
    for d in dirs:
        for p in glob.glob(str(ROOT / d / "*.parquet")):
            b = os.path.basename(p)
            m = CFG.parse(b)
            if m is None or m["refined"] != refined:
                continue
            stem = p[:-len("__refined.parquet")] if refined else p[:-len(".parquet")]
            if os.path.exists(stem + "__costStats.csv"):
                sel[b] = p
    return sel


def build_cells(rebuild=False):
    if CACHE.exists() and not rebuild:
        return pd.read_parquet(CACHE)
    dfiles = _complete(DELAY_DIRS, False); rfiles = _complete(REEVAL_DIRS, True)
    if not dfiles:
        raise SystemExit("No complete delay runs found under %s. Set REVISION_ROOT to the folder that holds the runner "
                         "outputs (see scripts/README.md)." % ROOT)
    print("complete runs: delay %d, re-evaluation %d" % (len(dfiles), len(rfiles)))
    with ProcessPoolExecutor(max_workers=8) as ex:
        delay = pd.DataFrame(list(ex.map(_delay_cell, sorted(dfiles.values()), chunksize=32)))
    gt_path = {g: sub.sort_values("n_rows").iloc[-1] for g, sub in delay.groupby("dataset")}
    by_ds = {}
    for b, p in rfiles.items():
        by_ds.setdefault(CFG.parse(b)["group"], []).append(p)
    tasks = []
    for g, ps in by_ds.items():                       # ground truth from a full-length delay file of the dataset
        r = gt_path[g]
        tok = [b for b in dfiles if CFG.parse(b)["group"] == g and CFG.parse(b)["learner"] == r.learner
               and CFG.parse(b)["sweep"] == r.delta and CFG.parse(b)["seed"] == r.seed][0]
        ps = sorted(ps)
        for k in range(0, len(ps), 60):
            tasks.append((dfiles[tok], ps[k:k + 60]))
    with ProcessPoolExecutor(max_workers=8) as ex:
        reev = pd.DataFrame([r for chunk in ex.map(_reeval_group, tasks) for r in chunk])
    cells = delay.merge(reev, on=KEY, how="outer")
    cells["ms_per_inst"] = cells.cpu_ms / cells.n_instances
    cells["syn_per_inst"] = cells.n_replayed / cells.n_instances
    cells.to_parquet(CACHE, index=False)
    return cells


# ---------------------------------------------------------------- statistics
def holm(p):
    p = np.asarray(p, float); ok = ~np.isnan(p); adj = np.full(len(p), np.nan)
    idx = np.where(ok)[0]; order = idx[np.argsort(p[idx])]; m = len(order); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def wil(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]
    return wilcoxon(d).pvalue if len(d) > 0 and np.any(d != 0) else 1.0


def rank_biserial(d):
    """Matched-pairs rank-biserial correlation: (sum of positive ranks - sum of negative ranks) / total."""
    d = np.asarray(d, float); d = d[~np.isnan(d) & (d != 0)]
    if len(d) == 0:
        return 0.0
    r = pd.Series(np.abs(d)).rank().to_numpy()
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def seed_test(a, b):
    """Two-sided p for 'oversampler seeds a' vs 'base seeds b' in one (dataset, delta) cell.
    Both sides constant (deterministic) -> NaN, the difference is exact. One side constant -> one-sample t-test
    of the other side against that constant. Otherwise Mann-Whitney U."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    va, vb = np.ptp(a) > 0, np.ptp(b) > 0
    if not va and not vb:
        return np.nan
    if va and vb:
        return mannwhitneyu(a, b, alternative="two-sided").pvalue
    return ttest_1samp(a, b.mean()).pvalue if va else ttest_1samp(b, a.mean()).pvalue


def save(df, name, **kw):
    df.to_csv(TAB / f"real_{name}.csv", **kw)
    try:
        df.to_latex(TAB / f"real_{name}.tex", float_format="%.3f", escape=True, **kw)
    except Exception as e:
        print("  (no .tex for %s: %s)" % (name, e))


def wtl(cells, col, o, b):
    """win/tie/loss of o against b over (dataset, delta) cells from the seed-level values of `col`."""
    rows = []
    for (ds, de), sub in cells[cells.learner.isin([o, b])].dropna(subset=[col]).groupby(["dataset", "delta"]):
        a = sub[sub.learner == o][col].to_numpy(); c = sub[sub.learner == b][col].to_numpy()
        if len(a) == 0 or len(c) == 0:
            continue
        rows.append((ds, de, a.mean() - c.mean(), seed_test(a, c)))
    r = pd.DataFrame(rows, columns=["dataset", "delta", "diff", "p"])
    if r.empty:
        return 0, 0, 0, 0
    r["p_holm"] = holm(r.p)
    sig = np.where(r.p.isna(), r["diff"] != 0, r.p_holm < 0.05)
    return int((sig & (r["diff"] > 0)).sum()), int((~sig).sum()), int((sig & (r["diff"] < 0)).sum()), len(r)


# ---------------------------------------------------------------------- main
if __name__ == "__main__":
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
    TAB.mkdir(parents=True, exist_ok=True)
    cells = build_cells("--rebuild" in sys.argv)
    cells = cells[cells.learner.isin(ORDER)]
    # the four heavy learners on AmazonEmployee: 2 stray runs survived out of 160 -> treated as not completed
    cells = cells[~((cells.dataset == "AmazonEmployee") & cells.learner.isin(["ARF", "SWT", "VFCSMOTE_ARF", "VFCSMOTE_SWT"]))]
    ORDER = [l for l in ORDER if l in set(cells.learner)]
    DELTAS = sorted(cells.delta.dropna().unique()); DD = [d for d in DELTAS if d > 0]

    # ---- integrity
    d_ok = cells.dropna(subset=["arrival_gmean"])
    print("delay runs: %d | re-evaluation runs: %d" % (len(d_ok), cells.refined_gmean.notna().sum()))
    print("seeds per (dataset, learner, delta) on the delay track:", sorted(d_ok.groupby(KEY[:3]).size().unique()))
    bad = d_ok[d_ok.n_rows != d_ok.n_instances]
    print("delay runs whose row count differs from n_instances: %d" % len(bad))
    cov = d_ok.groupby(["dataset", "learner"]).size().unstack("learner").reindex(index=DATASETS, columns=ORDER)
    print("\n=== coverage: complete delay runs per dataset x learner ===\n", cov.fillna(0).astype(int).to_string())
    covr = cells.dropna(subset=["refined_gmean"]).groupby(["dataset", "learner"]).size().unstack("learner").reindex(index=DATASETS, columns=ORDER)
    print("\n=== coverage: complete re-evaluation runs per dataset x learner ===\n", covr.fillna(0).astype(int).to_string())
    chk = cells.dropna(subset=["arrival_gmean", "arrival_gmean_reeval"])
    dif = (chk.arrival_gmean - chk.arrival_gmean_reeval).abs()
    print("\narrival G-mean, delay track vs re-evaluation track: max |diff| = %.4f, runs with |diff| > 0.001: %d of %d"
          % (dif.max(), (dif > 1e-3).sum(), len(chk)))
    print("mean synthetic instances per stream instance (delay track):")
    print(d_ok.groupby("learner").syn_per_inst.mean().reindex(ORDER).round(3).to_string())
    cov.to_csv(TAB / "real_coverage_delay.csv"); covr.to_csv(TAB / "real_coverage_reeval.csv")

    # seed -> dataset level
    s = cells.groupby(["dataset", "learner", "delta"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    s["dG"] = s.refined_gmean - s.arrival_gmean_reeval
    FULL = [d for d in DATASETS if cov.loc[d].notna().all()]       # datasets every learner completed
    print("\ndatasets completed by every learner (%d): %s" % (len(FULL), ", ".join(FULL)))
    sf = s[s.dataset.isin(FULL)]

    # ---- Table 1: levels (datasets completed by every learner)
    arr = sf.pivot_table(index="learner", columns="delta", values="arrival_gmean").reindex(ORDER)
    ref = sf[sf.delta > 0].pivot_table(index="learner", columns="delta", values="refined_gmean").reindex(ORDER)
    dG = sf[sf.delta > 0].pivot_table(index="learner", columns="delta", values="dG").reindex(ORDER)
    t1 = pd.concat({"arrival G": arr, "refined G": ref, "dG": dG}, axis=1); t1.index = [lab(i) for i in t1.index]
    save(t1.round(3), "levels")
    print("\n=== Table 1: arrival / refined G-mean and dG by delta (mean over the %d common datasets) ===\n" % len(FULL),
          t1.round(3).to_string())
    per_ds = s.groupby(["dataset", "learner"]).arrival_gmean.mean().unstack("learner").reindex(index=DATASETS, columns=ORDER)
    per_ds.columns = [lab(c) for c in per_ds.columns]
    save(per_ds.round(3), "levels_by_dataset")
    print("\n=== arrival G-mean per dataset (mean over delta and seeds) ===\n", per_ds.round(3).to_string())

    # ---- RQ1: arrival G at the largest delay vs no delay
    w = s.pivot_table(index=["learner", "dataset"], columns="delta", values="arrival_gmean")
    rows = []
    for l in ORDER:
        d = (w.loc[l][DELTAS[-1]] - w.loc[l][DELTAS[0]]).dropna()
        rows.append((l, len(d), d.mean(), d.median(), int((d < 0).sum()), wil(d), rank_biserial(d)))
    rq1 = pd.DataFrame(rows, columns=["learner", "n_datasets", "mean_change", "median_change", "datasets_lower", "p", "rank_biserial"])
    rq1["p_holm"] = holm(rq1.p)
    act = ~rq1.learner.isin(INACTIVE)                       # family used in the paper: the 15 active learners
    rq1["p_holm_active"] = np.nan
    rq1.loc[act, "p_holm_active"] = holm(rq1.p[act])
    save(rq1.round(4), "rq1_tests", index=False)
    print("\n=== RQ1: change in arrival G-mean from delta=%g%% to delta=%g%% ===\n" % (DELTAS[0], DELTAS[-1]), rq1.round(4).to_string(index=False))

    # ---- RQ2: dG > 0 ?
    rows = []
    for (l, de), sub in s[s.delta > 0].dropna(subset=["dG"]).groupby(["learner", "delta"]):
        rows.append((l, de, len(sub), sub.dG.mean(), sub.dG.median(), int((sub.dG > 0).sum()), int((sub.dG < 0).sum()),
                     wil(sub.dG), rank_biserial(sub.dG)))
    rq2 = pd.DataFrame(rows, columns=["learner", "delta", "n_datasets", "mean_dG", "median_dG", "pos", "neg", "p", "rank_biserial"])
    rq2["p_holm"] = holm(rq2.p)
    rq2["learner"] = pd.Categorical(rq2.learner, ORDER); rq2 = rq2.sort_values(["learner", "delta"])
    save(rq2.round(4), "rq2_tests", index=False)
    print("\n=== RQ2: dG = refined - arrival, per learner and delta (Holm over %d cells) ===\n" % len(rq2), rq2.round(4).to_string(index=False))
    r2 = s[s.delta > 0].groupby(["dataset", "learner"]).dG.mean().unstack("learner").reindex(index=DATASETS, columns=ORDER)
    save(r2.round(4), "dG_by_dataset")
    print("\n=== dG per dataset (mean over delta > 0) ===\n", r2.round(3).to_string())

    # ---- gain over own base: at arrival (delay track, all 4 delays) and after re-evaluation
    def gain(col, sub_s, sub_cells, name):
        wide = sub_s.groupby(["dataset", "learner"])[col].mean().unstack("learner")
        rows = []
        for o, b in PAIRS:
            if o not in wide or b not in wide:
                continue
            d = (wide[o] - wide[b]).dropna()
            W, T, L, n = wtl(sub_cells, col, o, b)
            rows.append((lab(o), lab(b), len(d), d.mean(), d.median(), int((d > 0).sum()), int((d < 0).sum()),
                         wil(d), rank_biserial(d), W, T, L, n))
        g = pd.DataFrame(rows, columns=["oversampler", "base", "n_datasets", "mean_gain", "median_gain", "datasets_won",
                                        "datasets_lost", "p", "rank_biserial", "cells_win", "cells_tie", "cells_loss", "cells"])
        g.insert(8, "p_holm", holm(g.p))
        save(g.round(4), name, index=False)
        byds = pd.DataFrame({f"{lab(o)} - {lab(b)}": wide[o] - wide[b] for o, b in PAIRS if o in wide and b in wide}).reindex(DATASETS)
        save(byds.round(4), name + "_by_dataset")
        return g, byds
    g1, b1 = gain("arrival_gmean", s, cells, "gain_arrival")
    print("\n=== gain in arrival G-mean over own base (mean over 4 delays); cells = dataset x delta seed tests, Holm per pair ===\n",
          g1.round(4).to_string(index=False))
    print("\n--- per dataset ---\n", b1.round(3).to_string())
    g2, b2 = gain("refined_gmean", s[s.delta > 0], cells[cells.delta > 0], "gain_refined")
    print("\n=== gain in refined G-mean over own base (mean over delta > 0) ===\n", g2.round(4).to_string(index=False))
    print("\n--- per dataset ---\n", b2.round(3).to_string())
    # is re-evaluating the BASE as good as oversampling without re-evaluation?  refined G(base) - arrival G(oversampler)
    sp = s[s.delta > 0]
    wa = sp.groupby(["dataset", "learner"]).arrival_gmean.mean().unstack("learner")
    wr = sp.groupby(["dataset", "learner"]).refined_gmean.mean().unstack("learner")
    rows = []
    for o, b in PAIRS:
        if o in wa and b in wr:
            d = (wr[b] - wa[o]).dropna()
            rows.append((lab(o), lab(b), len(d), d.mean(), d.median(), int((d > 0).sum()), int((d < 0).sum()), wil(d), rank_biserial(d)))
    sub_ = pd.DataFrame(rows, columns=["oversampler", "base", "n_datasets", "mean_diff", "median_diff", "base_reeval_better",
                                       "oversampler_better", "p", "rank_biserial"])
    sub_["p_holm"] = holm(sub_.p)
    save(sub_.round(4), "reeval_base_vs_oversampler", index=False)
    print("\n=== refined G(base) - arrival G(oversampler), delta > 0: does re-evaluating the base replace oversampling? ===\n",
          sub_.round(4).to_string(index=False))

    # ---- DiD (RQ3)
    wd = s[s.delta > 0].pivot_table(index=["dataset", "delta"], columns="learner", values="dG")
    rows = []
    for o, b in PAIRS:
        if o not in wd or b not in wd:
            continue
        for de, sub in (wd[o] - wd[b]).dropna().groupby("delta"):
            d = sub.values
            rows.append((lab(o), lab(b), de, len(d), d.mean(), np.median(d), int((d > 0).sum()), int((d < 0).sum()), wil(d), rank_biserial(d)))
    did = pd.DataFrame(rows, columns=["oversampler", "base", "delta", "n_datasets", "mean_DiD", "median_DiD", "pos", "neg", "p", "rank_biserial"])
    did["p_holm"] = holm(did.p)
    save(did.round(4), "did", index=False)
    print("\n=== RQ3: DiD = dG(oversampler) - dG(base) (Holm over %d cells) ===\n" % len(did), did.round(4).to_string(index=False))

    # ---- RQ4: mean CPU cost per instance relative to own base (delay track)
    c = s.groupby(["dataset", "learner"]).ms_per_inst.mean().unstack("learner").reindex(DATASETS)
    rows = []
    for o, b in PAIRS:
        if o in c and b in c:
            r = (c[o] / c[b]).dropna()
            rows.append((lab(o), lab(b), len(r), float(np.exp(np.log(r).mean())), r.median(), r.min(), r.idxmin(), r.max(), r.idxmax()))
    cost = pd.DataFrame(rows, columns=["oversampler", "base", "n_datasets", "geo_mean_ratio", "median_ratio", "min_ratio", "min_dataset",
                                       "max_ratio", "max_dataset"])
    save(cost.round(2), "cost_ratio", index=False)
    cr = pd.DataFrame({f"{lab(o)} / {lab(b)}": c[o] / c[b] for o, b in PAIRS if o in c and b in c})
    save(cr.round(2), "cost_ratio_by_dataset")
    print("\n=== RQ4: mean CPU time per instance, oversampler / own base ===\n", cost.round(2).to_string(index=False))
    print("\n--- per dataset ---\n", cr.round(1).to_string())
    cc = c.copy(); cc.columns = [lab(x) for x in cc.columns]
    save(cc[[lab(l) for l in ORDER if l in c]].round(4), "cost_ms_per_instance")

    # ---- Pareto per dataset: (mean CPU ms per instance, refined G), mean over delta > 0, inactive learners excluded
    p = (s[(s.delta > 0) & ~s.learner.isin(INACTIVE)].groupby(["dataset", "learner"])[["ms_per_inst", "refined_gmean", "arrival_gmean"]]
         .mean().dropna(subset=["ms_per_inst"]).reset_index())
    def front(sub, gcol):
        sub = sub.dropna(subset=[gcol])
        return [l for _, (l, x, y) in sub[["learner", "ms_per_inst", gcol]].iterrows()
                if not ((sub.ms_per_inst <= x) & (sub[gcol] >= y) & ((sub.ms_per_inst < x) | (sub[gcol] > y))).any()]
    rows = {l: [0, 0, 0] for l in ORDER if l not in INACTIVE}
    for ds, sub in p.groupby("dataset"):
        fa = front(sub, "arrival_gmean"); fr = front(sub, "refined_gmean")
        for l in sub.learner:
            rows[l][0] += 1; rows[l][1] += l in fa; rows[l][2] += l in fr
    par = pd.DataFrame(rows, index=["datasets", "pareto_arrival", "pareto_refined"]).T
    par.index = [lab(i) for i in par.index]
    save(par, "pareto_counts")
    print("\n=== Pareto-optimal on (mean CPU ms per instance, G-mean): number of datasets ===\n", par.to_string())
    print("\ntables ->", TAB)
