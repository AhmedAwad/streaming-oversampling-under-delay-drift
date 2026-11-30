"""
real_pilot_length.py -- how long must the pilot be, and how long does its choice stay valid? (reviewer point R3)

Pilot = an initial segment of the stream on which all candidate learners are run. Its length is expressed in three units:
  share      : 1, 2, 5, 10, 20, 30, 50 % of the stream                (descriptive; stream length is unknown in practice)
  minority   : until N instances of EACH class were seen (N = 25 ... 5000; the minority class is the binding one,
               but two streams start with one class only)                       (usable in practice)
  instances  : the first 500 ... 50,000 instances                               (usable in practice)
  drift      : 0.5 ... 50 mean distances between detected error drifts          (link to the drift-density analysis;
               undefined on streams with no detected drift)
A pilot is used on a dataset only if it ends within the first half of the stream.

For every pilot, on the REST of the stream (G-mean = mean over 4 delays and seeds):
  regret_pick  : best learner on the rest minus the learner with the best pilot G-mean
  regret_oob   : best learner on the rest minus OOB (reference: no pilot needed)
  rank_agree   : Spearman between the learners' pilot G-mean and their rest G-mean (mean over datasets)
  learn_vs_gain: Spearman across datasets, OzaBag's minority recall on the pilot (no delay) vs OOB's gain on the rest

Validity of the choice (main pilot, fixed in advance: 100 minority instances):
  the rest is cut into four equal quarters (all datasets) and into bins of drift intervals (drifting datasets);
  in each part: G-mean of the pilot's choice minus G-mean of the best learner of that part, and minus OOB.
Confirmatory test (stated in advance): regret_pick at the main pilot vs error-drift density, Spearman over datasets.

Outputs: results/tables/revision/real_pilot_{lengths,validity,per_dataset}.csv; cache <root>/analysis/real_pilot_cum.pkl
Usage: python real_pilot_length.py [--rebuild]
"""
from __future__ import annotations

import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_final as rf
import real_framework as fw

CACHE = rf.ROOT / "analysis" / "real_pilot_cum.pkl"
SHARES = [1, 2, 5, 10, 20, 30, 50]
MINOS = [25, 50, 100, 200, 500, 1000, 2000, 5000]
INSTS = [500, 1000, 2000, 5000, 10000, 20000, 50000]
DRIFTS = [0.5, 1, 2, 5, 10, 20, 50]
MAIN = ("minority", 100)                 # fixed before looking at the results
VALID = [MAIN, ("share", 10)]            # pilots whose choice is followed over time (second one exploratory)
CAND = rf.BARE + rf.VFC + rf.OTHER
GRID = 200


def _profile():
    p = pd.read_csv(fw.PROFILE); p["dataset"] = p.dataset.replace(fw.NAME)
    return p.set_index("dataset").reindex(rf.DATASETS)


def _cell(args):
    path, interval = args
    m = rf.CFG.parse(os.path.basename(path))
    df = pd.read_parquet(path, columns=["t_arrival", "true_class", "pred_class"]).sort_values("t_arrival", kind="stable")
    tc, pc = df.true_class.to_numpy(), df.pred_class.to_numpy()
    n = len(tc); mino = int((tc == 1).mean() < 0.5)
    pos = {int(round(n * k / GRID)) for k in range(1, GRID + 1)} | {int(n * s / 100) for s in SHARES}
    mpos = np.flatnonzero(tc == mino) + 1                       # position right after the k-th minority instance
    jpos = np.flatnonzero(tc != mino) + 1
    special = {("share", s): int(n * s / 100) for s in SHARES}
    for k in MINOS:
        if len(mpos) >= k and len(jpos) >= k:
            special[("minority", k)] = int(max(mpos[k - 1], jpos[k - 1]))
    for k in INSTS:
        if k < n:
            special[("instances", k)] = k
    if interval and np.isfinite(interval):
        for k in DRIFTS:
            special[("drift", k)] = int(round(k * interval))
        for vp in VALID:                                        # bins of drift intervals after the followed pilots
            if vp in special:
                for k in (1, 2, 5, 10, 20):
                    pos.add(min(n, special[vp] + int(round(k * interval))))
    pos |= {v for v in special.values() if 0 < v <= n}
    for vp in VALID:                                            # quarters of the rest after the followed pilots
        if vp in special:
            h = special[vp]
            pos |= {h + int((n - h) * q / 4) for q in range(1, 5)}
    pos = np.array(sorted(p for p in pos if 0 < p <= n))
    c1 = (tc == mino); ok = (tc == pc)
    cum = np.vstack([np.cumsum(c1 & ok), np.cumsum(c1), np.cumsum(~c1 & ok), np.cumsum(~c1)])[:, pos - 1]
    return {"dataset": m["group"], "learner": m["learner"], "delta": m["sweep"], "seed": m["seed"], "n": n,
            "pos": pos, "cum": cum.astype(np.int64), "special": special, "interval": interval}


def build(rebuild=False):
    if CACHE.exists() and not rebuild:
        return pickle.load(open(CACHE, "rb"))
    prof = _profile()
    interval = {d: (1000.0 / v if v > 0 else np.nan) for d, v in prof.drifts_per_1k.items()}
    files = sorted(rf._complete(rf.DELAY_DIRS, False).values())
    args = [(f, interval[rf.CFG.parse(os.path.basename(f))["group"]]) for f in files]
    with ProcessPoolExecutor(max_workers=8) as ex:
        cells = list(ex.map(_cell, args, chunksize=32))
    pickle.dump(cells, open(CACHE, "wb"))
    return cells


class DS:
    """All runs of one dataset; G-mean / minority recall of any segment (a, b], averaged seeds -> delays."""
    def __init__(self, runs):
        self.n = runs[0]["n"]; self.pos = runs[0]["pos"]; self.special = runs[0]["special"]; self.interval = runs[0]["interval"]
        self.idx = {int(p): i for i, p in enumerate(self.pos)}
        self.meta = pd.DataFrame([(r["learner"], r["delta"]) for r in runs], columns=["learner", "delta"])
        self.cum = np.stack([r["cum"] for r in runs])            # runs x 4 x positions

    def _counts(self, a, b):
        hi = self.cum[:, :, self.idx[b]]
        return hi - (self.cum[:, :, self.idx[a]] if a > 0 else 0)

    def seg(self, a, b, delta0_only=False):
        c = self._counts(a, b).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            rmin = c[:, 0] / c[:, 1]; rmaj = c[:, 2] / c[:, 3]
        df = self.meta.assign(g=np.sqrt(rmin * rmaj), rmin=rmin)
        if delta0_only:
            df = df[df.delta == 0]
        s = df.groupby(["learner", "delta"])[["g", "rmin"]].mean().groupby("learner").mean()
        return s.reindex([l for l in CAND if l in s.index])


def spear(x, y):
    x, y = pd.Series(x), pd.Series(y); ok = x.notna() & y.notna()
    if ok.sum() < 4:
        return int(ok.sum()), np.nan, np.nan
    r, p = spearmanr(x[ok], y[ok]); return int(ok.sum()), r, p


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
    cells = build("--rebuild" in sys.argv)
    cells = [c for c in cells if c["learner"] in CAND and not (c["dataset"] == "AmazonEmployee" and c["learner"] in fw.HEAVY)]
    prof = _profile()
    D = {d: DS([c for c in cells if c["dataset"] == d]) for d in rf.DATASETS}

    print("=== where each pilot ends (share of the stream, %) ===")
    ends = pd.DataFrame({d: {"%s %g" % k: 100 * v / D[d].n for k, v in D[d].special.items()} for d in rf.DATASETS}).T
    ends = ends[[c for c in ["minority %g" % k for k in MINOS] + ["drift %g" % k for k in DRIFTS] if c in ends]].clip(upper=999)
    print(ends.round(1).to_string())

    # ------------------------------------------------------------------ A1: pilot length
    rows, per_ds = [], []
    for unit, values in (("share", SHARES), ("minority", MINOS), ("instances", INSTS), ("drift", DRIFTS)):
        for v in values:
            rp, ro, ra, lx, gy, used = [], [], [], {}, {}, []
            for d in rf.DATASETS:
                ds = D[d]; h = ds.special.get((unit, v))
                if not h or h > ds.n / 2 or h not in ds.idx:
                    continue
                pre = ds.seg(0, h); rest = ds.seg(h, ds.n); pre0 = ds.seg(0, h, delta0_only=True)
                if pre.g.notna().sum() < 3:
                    continue
                pick = pre.g.idxmax(); best = rest.g.max()
                rp.append(best - rest.g[pick]); ro.append(best - rest.g["OOB"])
                ra.append(spear(pre.g, rest.g)[1])
                lx[d] = pre0.rmin["OzaBag"]; gy[d] = rest.g["OOB"] - rest.g["OzaBag"]; used.append(d)
                per_ds.append((unit, v, d, 100 * h / ds.n, rf.lab(pick), rf.lab(rest.g.idxmax()), best - rest.g[pick], best - rest.g["OOB"]))
            n, r, p = spear(pd.Series(lx), pd.Series(gy))
            rows.append((unit, v, len(used), np.mean(rp) if rp else np.nan, np.max(rp) if rp else np.nan, np.mean(ro) if ro else np.nan,
                         int(np.sum(np.array(rp) < 0.01)), np.nanmean(ra) if ra else np.nan, r, p))
    t = pd.DataFrame(rows, columns=["unit", "length", "datasets", "regret_pick_mean", "regret_pick_max", "regret_oob_mean",
                                    "picks_within_0.01", "rank_agree", "learn_vs_gain_rho", "learn_vs_gain_p"])
    t.round(4).to_csv(rf.TAB / "real_pilot_lengths.csv", index=False)
    pdx = pd.DataFrame(per_ds, columns=["unit", "length", "dataset", "pilot_end_pct", "pilot_pick", "best_on_rest", "regret_pick", "regret_oob"])
    pdx.round(4).to_csv(rf.TAB / "real_pilot_per_dataset.csv", index=False)
    print("\n=== A1: pilot length vs quality of the choice (scored on the rest of the stream) ===\n", t.round(3).to_string(index=False))

    main = pdx[(pdx.unit == MAIN[0]) & (pdx.length == MAIN[1])].set_index("dataset").reindex(rf.DATASETS)
    print("\n=== main pilot (%s = %g): per dataset ===\n" % MAIN, main.drop(columns=["unit", "length"]).round(3).to_string())

    # ------------------------------------------------------------------ A3: confirmatory test
    print("\n=== confirmatory test: regret of the pilot's choice (main pilot) vs drift density ===")
    for name, x in (("error drift /1k", prof.drifts_per_1k), ("prior change /1k", prof.changes_per_1k)):
        n, r, p = spear(x, main.regret_pick); print("  vs %-17s rho = %+.2f  p = %.3f  (n = %d)" % (name, r, p, n))
    z = prof.drifts_per_1k == 0
    print("  mean regret: no detected drift %.3f (n=%d) ; drifting %.3f (n=%d)"
          % (main.regret_pick[z].mean(), main.regret_pick[z].notna().sum(), main.regret_pick[~z].mean(), main.regret_pick[~z].notna().sum()))

    # ------------------------------------------------------------------ A2: validity of the choice over time
    drifting = prof.index[prof.drifts_per_1k > 0]
    for VP in VALID:
        print("\n" + "#" * 25 + " validity over time of the choice of the pilot '%s = %g' " % VP + "#" * 25)
        vrows = []
        for d in rf.DATASETS:
            ds = D[d]; h = ds.special.get(VP)
            if not h or h > ds.n / 2:
                continue
            gp = ds.seg(0, h).g
            if gp.notna().sum() < 3:
                continue
            pick = gp.idxmax()
            edges = [h + int((ds.n - h) * q / 4) for q in range(5)]
            for q in range(4):
                s = ds.seg(edges[q], edges[q + 1]).g
                if s.notna().sum() < 3 or np.isnan(s[pick]):
                    continue
                vrows.append((d, "quarter", "Q%d" % (q + 1), rf.lab(pick), s[pick], s.max() - s[pick], s[pick] - s["OOB"], rf.lab(s.idxmax())))
            if ds.interval and np.isfinite(ds.interval):
                ks = [0, 1, 2, 5, 10, 20]
                cut = [min(ds.n, h + int(round(k * ds.interval))) for k in ks] + [ds.n]
                lab_ = ["0-1", "1-2", "2-5", "5-10", "10-20", ">20"]
                for i in range(len(lab_)):
                    a, b = cut[i], cut[i + 1]
                    if b - a < 200 or a not in ds.idx or b not in ds.idx:
                        continue
                    s = ds.seg(a, b).g
                    if s.notna().sum() < 3 or np.isnan(s[pick]):
                        continue
                    vrows.append((d, "drift intervals after pilot", lab_[i], rf.lab(pick), s[pick], s.max() - s[pick], s[pick] - s["OOB"], rf.lab(s.idxmax())))
        v = pd.DataFrame(vrows, columns=["dataset", "split", "part", "pilot_pick", "G_pick", "regret_vs_part_best", "pick_minus_OOB", "part_best"])
        v.round(4).to_csv(rf.TAB / ("real_pilot_validity_%s%g.csv" % VP), index=False)
        vq = v[v.split == "quarter"]
        q = vq.pivot(index="dataset", columns="part", values="regret_vs_part_best").reindex(rf.DATASETS)
        q.insert(0, "pick", vq.drop_duplicates("dataset").set_index("dataset").pilot_pick.reindex(rf.DATASETS))
        print("=== regret of the pilot's choice in each quarter of the rest (vs the best learner of that quarter) ===\n", q.round(3).to_string())
        qn = q.drop(columns="pick")
        summ = pd.DataFrame({"all": qn.mean(), "no detected drift": qn[~qn.index.isin(drifting)].mean(), "drifting": qn[qn.index.isin(drifting)].mean()}).T
        print("\nmean by group:\n", summ.round(3).to_string())
        growth = qn["Q4"] - qn["Q1"]
        n, r, p = spear(prof.drifts_per_1k, growth)
        print("change in regret from first to last quarter vs error-drift density: rho = %+.2f, p = %.3f (n = %d); mean change %+.3f, larger in %d of %d datasets"
              % (r, p, n, growth.mean(), (growth > 0).sum(), growth.notna().sum()))
        vo = vq.pivot(index="dataset", columns="part", values="pick_minus_OOB").reindex(rf.DATASETS)
        print("\n--- pilot's choice minus OOB, per quarter (mean: %s) ---\n" % vo.mean().round(3).to_dict(), vo.round(3).to_string())
        vd = v[v.split != "quarter"]
        if not vd.empty:
            order = ["0-1", "1-2", "2-5", "5-10", "10-20", ">20"]
            dq = vd.pivot(index="dataset", columns="part", values="regret_vs_part_best").reindex(columns=order)
            print("\n=== regret of the pilot's choice by number of drift intervals elapsed since the pilot (drifting datasets) ===\n", dq.round(3).to_string())
            print("mean:", dq.mean().round(3).to_dict(), "| datasets:", dq.notna().sum().to_dict())
