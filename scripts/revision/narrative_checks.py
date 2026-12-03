"""
narrative_checks.py -- the tests behind specific statements of the paper that are not covered by the main tables.

Reads the cell caches written by real_final.py and synthetic_final.py. Writes to results/tables/revision/:

  rq2_per_learner.csv                    gain from re-evaluation tested ONCE per learner (mean gain over the delays), both tracks
  synthetic_loss_by_drift_profile.csv    loss under delay on abrupt against gradual streams at the same absolute delay
  gain_at_arrival_by_delay.csv           gain of each oversampler over its base on arrival predictions, per delay, both tracks
  real_pilot_recall_vs_gain.csv          minority recall of OzaBag on a short pilot and the gain of OOB on the rest of the stream
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("REVISION_ROOT") or REPO / "revision_results")
TAB = REPO / "results" / "tables" / "revision"
INACTIVE = ["RB", "RB_HAT"]
PAIRS = [("VFCSMOTE_ARF", "ARF"), ("VFCSMOTE_HAT", "HAT"), ("VFCSMOTE_KNN", "KNN"), ("VFCSMOTE_NV", "NV"),
         ("VFCSMOTE_SWT", "SWT"), ("CSMOTE", "ARF"), ("CSMOTE_HAT", "HAT"), ("OOB", "OzaBag"), ("UOB", "OzaBag")]
LABEL = {"NV": "NB", "VFCSMOTE_ARF": "VFC-SMOTE (ARF)", "VFCSMOTE_HAT": "VFC-SMOTE (HAT)", "VFCSMOTE_KNN": "VFC-SMOTE (KNN)",
         "VFCSMOTE_NV": "VFC-SMOTE (NB)", "VFCSMOTE_SWT": "VFC-SMOTE (SWT)", "CSMOTE": "C-SMOTE (ARF)", "CSMOTE_HAT": "C-SMOTE (HAT)"}
lab = lambda l: LABEL.get(l, l)


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def wil(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]
    return wilcoxon(d).pvalue if (d != 0).any() else 1.0


def load(name, key, dcol):
    c = pd.read_parquet(ROOT / "analysis" / name)
    c = c[~c.learner.isin(INACTIVE)].rename(columns={key: "stream", dcol: "delay"})
    s = c.groupby(["stream", "learner", "delay"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    s["dG"] = s.refined_gmean - s.arrival_gmean_reeval
    return s


if __name__ == "__main__":
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    tracks = {"synthetic": load("synthetic_final_cells.parquet", "stream", "rho"),
              "real": load("real_final_cells.parquet", "dataset", "delta")}

    # ---- 1. re-evaluation gain, one test per learner
    rows = []
    for tr, s in tracks.items():
        g = s[s.delay > 0].groupby(["stream", "learner"]).dG.mean().unstack("learner")
        t = pd.DataFrame([(tr, lab(l), int(g[l].notna().sum()), g[l].mean(), int((g[l] > 0).sum()), wil(g[l])) for l in g.columns],
                         columns=["track", "learner", "n_streams", "mean_gain", "streams_positive", "p"])
        t["p_holm"] = holm(t.p); rows.append(t)
        print("re-evaluation gain, %s: significant after Holm over %d learners: %d; largest adjusted p = %.4f"
              % (tr, len(t), (t.p_holm < 0.05).sum(), t.p_holm.max()))
    pd.concat(rows).round(4).to_csv(TAB / "rq2_per_learner.csv", index=False)

    # ---- 2. synthetic: loss on abrupt against gradual streams (matched pairs: same generator and class ratio)
    s = tracks["synthetic"].copy()
    s["profile"] = np.where(s.stream.str.contains("G_"), "gradual", "abrupt")
    s["pair"] = s.stream.str.replace("G_", "_", regex=False)
    w = s.pivot_table(index=["pair", "profile", "learner"], columns="delay", values="arrival_gmean")
    rows = []
    for d in (0.25, 1.0, 2.0):
        loss = (w[0.0] - w[d]).groupby(["pair", "profile"]).mean().unstack("profile")      # mean over learners, per matched pair
        rows.append((d, loss.abrupt.mean(), loss.gradual.mean(), (loss.abrupt - loss.gradual).mean(),
                     int((loss.abrupt > loss.gradual).sum()), len(loss), wil(loss.abrupt - loss.gradual)))
    lp = pd.DataFrame(rows, columns=["delay_level", "loss_abrupt", "loss_gradual", "difference", "pairs_abrupt_larger", "pairs", "p"])
    lp.round(4).to_csv(TAB / "synthetic_loss_by_drift_profile.csv", index=False)
    print("\nloss under delay, abrupt against gradual streams (same absolute delay):\n", lp.round(4).to_string(index=False))

    # ---- 3. gain of each oversampler over its base on ARRIVAL predictions, per delay
    rows = []
    for tr, s in tracks.items():
        a = s.pivot_table(index=["stream", "delay"], columns="learner", values="arrival_gmean")
        for dl in sorted(s.delay.unique()):
            t = []
            for o, b in PAIRS:
                d = (a[o] - a[b]).xs(dl, level="delay").dropna()
                t.append((tr, dl, lab(o), lab(b), len(d), d.mean(), int((d > 0).sum()), wil(d)))
            t = pd.DataFrame(t, columns=["track", "delay", "oversampler", "base", "n_streams", "gain_at_arrival", "streams_won", "p"])
            t["p_holm"] = holm(t.p); rows.append(t)
    ga = pd.concat(rows)
    ga.round(4).to_csv(TAB / "gain_at_arrival_by_delay.csv", index=False)
    for tr in tracks:
        print("\ngain at arrival by delay, %s (mean over streams):\n" % tr,
              ga[ga.track == tr].pivot_table(index="oversampler", columns="delay", values="gain_at_arrival").round(3).to_string())
        big = ga[(ga.track == tr) & (ga.delay == ga[ga.track == tr].delay.max())]
        print("  at the largest delay, significant after Holm:", list(big[big.p_holm < 0.05].oversampler), "| won:", dict(zip(big.oversampler, big.streams_won)))

    # ---- 4. real: pilot recall against the gain of OOB (pilot = 200 instances of each class, re-evaluated predictions)
    pr = pd.read_csv(TAB / "real_pilot_reeval_check.csv")
    pr = pr[pr.pilot == "minority 200"][["dataset", "no_delay_run", "gain_rest"]].rename(
        columns={"no_delay_run": "pilot_minority_recall_OzaBag", "gain_rest": "OOB_gain_on_rest"}).sort_values("pilot_minority_recall_OzaBag")
    pr.round(3).to_csv(TAB / "real_pilot_recall_vs_gain.csv", index=False)
    print("\npilot recall against the gain of OOB:\n", pr.round(3).to_string(index=False))
