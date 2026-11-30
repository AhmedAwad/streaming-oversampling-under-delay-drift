"""
real_drift_memory.py -- does drift density explain memory use? (links the drift analysis to the memory probe)

B. C-SMOTE buffer: measured peak buffer (memory probe, real_memory_long.csv) against what the label-stream change
   detector predicts from the stream alone (prior-drift pass: longest stretch without a detected change, simulated
   peak buffer, number of changes). 12 datasets. Probe runs that stopped at the 1 GB budget give a lower bound.
C. Tree-based learners (HAT, ARF, SWT, OzaBag, OOB, UOB): model growth in the memory probe against error-drift density.
   late_growth = model size at the last reading / size at half that point (2 = still growing linearly, 1 = saturated);
   unit-free, so it does not depend on the number of features. Also MB per 1,000 instances.
Spearman across datasets. Output: results/tables/revision/real_drift_memory_{csmote,trees,spearman}.csv
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_final as rf, real_framework as fw

def sp(x, y):
    ok = x.notna() & y.notna()
    if ok.sum() < 4: return int(ok.sum()), np.nan, np.nan
    r, p = spearmanr(x[ok], y[ok]); return int(ok.sum()), r, p

if __name__ == "__main__":
    pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30)
    prof = pd.read_csv(fw.PROFILE); prof["dataset"] = prof.dataset.replace(fw.NAME); prof = prof.set_index("dataset").reindex(rf.DATASETS)
    pr = pd.concat([pd.read_csv(rf.ROOT / "real_prior_drift" / "prior_drift_summary.csv"),
                    pd.read_csv(rf.ROOT / "real_candidates" / "profiles" / "prior" / "prior_drift_summary.csv")])
    pr["dataset"] = pr.dataset.replace(fw.NAME); pr = pr.drop_duplicates("dataset").set_index("dataset").reindex(rf.DATASETS)
    mem = pd.read_csv(rf.TAB / "real_memory_long.csv")
    rows = []

    # ---------------- B: C-SMOTE buffer
    c = mem[mem.learner == "CSMOTE"].groupby("stream").agg(n_probe=("n", "max"), measured_peak=("buffer_instances", "max"),
                                                           status=("status", "last")).reindex(rf.DATASETS)
    b = pd.DataFrame({"n": pr.n_instances, "prior_changes": pr.n_prior_changes, "changes_per_1k": pr.changes_per_1k,
                      "longest_quiet_share": pr.longest_run_without_trim / pr.n_instances,
                      "predicted_peak_share": pr.peak_buffer / pr.n_instances,
                      "measured_peak_share": c.measured_peak / pr.n_instances, "probe_status": c.status,
                      "error_drift_per_1k": prof.drifts_per_1k})
    b["measured / predicted"] = b.measured_peak_share / b.predicted_peak_share
    b.round(3).to_csv(rf.TAB / "real_drift_memory_csmote.csv")
    print("=== B: C-SMOTE buffer (shares of the stream length; measured counts stored instances incl. synthetic) ===\n",
          b.sort_values("longest_quiet_share").round(3).to_string())
    fin = b.probe_status == "FINISHED"
    for name, x in (("longest change-free stretch (share)", b.longest_quiet_share), ("predicted peak buffer (share)", b.predicted_peak_share),
                    ("prior changes per 1k", b.changes_per_1k), ("error drifts per 1k", b.error_drift_per_1k)):
        for lab_, m in (("all 12", b.index == b.index), ("10 finished probes", fin)):
            n, r, p = sp(x[m], b.measured_peak_share[m]); rows.append(("B C-SMOTE measured peak buffer share", name, lab_, n, r, p))

    # ---------------- C: tree learners
    T = ["HAT", "ARF", "SWT", "OzaBag", "OOB", "UOB"]
    out = []
    for (st, l), g in mem[mem.learner.isin(T) & (mem.model_mb > 0)].groupby(["stream", "learner"]):
        g = g.sort_values("n"); last = g.iloc[-1]
        half = g.iloc[(g.n - last.n / 2).abs().argmin()]
        out.append((st, l, int(last.n), last.model_mb, last.status, last.model_mb / half.model_mb if half.n < last.n else np.nan,
                    1000 * last.model_mb / last.n))
    t = pd.DataFrame(out, columns=["dataset", "learner", "n_last", "mb_last", "status", "late_growth", "mb_per_1k"])
    t.round(4).to_csv(rf.TAB / "real_drift_memory_trees.csv", index=False)
    lg = t.pivot(index="dataset", columns="learner", values="late_growth").reindex(index=rf.DATASETS, columns=T)
    mk = t.pivot(index="dataset", columns="learner", values="mb_per_1k").reindex(index=rf.DATASETS, columns=T)
    show = lg.copy(); show.insert(0, "error_drift_per_1k", prof.drifts_per_1k)
    print("\n=== C: late growth of the model (size at the end / size at half-way; 2 = linear growth, 1 = saturated) ===\n",
          show.sort_values("error_drift_per_1k").round(2).to_string())
    show = mk.copy(); show.insert(0, "error_drift_per_1k", prof.drifts_per_1k)
    print("\n--- MB per 1,000 instances at the last reading ---\n", show.sort_values("error_drift_per_1k").round(3).to_string())
    for l in T:
        for name, y in (("late growth", lg[l]), ("MB per 1k instances", mk[l])):
            for an, x in (("error drifts per 1k", prof.drifts_per_1k), ("prior changes per 1k", prof.changes_per_1k)):
                n, r, p = sp(x, y); rows.append(("C %s: %s" % (rf.lab(l), name), an, "datasets with a size reading", n, r, p))
    n, r, p = sp(prof.drifts_per_1k, lg.median(axis=1)); rows.append(("C median late growth over 6 tree learners", "error drifts per 1k", "all", n, r, p))
    z = prof.drifts_per_1k == 0
    print("\nmedian late growth: no detected drift %.2f ; drifting %.2f" % (lg[z].stack().median(), lg[~z].stack().median()))

    s = pd.DataFrame(rows, columns=["quantity", "axis", "datasets", "n", "spearman", "p"])
    s.round(4).to_csv(rf.TAB / "real_drift_memory_spearman.csv", index=False)
    print("\n=== Spearman ===\n", s.round(3).to_string(index=False))
