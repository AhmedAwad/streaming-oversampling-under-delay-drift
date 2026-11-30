"""Drift density of the 6 real streams vs. oversampler cost (R3 + deployability)."""
import glob, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("REVISION_ROOT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "revision_results")
DRIFT = os.path.join(ROOT, "real_error_drift")              # RunnerRealDriftDetectionHTADWIN output
COST = os.path.join(ROOT, "real_delay")
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "results", "figures", "revision", "drift_density.png")
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SER = {"ARF": "#2a78d6", "CSMOTE": "#eb6834", "VFCSMOTE_ARF": "#1baf7a"}
LAB = {"ARF": "ARF (no oversampling)", "CSMOTE": "C-SMOTE", "VFCSMOTE_ARF": "VFC-SMOTE (ARF)"}

summ = pd.read_csv(os.path.join(DRIFT, "drift_summary.csv")).set_index("dataset")
ev = pd.read_csv(os.path.join(DRIFT, "drift_events.csv"))
PRIOR = os.path.join(ROOT, "real_prior_drift")              # RunnerRealPriorDriftADWIN output
pev = pd.read_csv(os.path.join(PRIOR, "prior_drift_events.csv"))
ptr = pd.read_csv(os.path.join(PRIOR, "prior_drift_trace.csv"))
psm = pd.read_csv(os.path.join(PRIOR, "prior_drift_summary.csv")).set_index("dataset")
order = summ.sort_values("drifts_per_1k", ascending=False).index.tolist()

def longest_run(ds):
    n = summ.loc[ds, "n_instances"]
    t = np.sort(ev.loc[ev.dataset == ds, "t"].values)
    return int(np.diff(np.concatenate([[0], t, [n]])).max())
summ["longest_run"] = [longest_run(d) for d in summ.index]

mino = {}
for ds in order:
    f = sorted(glob.glob(os.path.join(COST, f"{ds}__NV__delta0p0pct__seed*.parquet")))[0]
    d = pd.read_parquet(f, columns=["t_arrival", "true_class"]).sort_values("t_arrival")
    x = (d.true_class == d.true_class.value_counts().idxmin()).values.astype(float)
    w = len(x) // 100
    mino[ds] = (x.mean(), np.array([x[i * w:(i + 1) * w].mean() for i in range(100)]))
    print(ds, "minority %.2f%%, windows with zero minority: %d/100, peak %.1f%%" % (x.mean() * 100, (mino[ds][1] == 0).sum(), mino[ds][1].max() * 100))

rows = []
for ds in order:
    for lr in SER:
        fs = glob.glob(os.path.join(COST, f"{ds}__{lr}__delta0p0pct__seed*__costStats.csv"))
        c = pd.concat(map(pd.read_csv, fs))
        rows.append((ds, lr, len(c), (c.cpu_ms / c.n_instances).median(), (c.n_replayed / c.n_instances).median()))
cost = pd.DataFrame(rows, columns=["dataset", "learner", "seeds", "ms_per_inst", "syn_per_inst"])
print(summ[["n_instances", "n_drifts", "drifts_per_1k", "longest_run"]].loc[order])
print(cost.pivot(index="dataset", columns="learner", values="ms_per_inst").loc[order].round(3))
print(cost.pivot(index="dataset", columns="learner", values="syn_per_inst").loc[order].round(3)); print(cost.seeds.unique())

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.facecolor": SURF, "figure.facecolor": SURF})
fig = plt.figure(figsize=(21, 5.0))
gs = fig.add_gridspec(1, 8, width_ratios=[2.0, 1.5, 0.52, 1.5, 0.42, 1.1, 0.12, 1.4], wspace=0.1)
y = np.arange(len(order))[::-1]

ax = fig.add_subplot(gs[0])
for yi, ds in zip(y, order):
    n = summ.loc[ds, "n_instances"]
    ax.hlines(yi, 0, 100, color=GRID, lw=6, zorder=1)
    t = ev.loc[ev.dataset == ds, "t"].values / n * 100
    ax.vlines(t, yi + 0.04, yi + 0.34, color="#2a78d6", lw=1.1, zorder=2)
    tp = pev.loc[pev.dataset == ds, "t"].values / n * 100
    ax.vlines(tp, yi - 0.34, yi - 0.04, color=INK, lw=1.1, zorder=2)
ax.set_yticks(y); ax.set_yticklabels([f"{d} (N={summ.loc[d,'n_instances']/1000:.0f}k)" + chr(10) + f"error {int(summ.loc[d,'n_drifts'])} / prior {int(psm.loc[d,'n_prior_changes'])}" for d in order], color=INK)
ax.set_xlim(0, 100); ax.set_xlabel("stream position (%)")
ax.set_title("A. ADWIN firings: error (blue) / prior (black)", loc="left", fontsize=10, fontweight="bold")
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)

ax = fig.add_subplot(gs[1])
for yi, ds in zip(y, order):
    n = summ.loc[ds, "n_instances"]; d = ptr[ptr.dataset == ds]
    pk = psm.loc[ds, "peak_buffer"]
    ax.hlines(yi - 0.3, 0, 100, color=GRID, lw=0.8)
    ax.fill_between(d.t / n * 100, yi - 0.3, yi - 0.3 + 0.6 * d.buffer / pk, color="#eb6834", lw=0)
    ax.text(102, yi, f"peak {pk/1000:.0f}k" + chr(10) + f"({pk/n*100:.0f}% of N)", va="center", fontsize=8.5)
ax.set_yticks([]); ax.set_xlim(0, 100); ax.set_xlabel("stream position (%)")
ax.set_title("B. Replayed C-SMOTE buffer (row-scaled)", loc="left", fontsize=10, fontweight="bold")
for sp in ax.spines.values(): sp.set_visible(False)
ax.tick_params(length=0)

ax = fig.add_subplot(gs[3])
xs = np.arange(100) + 0.5
for yi, ds in zip(y, order):
    ov, loc = mino[ds]
    ax.hlines(yi - 0.3, 0, 100, color=GRID, lw=0.8)
    ax.fill_between(xs, yi - 0.3, yi - 0.3 + 0.6 * loc / loc.max(), step="mid", color="#5598e7", lw=0)
    ax.text(102, yi, f"overall {ov*100:.1f}%" + "\n" + f"peak {loc.max()*100:.0f}%", va="center", fontsize=8.5)
ax.set_yticks([]); ax.set_xlim(0, 100); ax.set_xlabel("stream position (%)")
ax.set_title("C. Local minority share (row-scaled)", loc="left", fontsize=10, fontweight="bold")
for sp in ax.spines.values(): sp.set_visible(False)
ax.tick_params(length=0)

ax = fig.add_subplot(gs[5])
pv = cost.pivot(index="dataset", columns="learner", values="syn_per_inst").loc[order]
for k, lr in enumerate(["CSMOTE", "VFCSMOTE_ARF"]):
    r = pv[lr].values
    yy = y + (0.17 if k == 0 else -0.17)
    ax.barh(yy, r, height=0.3, color=SER[lr])
    for a, b in zip(yy, r): ax.text(b + 0.04, a, f"{b:.2f}" if b >= 0.01 else f"{b:.3f}", va="center", fontsize=8.5)
ax.scatter(psm.loc[order, "gate_open_frac"], y + 0.17, marker="D", s=26, color=INK, zorder=4, label="SMOTE gate open (share of stream)")
ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13))
ax.set_yticks([]); ax.set_xlim(0, 2.1); ax.set_xlabel("synthetics per real instance")
ax.set_title("D. Synthetic demand vs. gate", loc="left", fontsize=10, fontweight="bold")
for k in ("top", "right", "left"): ax.spines[k].set_visible(False)
ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)

ax = fig.add_subplot(gs[7])
piv = cost.pivot(index="dataset", columns="learner", values="ms_per_inst").loc[order]
for k, lr in enumerate(["CSMOTE", "VFCSMOTE_ARF"]):
    r = (piv[lr] / piv["ARF"]).values
    yy = y + (0.17 if k == 0 else -0.17)
    ax.barh(yy, r, height=0.3, color=SER[lr], label=LAB[lr])
    for a, b in zip(yy, r): ax.text(b + 0.08, a, f"{b:.1f}x", va="center", fontsize=8.5)
ax.axvline(1, color=INK2, lw=0.8); ax.text(1.06, y.min() - 0.45, "ARF alone", fontsize=8, color=INK2)
ax.set_yticks([]); ax.set_xlim(0, 8.3); ax.set_xlabel("CPU time per instance, relative to ARF")
ax.set_title("E. CPU overhead vs ARF (delta=0)", loc="left", fontsize=10, fontweight="bold")
for k in ("top", "right", "left"): ax.spines[k].set_visible(False)
ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8.5, loc="lower right", bbox_to_anchor=(1, 0.3))
fig.savefig(OUT, dpi=160, bbox_inches="tight")
print("saved", os.path.abspath(OUT))
