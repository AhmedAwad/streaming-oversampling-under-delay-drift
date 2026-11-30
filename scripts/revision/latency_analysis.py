"""Per-instance latency on CreditCard (reviewer point R4): typical cost, tail, and single-step pauses.

Input: output of moa.tasks.RunnerLatencyProbe, one run per learner x delay (seed 1009):
  <dir>/CreditCard__<learner>__delta<X>pct__seed1009__latsum.csv   run summary
  <dir>/..._latraw.bin                                             step time of every instance (int32 BE, microseconds)
Step time of an instance = predict it + train on the labels released at that step (wall clock).

Writes:
  results/tables/revision/real_latency_creditcard_runs.csv   one row per learner x delay
  results/tables/revision/real_latency_creditcard.csv        one row per learner (summary over the four delays)
  results/tables/revision/real_latency_creditcard.tex        the same as a LaTeX table
  results/figures/revision/real_latency_creditcard.pdf/.png  (a) latency range per learner, (b) cumulative time
The first WARMUP instances are left out of every statistic (JVM start-up, not the learner).
"""
import glob
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ROOT = os.environ.get("REVISION_ROOT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "revision_results")
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "latency_creditcard")
TAB = os.path.join(REPO, "results", "tables", "revision")
FIG = os.path.join(REPO, "results", "figures", "revision")
WARMUP = 1000            # instances
PAUSE_US = 1_000_000     # a "pause" = one step longer than 1 s
# CreditCard arrival process (from its time column): 284,807 instances in 172,792 s; busiest second has 36 arrivals
MEAN_GAP_S = 172792 / 284807
PEAK_GAP_S = 1 / 36

# (key, label, family)
LEARNERS = [("NV", "NB", "base"), ("HAT", "HAT", "base"), ("KNN", "KNN", "base"), ("ARF", "ARF", "base"),
            ("SWT", "SWT", "base"), ("OzaBag", "OzaBag", "base"), ("UOB", "UOB", "resampling ensemble"),
            ("OOB", "OOB", "resampling ensemble"),
            ("VFCSMOTE_NV", "VFC-SMOTE (NB)", "VFC-SMOTE"), ("VFCSMOTE_HAT", "VFC-SMOTE (HAT)", "VFC-SMOTE"),
            ("VFCSMOTE_KNN", "VFC-SMOTE (KNN)", "VFC-SMOTE"), ("VFCSMOTE_ARF", "VFC-SMOTE (ARF)", "VFC-SMOTE"),
            ("VFCSMOTE_SWT", "VFC-SMOTE (SWT)", "VFC-SMOTE"),
            ("CSMOTE_HAT", "C-SMOTE (HAT)", "C-SMOTE"), ("CSMOTE", "C-SMOTE", "C-SMOTE")]
LABEL = {k: l for k, l, _ in LEARNERS}
FAMILY = {k: f for k, _, f in LEARNERS}
COLOR = {"base": "#555555", "resampling ensemble": "#555555", "VFC-SMOTE": "#0072B2", "C-SMOTE": "#D55E00"}


def load_raw(path):
    return np.fromfile(path, dtype=">i4").astype(np.int64)      # microseconds


def per_run():
    rows = []
    for f in sorted(glob.glob(os.path.join(SRC, "*__latraw.bin"))):
        m = re.match(r"(.+?)__(.+?)__delta(.+?)pct__seed(\d+)__latraw\.bin", os.path.basename(f))
        learner, delta = m.group(2), float(m.group(3).replace("p", "."))
        r = load_raw(f)[WARMUP:]
        big = r > PAUSE_US
        rows.append(dict(learner=learner, delta_pct=delta, n=len(r),
                         median_us=np.median(r), p99_us=np.percentile(r, 99), p999_us=np.percentile(r, 99.9),
                         max_s=r.max() / 1e6, mean_us=r.mean(), total_s=r.sum() / 1e6,
                         pauses=int(big.sum()), pause_total_s=r[big].sum() / 1e6,
                         pause_share=r[big].sum() / r.sum(),
                         mean_without_pauses_us=r[~big].mean(),
                         pause_at=";".join(str(i + WARMUP + 1) for i in np.where(big)[0])))
    return pd.DataFrame(rows)


def per_learner(runs):
    g = runs.groupby("learner")
    s = pd.DataFrame({
        "median_us": g["median_us"].median(), "median_us_min": g["median_us"].min(), "median_us_max": g["median_us"].max(),
        "p99_ms": g["p99_us"].median() / 1e3, "p999_ms": g["p999_us"].median() / 1e3,
        "mean_ms": g["mean_us"].median() / 1e3,
        "max_s_min": g["max_s"].min(), "max_s_max": g["max_s"].max(),
        "pauses_min": g["pauses"].min(), "pauses_max": g["pauses"].max(),
        "pause_share_min": g["pause_share"].min(), "pause_share_max": g["pause_share"].max()})
    s = s.reindex([k for k, _, _ in LEARNERS if k in s.index])
    s.insert(0, "label", [LABEL[k] for k in s.index])
    return s


def fmt(v, small=2):
    if v >= 100:
        return "%.0f" % v
    if v >= 10:
        return "%.1f" % v
    return ("%." + str(small) + "f") % v


def rng(a, b, f=fmt):
    return f(a) if f(a) == f(b) else "%s--%s" % (f(a), f(b))


def unit(us):
    """A duration given in microseconds, written with the unit that keeps 2-3 significant digits."""
    for div, u in ((1e6, "s"), (1e3, "ms"), (1, r"$\mu$s")):
        if us >= div:
            v = us / div
            return ("%.0f" % v if v >= 100 else "%.1f" % v) + r"\," + u
    return r"$<$1\,$\mu$s"


def write_tex(s, path):
    bs = "\\"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("% Per-instance processing time on CreditCard (284,807 instances, seed 1009). Median, percentiles and mean:\n")
        fh.write("%% median over the four label delays. Longest step and steps > 1 s: range over the four delays. First %d\n" % WARMUP)
        fh.write("% instances excluded (JVM start-up).\n")
        fh.write(bs + "begin{tabular}{lrrrrrrr}\n" + bs + "toprule\n")
        fh.write("Learner & Median & 99th pct. & 99.9th pct. & Mean & Longest step & Steps $>$1" + bs + ",s & Time in them "
                 + bs + bs + "\n" + bs + "midrule\n")
        prev = None
        for k, r in s.iterrows():
            fam = FAMILY[k]
            if prev is not None and (fam in ("VFC-SMOTE", "C-SMOTE")) and fam != prev:
                fh.write(bs + "midrule\n")
            prev = fam
            if r["pauses_max"] == 0:
                share, longest = "--", unit(r["max_s_max"] * 1e6)
            else:
                share = rng(100 * r["pause_share_min"], 100 * r["pause_share_max"], lambda v: "%.0f" % v) + bs + "," + bs + "%"
                longest = rng(r["max_s_min"], r["max_s_max"], lambda v: "%.0f" % v) + bs + ",s"
            cells = [r["label"], unit(r["median_us"]), unit(r["p99_ms"] * 1e3), unit(r["p999_ms"] * 1e3),
                     unit(r["mean_ms"] * 1e3), longest, rng(r["pauses_min"], r["pauses_max"], lambda v: "%d" % v), share]
            fh.write(" & ".join(cells) + " " + bs + bs + "\n")
        fh.write(bs + "bottomrule\n" + bs + "end{tabular}\n")



def figure(runs):
    d0 = runs[runs["delta_pct"] == 0.0].set_index("learner")
    order = [k for k, _, _ in LEARNERS if k in d0.index][::-1]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1]))

    # (a) range of step times per learner: median -> 99th -> 99.9th -> longest
    for y, k in enumerate(order):
        r, c = d0.loc[k], COLOR[FAMILY[k]]
        xs = [r["median_us"] / 1e6, r["p99_us"] / 1e6, r["p999_us"] / 1e6, r["max_s"]]
        ax.plot([xs[0], xs[3]], [y, y], color=c, lw=1.2, alpha=0.55, zorder=1)
        ax.scatter(xs[0], y, s=34, color=c, zorder=3)
        ax.scatter(xs[1], y, s=70, marker="|", color=c, lw=1.6, zorder=3)
        ax.scatter(xs[2], y, s=70, marker="|", color=c, lw=1.6, zorder=3)
        ax.scatter(xs[3], y, s=36, marker="D", facecolor="white", edgecolor=c, lw=1.4, zorder=3)
    for x, lab in ((PEAK_GAP_S, "gap between arrivals,\nbusiest second (28 ms)"), (MEAN_GAP_S, "mean gap between\narrivals (0.61 s)")):
        ax.axvline(x, color="#999999", lw=0.8, ls=(0, (4, 3)), zorder=0)
        ax.text(x, len(order) - 0.35, lab, fontsize=7, color="#666666", ha="right" if x < 0.1 else "left", va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(5e-7, 5e3)
    ax.set_ylim(-0.7, len(order) + 0.9)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([LABEL[k] for k in order], fontsize=8.5)
    ax.set_xticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000])
    ax.set_xticklabels(["1 µs", "10 µs", "100 µs", "1 ms", "10 ms", "100 ms", "1 s", "10 s", "100 s", "1000 s"], fontsize=8)
    ax.set_xlabel("Processing time of one instance (log scale)", fontsize=9.5)
    ax.set_title("(a) Typical cost and tail, no delay", fontsize=10, loc="left")
    ax.grid(True, axis="x", which="major", color="#ececec", lw=0.6)
    h = [plt.Line2D([], [], marker="o", ls="", color="#333333", ms=6, label="median"),
         plt.Line2D([], [], marker="|", ls="", color="#333333", ms=9, mew=1.6, label="99th and 99.9th pct."),
         plt.Line2D([], [], marker="D", ls="", mfc="white", mec="#333333", ms=6, mew=1.4, label="longest step")]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.27), ncol=3, frameon=False, fontsize=8)

    # (b) cumulative processing time along the stream, base learner held fixed (HAT)
    series = [("CSMOTE", "#D55E00", "-"), ("CSMOTE_HAT", "#E69F00", "--"), ("VFCSMOTE_HAT", "#0072B2", "-"),
              ("HAT", "#555555", ":")]
    for k, c, ls in series:
        f = glob.glob(os.path.join(SRC, "CreditCard__%s__delta0p0pct__*__latraw.bin" % k))
        if not f:
            continue
        cum = np.cumsum(load_raw(f[0])) / 1e6
        idx = np.unique(np.concatenate([np.arange(0, len(cum), 200), np.where(np.diff(cum) > 0.5)[0],
                                        np.where(np.diff(cum) > 0.5)[0] + 1, [len(cum) - 1]]))
        bx.plot((idx + 1) / 1000, cum[idx], color=c, ls=ls, lw=1.8, label=LABEL[k])
        bx.text(len(cum) / 1000 * 1.01, cum[-1] * {"CSMOTE": 1.25, "CSMOTE_HAT": 0.72}.get(k, 1.0), LABEL[k], fontsize=8, color=c, va="center")
    bx.set_yscale("log")
    bx.set_ylim(1e-2, 5e3)
    bx.set_xlim(0, 284.807 * 1.33)
    bx.set_xticks([0, 50, 100, 150, 200, 250])
    bx.set_yticks([1e-2, 1e-1, 1, 10, 100, 1000])
    bx.set_yticklabels(["10 ms", "100 ms", "1 s", "10 s", "100 s", "1000 s"], fontsize=8)
    bx.tick_params(axis="x", labelsize=8)
    bx.set_xlabel("Instances processed (thousands)", fontsize=9.5)
    bx.set_ylabel("Cumulative processing time (log scale)", fontsize=9.5)
    bx.set_title("(b) Where the time goes, no delay", fontsize=10, loc="left")
    bx.grid(True, which="major", color="#ececec", lw=0.6)
    for a in (ax, bx):
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, "real_latency_creditcard." + ext), dpi=200)
    plt.close(fig)


def main():
    os.makedirs(TAB, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    runs = per_run()
    runs["learner"] = pd.Categorical(runs["learner"], [k for k, _, _ in LEARNERS])
    runs = runs.sort_values(["learner", "delta_pct"]).reset_index(drop=True)
    runs.to_csv(os.path.join(TAB, "real_latency_creditcard_runs.csv"), index=False, float_format="%.3f")
    s = per_learner(runs.assign(learner=runs["learner"].astype(str)))
    s.to_csv(os.path.join(TAB, "real_latency_creditcard.csv"), float_format="%.4f")
    write_tex(s, os.path.join(TAB, "real_latency_creditcard.tex"))
    figure(runs.assign(learner=runs["learner"].astype(str)))
    pd.set_option("display.width", 250)
    print(runs[["learner", "delta_pct", "median_us", "p99_us", "p999_us", "max_s", "mean_us", "total_s", "pauses",
                "pause_share", "mean_without_pauses_us", "pause_at"]].round(2).to_string(index=False))
    print(open(os.path.join(TAB, "real_latency_creditcard.tex"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
