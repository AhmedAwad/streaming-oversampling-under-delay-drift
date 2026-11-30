"""Real-stream memory analysis (reviewer point R4): model size of every learner under a 1 GB model budget.

Reads every memory-probe CSV (cols: track,stream,learner,seed,n,buffer_instances,model_bytes,status), merges them
into one long table and writes:
  results/tables/revision/real_memory_long.csv     all measurements (one row per stream, learner, n)
  results/tables/revision/real_memory_peak.csv     per stream x learner: peak MB, n reached, peak buffer, status
  results/tables/revision/real_memory_peak.tex     stream x learner peak-MB table (">1000" = budget exceeded)
  results/figures/revision/real_memory_growth.pdf/.png   model size vs instances, one panel per stream
model_bytes = -1 means "not measured at this n" (bytes are sampled more sparsely than the buffer count).
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ROOT = os.environ.get("REVISION_ROOT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "revision_results")
SRC = sys.argv[1:] or [os.path.join(ROOT, "analysis", "mem_budget_real*.csv"),
                       os.path.join(ROOT, "mem_probe_vm1", "mem_budget_*.csv"),
                       # isolation-fixed re-measure of the kNN-based learners; listed last so it wins ties
                       os.path.join(ROOT, "mem_probe_knn_fix", "mem_budget_*.csv")]
TAB = os.path.join(REPO, "results", "tables", "revision")
FIG = os.path.join(REPO, "results", "figures", "revision")
BUDGET_MB = 1000
# Learners whose reading is contaminated when they run after C-SMOTE in the same JVM (C-SMOTE appends its buffered
# instances to the shared dataset object, which kNN then copies into its window). Left out of the .tex table until
# they are re-measured in a JVM of their own; set to () once clean files are in.
REMEASURE = ()

STREAMS = ["Elec", "PAKDD", "CreditCard", "Insects", "KDDCup", "Covertype",
           "GMSC", "AmazonEmployee", "Census", "Poker", "Spam", "Twitter"]
LEARNERS = ["CSMOTE", "CSMOTE_HAT", "VFCSMOTE_HAT", "VFCSMOTE_ARF", "VFCSMOTE_KNN", "VFCSMOTE_NV", "VFCSMOTE_SWT",
            "OOB", "UOB", "OzaBag", "HAT", "NV", "KNN", "ARF", "SWT"]
LABEL = {"CSMOTE": "C-SMOTE", "CSMOTE_HAT": "C-SMOTE (HAT)", "VFCSMOTE_HAT": "VFC-SMOTE (HAT)",
         "VFCSMOTE_ARF": "VFC-SMOTE (ARF)", "VFCSMOTE_KNN": "VFC-SMOTE (KNN)", "VFCSMOTE_NV": "VFC-SMOTE (NB)",
         "VFCSMOTE_SWT": "VFC-SMOTE (SWT)", "NV": "NB"}


def load():
    frames = []
    for pat in SRC:
        for f in sorted(glob.glob(pat)):
            if os.path.getsize(f) == 0:
                continue
            d = pd.read_csv(f)
            d["_order"] = len(frames)
            frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d = d[d["learner"].isin(LEARNERS)]
    # a learner measured in more than one file: keep the file that got furthest
    reach = d.groupby(["stream", "learner", "_order"])["n"].max().reset_index()
    best = reach.sort_values(["n", "_order"]).groupby(["stream", "learner"]).tail(1)
    d = d.merge(best[["stream", "learner", "_order"]], on=["stream", "learner", "_order"])
    d = d.drop(columns=["_order", "track", "seed"]).sort_values(["stream", "learner", "n"])
    # A reading below -1 is a 32-bit overflow of the size counter (model > 2^31 bytes): undo one wrap (a lower
    # bound), mark the learner as over budget there and drop anything it logged afterwards.
    ovf = d["model_bytes"] < -1
    d.loc[ovf, "model_bytes"] += 2 ** 32
    d.loc[ovf, "status"] = "EXCEEDED"
    first = d[ovf].groupby(["stream", "learner"])["n"].min().rename("_cut").reset_index()
    d = d.merge(first, on=["stream", "learner"], how="left")
    d = d[d["_cut"].isna() | (d["n"] <= d["_cut"])].drop(columns="_cut")
    d["model_mb"] = d["model_bytes"].where(d["model_bytes"] >= 0) / 1e6
    return d.reset_index(drop=True)


def peak_table(d):
    rows = []
    for (s, l), g in d.groupby(["stream", "learner"]):
        m = g.dropna(subset=["model_mb"])
        if m.empty:
            continue
        rows.append(dict(stream=s, learner=l, peak_mb=m["model_mb"].max(), n_reached=int(g["n"].max()),
                         peak_buffer=int(g["buffer_instances"].max()), status=g["status"].iloc[-1]))
    p = pd.DataFrame(rows)
    p["remeasure"] = p["learner"].isin(REMEASURE)
    p["stream"] = pd.Categorical(p["stream"], [s for s in STREAMS if s in set(p["stream"])])
    p["learner"] = pd.Categorical(p["learner"], LEARNERS)
    return p.sort_values(["stream", "learner"]).reset_index(drop=True)


def cell(r):
    if r["status"] == "EXCEEDED":
        return r"$>$1000\textsuperscript{%dk}" % round(r["n_reached"] / 1000)
    v = r["peak_mb"]
    return "$<$1" if v < 1 else ("%.0f" % v)


def write_tex(p, path):
    p = p.copy()
    p["cell"] = p.apply(cell, axis=1)
    w = p.pivot(index="stream", columns="learner", values="cell").reindex(columns=LEARNERS)
    w = w.drop(columns=[c for c in REMEASURE if c in w.columns]).dropna(axis=1, how="all").fillna("--")
    cols = [LABEL.get(c, c) for c in w.columns]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("% Peak model size in MB per real stream (model budget 1000 MB). ")
        fh.write("'>1000^{k}': budget exceeded after k thousand instances; '--': not measured.\n")
        fh.write("\\begin{tabular}{l" + "r" * len(cols) + "}\n\\toprule\n")
        fh.write("Stream & " + " & ".join("\\rotatebox{70}{%s}" % c for c in cols) + " \\\\\n\\midrule\n")
        for s, r in w.iterrows():
            fh.write(s + " & " + " & ".join(r.values) + " \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")


def figure(d, p):
    # colour + line style + marker, so series stay distinct without colour
    series = [("CSMOTE", "#D55E00", "-", "o"), ("CSMOTE_HAT", "#E69F00", "--", "s"),
              ("VFCSMOTE_HAT", "#0072B2", "-", "^"), ("HAT", "#555555", ":", "D")]
    streams = [s for s in STREAMS if s in set(d["stream"]) and
               not d[(d["stream"] == s) & (d["learner"] == "CSMOTE")]["model_mb"].dropna().empty]
    ncol = 4
    nrow = -(-len(streams) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 2.5 * nrow), squeeze=False)
    for ax, s in zip(axes.flat, streams):
        for l, c, ls, mk in series:
            g = d[(d["stream"] == s) & (d["learner"] == l)].dropna(subset=["model_mb"])
            if g.empty:
                continue
            ax.plot(g["n"] / 1000, g["model_mb"].clip(lower=0.05), color=c, ls=ls, marker=mk, ms=3, lw=1.6,
                    label=LABEL.get(l, l))
        ax.axhline(BUDGET_MB, color="#999999", lw=0.8)
        ax.set_yscale("log")
        ax.set_ylim(0.05, 3000)
        ax.set_title(s, fontsize=10)
        ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
        ax.tick_params(labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in axes.flat[len(streams):]:
        ax.set_visible(False)
    axes[0][0].text(0.02, BUDGET_MB * 1.15, "1 GB budget", fontsize=7, color="#666666",
                    transform=axes[0][0].get_yaxis_transform())
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.supxlabel("Instances processed (thousands)", fontsize=10)
    fig.supylabel("Model size (MB, log scale)", fontsize=10)
    fig.tight_layout(rect=(0.01, 0.01, 1, 0.96))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, "real_memory_growth." + ext), dpi=200)
    plt.close(fig)


def main():
    os.makedirs(TAB, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    d = load()
    d.to_csv(os.path.join(TAB, "real_memory_long.csv"), index=False)
    p = peak_table(d)
    p.to_csv(os.path.join(TAB, "real_memory_peak.csv"), index=False, float_format="%.2f")
    write_tex(p, os.path.join(TAB, "real_memory_peak.tex"))
    figure(d, p)
    pd.set_option("display.width", 250)
    w = p.pivot(index="stream", columns="learner", values="peak_mb").round(0)
    print(w.to_string())
    print("\nEXCEEDED:\n", p[p["status"] == "EXCEEDED"].to_string(index=False))
    print("\nnot FINISHED/EXCEEDED:\n", p[~p["status"].isin(["FINISHED", "EXCEEDED"])].to_string(index=False))
    print("\ncells per stream:\n", p.groupby("stream", observed=True)["learner"].count().to_string())


if __name__ == "__main__":
    main()
