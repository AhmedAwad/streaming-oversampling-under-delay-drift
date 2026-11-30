"""
plot_decision_flow.py -- decision flow chart for the revised recommendations (replaces V1 Fig. 9).
Numbers quoted in the chart come from results/tables/revision/real_* (12 real datasets).
Output: results/figures/revision/real_decision_flow.{pdf,png}
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

FIG = Path(__file__).resolve().parents[2] / "results" / "figures" / "revision"
INK, INK2, LINE = "#0b0b0b", "#52514e", "#3d3c39"
FILL_STEP, FILL_DEC, FILL_OUT, FILL_NOTE = "#ffffff", "#eef3fb", "#eaf6ef", "#f6f5f2"

fig, ax = plt.subplots(figsize=(9.6, 7.6))
ax.set_xlim(0, 12.6); ax.set_ylim(4.0, 14.2); ax.axis("off")
plt.rcParams.update({"font.family": "DejaVu Sans"})


def box(cx, cy, w, h, text, fill=FILL_STEP, dashed=False, fs=9):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fill, ec=LINE, lw=1.1, ls=(0, (4, 3)) if dashed else "-"))
    lines = text.split("\n"); n = len(lines); step = 0.36
    y0 = cy + step * (n - 1) / 2
    for i, t in enumerate(lines):                      # first line = heading
        ax.text(cx, y0 - i * step, t, ha="center", va="center", fontsize=fs, color=INK if i == 0 else INK2,
                fontweight="bold" if i == 0 else "normal")


def diamond(cx, cy, hw, hh, text):
    ax.add_patch(Polygon([(cx, cy + hh), (cx + hw, cy), (cx, cy - hh), (cx - hw, cy)], closed=True, fc=FILL_DEC, ec=LINE, lw=1.1))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=9, color=INK, fontweight="bold", linespacing=1.4)


def arrow(p, q, label=None, lp=None):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=LINE, lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=11))
    if label:
        ax.text(lp[0], lp[1], label, ha="center", va="center", fontsize=8.5, color=INK, fontstyle="italic")


def elbow(p, corner, q, label=None, lp=None):
    ax.plot([p[0], corner[0]], [p[1], corner[1]], color=LINE, lw=1.1, solid_capstyle="butt")
    arrow(corner, q, label, lp)


CX, LX, RX, NX = 4.4, 1.9, 6.9, 10.75

# start
box(CX, 13.55, 5.0, 0.75, "Imbalanced data stream with delayed labels")
arrow((CX, 13.17), (CX, 12.72))

# standing mechanism: re-evaluation
box(CX, 11.8, 5.8, 1.8, "Re-evaluate each prediction when its label arrives\nequals the no-delay prediction, for any delay length\nrecovers the delay loss for every learner\n(up to 0.47 G-mean; nothing to recover without drift)", fill=FILL_OUT)
arrow((CX, 10.9), (CX, 10.4))

# pilot, scored with re-evaluated predictions
box(CX, 9.65, 5.8, 1.5, "Short pilot on the start of the stream\nrun a bare learner, without oversampling\nminority-class recall of its re-evaluated predictions")
arrow((CX, 8.9), (CX, 8.42))

# decision: learnability
diamond(CX, 7.2, 2.45, 1.22, "Does the bare learner\nalready recall the\nminority class well?")
elbow((CX - 2.45, 7.2), (LX, 7.2), (LX, 5.83), "yes", (LX + 0.38, 6.5))
elbow((CX + 2.45, 7.2), (RX, 7.2), (RX, 5.83), "no, or in doubt", (RX + 1.05, 6.5))
box(LX, 5.1, 3.4, 1.45, "Do not oversample\nkeep the bare learner\noversampling adds little here", fill=FILL_OUT)
box(RX, 5.1, 3.4, 1.45, "Oversample with OOB\nconsistent gain on real data\nabout 1.5× the cost of its base", fill=FILL_OUT)

# side notes (what does NOT enter the decision)
ax.text(NX, 13.55, "Excluded from the decision", ha="center", va="center", fontsize=9, color=INK, fontweight="bold")
box(NX, 12.1, 3.3, 1.5, "Synthetic benchmarks\ntheir ranking does not\ncarry over to real streams", fill=FILL_NOTE, dashed=True)
box(NX, 10.3, 3.3, 1.5, "Delay length, drift density\ndo not change whether\nto oversample", fill=FILL_NOTE, dashed=True)
box(NX, 8.5, 3.3, 1.5, "Picking a learner from the pilot\nunreliable unless the pilot\nis a large part of the stream", fill=FILL_NOTE, dashed=True)
box(NX, 5.83, 3.3, 2.9, "VFC-SMOTE, C-SMOTE\nno reliable accuracy gain\n2–16× the cost of the base\nC-SMOTE memory grows with the\nlongest stretch without drift\npauses of seconds to minutes", fill=FILL_NOTE, dashed=True)

fig.tight_layout(pad=0.3)
FIG.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(FIG / f"real_decision_flow.{ext}", dpi=200, bbox_inches="tight")
print("saved", FIG / "real_decision_flow.pdf")
