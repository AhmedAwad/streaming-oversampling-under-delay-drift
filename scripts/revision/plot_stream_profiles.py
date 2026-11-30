"""
plot_stream_profiles.py -- per-stream profile panels for the real datasets (R3).

Three panels per dataset, all against stream position:
  A  detector firings : error drift (Hoeffding tree + ADWIN on 0/1 loss, top band)
                        and class-prior change (ADWIN on the label stream, bottom band)
  B  replayed C-SMOTE buffer (instances held; trimmed only on a prior change)
  C  local minority-class share (100 equal windows)

Inputs (already produced by RunnerRealDriftDetectionHTADWIN / RunnerRealPriorDriftADWIN):
  <root>/real_error_drift, <root>/real_prior_drift                  -- six original datasets
  <root>/real_candidates/profiles/{error,prior}                     -- six added datasets
  data/real/*.arff                                                  -- labels, for panel C (cached)

Usage
  python plot_stream_profiles.py                          # one combined figure, all 12
  python plot_stream_profiles.py --mode separate          # one figure per dataset
  python plot_stream_profiles.py --mode both --formats png pdf
  python plot_stream_profiles.py --datasets Elec GMSC Census --mode combined --name three
  python plot_stream_profiles.py --mode separate --orientation column --panels A C
Options: --datasets, --mode {combined,separate,both}, --panels (subset of A B C),
         --orientation {row,column} (separate mode), --xunits {percent,instances},
         --formats, --outdir, --name (file stem of the combined figure), --dpi
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(os.environ.get("REVISION_ROOT") or Path(__file__).resolve().parents[2] / "revision_results")
REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "real"
CACHE = ROOT / "analysis" / "stream_profile_minority.json"

# display name -> (arff file, name used in the probe outputs, probe folder group)
DATASETS = {
    "Elec":           ("Elec.arff", "Elec", "orig"),
    "Insects":        ("INSECTS-abrupt_imbalanced.arff", "Insects", "orig"),
    "KDDCup":         ("KDDCup.arff", "KDDCup", "orig"),
    "Covertype":      ("ForestCoverType.arff", "Covertype", "orig"),
    "CreditCard":     ("creditcard.arff", "CreditCard", "orig"),
    "PAKDD":          ("PAKDD.arff", "PAKDD", "orig"),
    "GMSC":           ("GMSC.arff", "GMSC", "new"),
    "AmazonEmployee": ("amazon-employee.arff", "amazon-employee", "new"),
    "Census":         ("census.arff", "census", "new"),
    "Poker":          ("poker-lsn-1-2vsAll.arff", "poker-lsn-1-2vsAll", "new"),
    "Spam":           ("SPAM.arff", "SPAM", "new"),
    "Twitter":        ("twitter.arff", "twitter", "new"),
}
DIRS = {"orig": (ROOT / "real_error_drift", ROOT / "real_prior_drift"),
        "new": (ROOT / "real_candidates" / "profiles" / "error", ROOT / "real_candidates" / "profiles" / "prior")}

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C_ERR, C_PRIOR, C_BUF, C_MIN = "#2a78d6", "#0b0b0b", "#eb6834", "#5598e7"
TITLES = {"A": "Detector firings", "B": "C-SMOTE buffer (k instances)", "C": "Minority share (%)"}
NBINS = 100


# ----------------------------------------------------------------- data
def _labels_profile(arff: Path) -> dict:
    labels, in_data = [], False
    with open(arff, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            if not in_data:
                in_data = s.lower().startswith("@data")
                continue
            labels.append(s.rsplit(",", 1)[-1].strip())
    lab = np.array(labels)
    vals, cnt = np.unique(lab, return_counts=True)
    x = (lab == vals[np.argmin(cnt)]).astype(float)
    edges = np.linspace(0, len(x), NBINS + 1).astype(int)
    loc = [float(x[a:b].mean()) if b > a else 0.0 for a, b in zip(edges[:-1], edges[1:])]
    return {"n": int(len(x)), "minority": float(x.mean()), "local": loc}


def minority_profiles(names) -> dict:
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    dirty = False
    for n in names:
        arff = DATA / DATASETS[n][0]
        key = f"{arff.name}|{arff.stat().st_size}"
        if cache.get(n, {}).get("key") != key:
            print(f"  reading labels: {arff.name}")
            cache[n] = {"key": key, **_labels_profile(arff)}
            dirty = True
    if dirty:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(cache))
    return cache


def load(names) -> dict:
    mino = minority_profiles(names)
    frames = {}
    for grp, (edir, pdir) in DIRS.items():
        frames[grp] = (pd.read_csv(edir / "drift_events.csv"), pd.read_csv(pdir / "prior_drift_events.csv"),
                       pd.read_csv(pdir / "prior_drift_trace.csv"), pd.read_csv(pdir / "prior_drift_summary.csv"))
    out = {}
    for n in names:
        _, probe, grp = DATASETS[n]
        ev, pev, tr, sm = frames[grp]
        s = sm[sm.dataset == probe].iloc[0]
        out[n] = dict(n=int(s.n_instances), err_t=ev.loc[ev.dataset == probe, "t"].to_numpy(),
                      prior_t=pev.loc[pev.dataset == probe, "t"].to_numpy(),
                      trace=tr[tr.dataset == probe], peak=int(s.peak_buffer), gate=float(s.gate_open_frac),
                      minority=mino[n]["minority"], local=np.array(mino[n]["local"]))
    return out


# ----------------------------------------------------------------- drawing
def _x(t, n, xunits):
    return np.asarray(t) / n * 100 if xunits == "percent" else np.asarray(t) / 1000


def _style(ax):
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    ax.tick_params(length=2, labelsize=7.5)


def draw(ax, panel, d, xunits):
    n = d["n"]; xmax = 100 if xunits == "percent" else n / 1000
    if panel == "A":
        ax.hlines([0.75, 0.25], 0, xmax, color=GRID, lw=5, zorder=1)
        ax.vlines(_x(d["err_t"], n, xunits), 0.55, 0.95, color=C_ERR, lw=0.9, zorder=2)
        ax.vlines(_x(d["prior_t"], n, xunits), 0.05, 0.45, color=C_PRIOR, lw=0.9, zorder=2)
        ax.set_ylim(0, 1); ax.set_yticks([0.25, 0.75])
        ax.set_yticklabels([f"prior ({len(d['prior_t'])})", f"error ({len(d['err_t'])})"])
        ax.tick_params(axis="y", length=0)
        for k in ("left", "bottom"): ax.spines[k].set_visible(False)
    elif panel == "B":
        tr = d["trace"]
        tt = np.concatenate([[0], tr.t.to_numpy()]); bb = np.concatenate([[0], tr.buffer.to_numpy()])
        ax.fill_between(_x(tt, n, xunits), 0, bb / 1000, color=C_BUF, lw=0)
        pk = d["peak"] / 1000
        ax.set_ylim(0, pk * 1.08); ax.set_yticks([0, pk]); ax.set_yticklabels(["0", f"{pk:.0f}" if pk >= 10 else f"{pk:.1f}"])
        ax.text(0.99, 0.94, f"peak {d['peak']/n*100:.0f}% of N", transform=ax.transAxes, ha="right", va="top",
                fontsize=7.5, color=INK2, bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
    elif panel == "C":
        loc = d["local"] * 100
        edges = np.linspace(0, xmax, NBINS + 1)
        ax.fill_between(np.repeat(edges, 2)[1:-1], 0, np.repeat(loc, 2), color=C_MIN, lw=0)
        pk = max(loc.max(), 1e-9)
        ax.set_ylim(0, pk * 1.08); ax.set_yticks([0, pk]); ax.set_yticklabels(["0", f"{pk:.0f}" if pk >= 10 else f"{pk:.1f}"])
        ax.text(0.99, 0.94, f"overall {d['minority']*100:.1f}%", transform=ax.transAxes, ha="right", va="top",
                fontsize=7.5, color=INK2, bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
    ax.set_xlim(0, xmax)
    _style(ax)


def _legend(fig, panels, y, ncol=None):
    h = []
    if "A" in panels:
        h += [Line2D([], [], color=C_ERR, lw=2, label="error drift (Hoeffding tree + ADWIN on loss)"),
              Line2D([], [], color=C_PRIOR, lw=2, label="class-prior change (ADWIN on labels)")]
    if "B" in panels: h.append(Patch(color=C_BUF, label="instances held by C-SMOTE"))
    if "C" in panels: h.append(Patch(color=C_MIN, label="minority share per window"))
    fig.legend(handles=h, frameon=False, fontsize=8, loc="lower center", ncol=ncol or len(h), bbox_to_anchor=(0.5, y))


def _xlabel(xunits):
    return "stream position (%)" if xunits == "percent" else "instances (thousands)"


def combined(data, names, panels, xunits, out, formats, dpi):
    w = {"A": 2.2, "B": 1.5, "C": 1.5}
    fig, axes = plt.subplots(len(names), len(panels), figsize=(4.3 * sum(w[p] for p in panels) / 1.7, 0.95 * len(names) + 1.2),
                             gridspec_kw={"width_ratios": [w[p] for p in panels], "hspace": 0.55, "wspace": 0.28}, squeeze=False)
    for i, name in enumerate(names):
        for j, p in enumerate(panels):
            ax = axes[i, j]; draw(ax, p, data[name], xunits)
            if i == 0: ax.set_title(TITLES[p], loc="left", fontsize=9.5, fontweight="bold")
            if i < len(names) - 1 and xunits == "percent": ax.set_xticklabels([])
            if i == len(names) - 1: ax.set_xlabel(_xlabel(xunits), fontsize=8.5, color=INK2)
        axes[i, 0].annotate(f"{name}\nN = {data[name]['n']:,}", xy=(0, 0.5), xycoords="axes fraction", xytext=(-78, 0),
                            textcoords="offset points", ha="right", va="center", fontsize=9, color=INK)
    fh = fig.get_figheight()
    fig.subplots_adjust(top=1 - 0.45 / fh, bottom=1.0 / fh)
    _legend(fig, panels, 0.0)
    _save(fig, out, formats, dpi)


def separate(data, name, panels, xunits, orientation, out, formats, dpi):
    d = data[name]
    if orientation == "column":
        h = {"A": 0.8, "B": 1.3, "C": 1.3}
        fig, axes = plt.subplots(len(panels), 1, figsize=(6.2, sum(h[p] for p in panels) + 1.2), sharex=True,
                                 gridspec_kw={"height_ratios": [h[p] for p in panels], "hspace": 0.45}, squeeze=False)
        axes = axes[:, 0]
    else:
        w = {"A": 2.2, "B": 1.5, "C": 1.5}
        fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * sum(w[p] for p in panels) / 1.7, 2.3),
                                 gridspec_kw={"width_ratios": [w[p] for p in panels], "wspace": 0.28}, squeeze=False)
        axes = axes[0]
    for ax, p in zip(axes, panels):
        draw(ax, p, d, xunits)
        ax.set_title(TITLES[p], loc="left", fontsize=9.5, fontweight="bold")
    for ax in (axes[-1:] if orientation == "column" else axes):
        ax.set_xlabel(_xlabel(xunits), fontsize=8.5, color=INK2)
    fig.suptitle(f"{name}  (N = {d['n']:,})", x=0.01, ha="left", fontsize=11, fontweight="bold",
                 y=1.0 if orientation == "column" else 1.08)
    _legend(fig, panels, -0.1 if orientation == "column" else -0.2, ncol=2 if orientation == "column" else None)
    _save(fig, out, formats, dpi)


def _save(fig, out: Path, formats, dpi):
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(out.with_suffix("." + ext), dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  wrote", ", ".join(str(out.with_suffix("." + e)) for e in formats))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS), help="display names; default = all twelve")
    ap.add_argument("--mode", choices=["combined", "separate", "both"], default="combined")
    ap.add_argument("--panels", nargs="*", default=["A", "B", "C"], choices=["A", "B", "C"])
    ap.add_argument("--orientation", choices=["row", "column"], default="row", help="panel layout in separate mode")
    ap.add_argument("--xunits", choices=["percent", "instances"], default="percent")
    ap.add_argument("--formats", nargs="*", default=["png"])
    ap.add_argument("--outdir", default=str(REPO / "results" / "figures" / "revision" / "stream_profiles"))
    ap.add_argument("--name", default="stream_profile_all", help="file stem of the combined figure")
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args()
    unknown = [d for d in a.datasets if d not in DATASETS]
    if unknown:
        raise SystemExit(f"unknown dataset(s) {unknown}; choose from {list(DATASETS)}")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "text.color": INK, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    data = load(a.datasets)
    out = Path(a.outdir)
    if a.mode in ("combined", "both"):
        combined(data, a.datasets, a.panels, a.xunits, out / a.name, a.formats, a.dpi)
    if a.mode in ("separate", "both"):
        for n in a.datasets:
            separate(data, n, a.panels, a.xunits, a.orientation, out / f"stream_profile_{n}", a.formats, a.dpi)


if __name__ == "__main__":
    main()
