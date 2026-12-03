"""
real_parity.py -- real-stream counterparts of the synthetic table and figures, and seed variability.

Reads the cell caches written by real_final.py and synthetic_final.py (no result file is re-read) and writes

  results/tables/revision/real_levels_common.{csv,tex}     Table: G-mean at arrival per delay and after re-evaluation,
                                                            mean over the datasets that every learner completed
  results/tables/revision/real_levels_amazonemployee.csv   the same levels on the one dataset left out of that mean
  results/tables/revision/{real,synthetic}_seed_variability.csv        mean and SD over seeds per stream, learner, delay
  results/tables/revision/{real,synthetic}_seed_variability_summary.csv per learner: median and largest SD
  results/tables/revision/real_gain_seed_variability.csv   gain of each oversampler over its base: mean and SD over seeds
  results/figures/revision/real_rq1_rq2_gmean.{pdf,png}    counterpart of synthetic_rq1_rq2_gmean
  results/figures/revision/real_rq3_did.{pdf,png}          counterpart of synthetic_rq3_did
  results/figures/revision/real_rq4_pareto.{pdf,png}       counterpart of synthetic_rq4_pareto
  results/figures/revision/real_levels_by_dataset.{pdf,png} one panel per dataset (supplement)

Run real_final.py and synthetic_final.py first.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("REVISION_ROOT") or REPO / "revision_results")
TAB = REPO / "results" / "tables" / "revision"
FIG = REPO / "results" / "figures" / "revision"

BARE = ["ARF", "HAT", "KNN", "NV", "SWT", "OzaBag"]
VFC = ["VFCSMOTE_ARF", "VFCSMOTE_HAT", "VFCSMOTE_KNN", "VFCSMOTE_NV", "VFCSMOTE_SWT"]
OTHER = ["CSMOTE", "CSMOTE_HAT", "OOB", "UOB"]
ORDER = BARE + VFC + OTHER
PAIRS = [("VFCSMOTE_ARF", "ARF"), ("VFCSMOTE_HAT", "HAT"), ("VFCSMOTE_KNN", "KNN"), ("VFCSMOTE_NV", "NV"),
         ("VFCSMOTE_SWT", "SWT"), ("CSMOTE", "ARF"), ("CSMOTE_HAT", "HAT"), ("OOB", "OzaBag"), ("UOB", "OzaBag")]
BASE_OF = dict(PAIRS)
LABEL = {"NV": "NB", "VFCSMOTE_ARF": "VFC-SMOTE (ARF)", "VFCSMOTE_HAT": "VFC-SMOTE (HAT)",
         "VFCSMOTE_KNN": "VFC-SMOTE (KNN)", "VFCSMOTE_NV": "VFC-SMOTE (NB)", "VFCSMOTE_SWT": "VFC-SMOTE (SWT)",
         "CSMOTE": "C-SMOTE (ARF)", "CSMOTE_HAT": "C-SMOTE (HAT)"}
lab = lambda l: LABEL.get(l, l)
BASE_COL = {"ARF": "#2a78d6", "HAT": "#eb6834", "KNN": "#1baf7a", "NV": "#eda100", "SWT": "#e87ba4", "OzaBag": "#008300"}
col = lambda l: BASE_COL[BASE_OF.get(l, l)]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DELTAS = [0.0, 0.1, 0.5, 1.0]
DS_ORDER = ["CreditCard", "Covertype", "AmazonEmployee", "Census", "GMSC", "Poker", "Twitter", "KDDCup", "PAKDD",
            "Spam", "Insects", "Elec"]                                  # ascending minority share, as in the paper


def save(df, name, **kw):
    df.to_csv(TAB / f"{name}.csv", **kw)


def seed_table(cells, key):
    g = cells.groupby([key, "learner", "delay"])
    out = g.agg(n_seeds=("seed", "nunique"), arrival_mean=("arrival_gmean", "mean"), arrival_sd=("arrival_gmean", "std"),
                refined_mean=("refined_gmean", "mean"), refined_sd=("refined_gmean", "std")).reset_index()
    out["learner"] = out.learner.map(lab)
    return out


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "figure.facecolor": "white", "axes.facecolor": "white"})

    cells = pd.read_parquet(ROOT / "analysis" / "real_final_cells.parquet")
    cells = cells[cells.learner.isin(ORDER)].copy()
    s = cells.groupby(["dataset", "learner", "delta"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    have = s[s.delta == 0].groupby("dataset").learner.nunique()
    COMMON = sorted(have[have == len(ORDER)].index)
    LEFT = sorted(set(s.dataset) - set(COMMON))
    print("datasets completed by all %d learners: %d  | left out: %s" % (len(ORDER), len(COMMON), LEFT))
    sc = s[s.dataset.isin(COMMON)]

    # ------------------------------------------------------------------ Table: levels on the common datasets
    arr = sc.pivot_table(index="learner", columns="delta", values="arrival_gmean").loc[ORDER, DELTAS]
    ref = sc[sc.delta > 0].pivot_table(index="learner", columns="delta", values="refined_gmean").loc[ORDER, DELTAS[1:]]
    assert not arr.isna().any().any() and not ref.isna().any().any()
    lev = pd.concat({"arrival G": arr, "refined G": ref}, axis=1)
    lev[("refined G", "mean")] = ref.mean(axis=1)
    lev.index = [lab(i) for i in lev.index]
    save(lev.round(4), "real_levels_common")
    lev.round(3).to_latex(TAB / "real_levels_common.tex", float_format="%.3f")
    print("\n=== G-mean, mean over the %d common datasets ===\n" % len(COMMON), lev.round(3).to_string())
    print("spread of refined G over the three delays, per learner (max - min):\n", (ref.max(axis=1) - ref.min(axis=1)).round(4).to_string())
    # level gain of each oversampler over its base after re-evaluation, and time ratio, on the same common datasets
    from scipy.stats import wilcoxon
    wr = sc[sc.delta > 0].groupby(["dataset", "learner"]).refined_gmean.mean().unstack("learner")
    wm = sc.groupby(["dataset", "learner"]).ms_per_inst.mean().unstack("learner")
    rows = []
    for o, b in PAIRS:
        d = (wr[o] - wr[b]).dropna()
        p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
        rows.append((lab(o), lab(b), len(d), d.mean(), int((d > 0).sum()), int((d < 0).sum()), p,
                     float(np.exp(np.log(wm[o] / wm[b]).mean())), float((wm[o] / wm[b]).median())))
    lg = pd.DataFrame(rows, columns=["oversampler", "base", "n_datasets", "refined_G_gain", "datasets_won", "datasets_lost", "p",
                                     "time_ratio_geo_mean", "time_ratio_median"])
    order = np.argsort(lg.p.values); m = len(lg); adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * lg.p.values[i]); adj[i] = min(1.0, run)
    lg["p_holm"] = adj
    save(lg.round(4), "real_level_gain_common", index=False)
    print("\n=== level gain after re-evaluation and time ratio, %d common datasets ===\n" % len(COMMON), lg.round(3).to_string(index=False))
    if LEFT:
        a2 =s[s.dataset.isin(LEFT)].pivot_table(index=["dataset", "learner"], columns="delta", values="arrival_gmean")
        r2 = s[s.dataset.isin(LEFT) & (s.delta > 0)].pivot_table(index=["dataset", "learner"], columns="delta", values="refined_gmean")
        l2 = pd.concat({"arrival G": a2, "refined G": r2}, axis=1)
        save(l2.round(4), "real_levels_amazonemployee")

    # ------------------------------------------------------------------ seed variability
    for name, f, key, dcol in [("real", "real_final_cells.parquet", "dataset", "delta"),
                               ("synthetic", "synthetic_final_cells.parquet", "stream", "rho")]:
        c = pd.read_parquet(ROOT / "analysis" / f)
        c = c[c.learner.isin(ORDER)].rename(columns={dcol: "delay"})
        t = seed_table(c, key)
        save(t.round(4), f"{name}_seed_variability", index=False)
        m = t[t.n_seeds >= 5]
        summ = m.groupby("learner").agg(cells=("arrival_sd", "size"), arrival_sd_median=("arrival_sd", "median"),
                                         arrival_sd_max=("arrival_sd", "max"), refined_sd_median=("refined_sd", "median"),
                                         refined_sd_max=("refined_sd", "max"))
        summ = summ.loc[[lab(l) for l in ORDER if lab(l) in summ.index]]
        save(summ.round(4), f"{name}_seed_variability_summary")
        print("\n=== %s: SD over seeds of the arrival G-mean (cells with at least five seeds): median %.4f, 90th pct %.4f, max %.4f"
              % (name, m.arrival_sd.median(), m.arrival_sd.quantile(.9), m.arrival_sd.max()))
    w = cells.pivot_table(index=["dataset", "delta", "seed"], columns="learner", values="arrival_gmean")
    rows = []
    for o, b in PAIRS:
        if cells[cells.learner == o].seed.nunique() < 5:
            continue
        base_mean = cells[cells.learner == b].groupby(["dataset", "delta"]).arrival_gmean.mean()
        d = (w[o].dropna().reset_index().merge(base_mean.rename("b").reset_index(), on=["dataset", "delta"]))
        d["gain"] = d[o] - d["b"]
        g = d.groupby("dataset").gain.agg(["mean", "std"]).reset_index()
        g.insert(0, "base", lab(b)); g.insert(0, "oversampler", lab(o)); rows.append(g)
    save(pd.concat(rows).round(4), "real_gain_seed_variability", index=False)

    # ------------------------------------------------------------------ Figure: levels (counterpart of synthetic_rq1_rq2_gmean)
    xs = np.arange(4)
    fam = [("Plain learners", BARE), ("VFC-SMOTE variants", VFC), ("Other oversamplers", OTHER)]
    mk = {"UOB": "s"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), sharey=True)
    for ax, (title, ls) in zip(axes, fam):
        for l in ls:
            ax.plot(xs, arr.loc[l].values, color=col(l), lw=2, marker=mk.get(l, "o"), ms=5.5, mec="white", mew=1, label=lab(l),
                    ls="-" if l != "CSMOTE_HAT" else "-")
            ax.plot(xs[1:], ref.loc[l].values, color=col(l), lw=1.6, ls=(0, (4, 2)), marker=mk.get(l, "o"), ms=4.5, mec="white", mew=1)
        ax.set_xticks(xs); ax.set_xticklabels(["0", "0.1", "0.5", "1.0"])
        ax.set_xlabel("label delay δ (% of the stream)"); ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        ax.grid(True, axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        for k in ("top", "right"): ax.spines[k].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    lo = np.floor(min(arr.values.min(), ref.values.min()) * 20) / 20 - 0.05
    axes[0].set_ylabel("G-mean (mean of %d streams)" % len(COMMON)); axes[0].set_ylim(lo, 0.9)
    fig.legend(handles=[Line2D([], [], color=INK2, lw=2, label="at arrival"),
                        Line2D([], [], color=INK2, lw=1.6, ls=(0, (4, 2)), label="after re-evaluation")],
               frameon=False, fontsize=8.5, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext in ("png", "pdf"): fig.savefig(FIG / f"real_rq1_rq2_gmean.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------ Figure: one panel per dataset (supplement)
    fig, axes = plt.subplots(3, 4, figsize=(13, 8.6), sharex=True)
    for ax, ds in zip(axes.ravel(), DS_ORDER):
        sub = s[s.dataset == ds]
        a = sub.pivot_table(index="learner", columns="delta", values="arrival_gmean")
        r = sub[sub.delta > 0].pivot_table(index="learner", columns="delta", values="refined_gmean")
        for l in ORDER:
            if l not in a.index or a.loc[l].isna().any():
                continue
            st = "-" if l in BARE else ("--" if l in VFC else ":")
            ax.plot(xs, a.loc[l, DELTAS].values, color=col(l), lw=1.3, ls=st, marker="o" if l in BARE else ("D" if l in VFC else "s"), ms=3)
        ax.set_title(ds, loc="left", fontsize=9.5, fontweight="bold")
        ax.set_xticks(xs); ax.set_xticklabels(["0", "0.1", "0.5", "1.0"])
        ax.grid(True, axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_ylim(-0.03, 1.03)
        for k in ("top", "right"): ax.spines[k].set_visible(False)
    for ax in axes[-1]: ax.set_xlabel("label delay δ (% of the stream)")
    for ax in axes[:, 0]: ax.set_ylabel("G-mean at arrival")
    hs = [Line2D([], [], color=BASE_COL[b], lw=2, label=lab(b)) for b in BARE] + \
         [Line2D([], [], color=INK2, lw=1.3, ls="-", marker="o", ms=3, label="plain learner"),
          Line2D([], [], color=INK2, lw=1.3, ls="--", marker="D", ms=3, label="VFC-SMOTE on that base"),
          Line2D([], [], color=INK2, lw=1.3, ls=":", marker="s", ms=3, label="C-SMOTE on that base; OOB, UOB on OzaBag")]
    fig.legend(handles=hs, frameon=False, fontsize=8, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.035))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "pdf"): fig.savefig(FIG / f"real_levels_by_dataset.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------ Figure: DiD forest (counterpart of synthetic_rq3_did)
    from scipy.stats import t as tdist
    s["dG"] = s.refined_gmean - s.arrival_gmean_reeval
    wd = s[s.delta > 0].pivot_table(index=["dataset", "delta"], columns="learner", values="dG")
    did_ref = pd.read_csv(TAB / "real_did.csv")
    did_ref["key"] = did_ref.oversampler + "|" + did_ref.delta.round(1).astype(str)
    did_ref = did_ref.set_index("key")
    rows = []
    for o, b in PAIRS:
        for dl, sub in (wd[o] - wd[b]).dropna().groupby("delta"):
            d = sub.values; n = len(d); se = d.std(ddof=1) / np.sqrt(n); q = tdist.ppf(0.975, n - 1)
            r = did_ref.loc["%s|%s" % (lab(o), round(dl, 1))]
            assert abs(r.mean_DiD - d.mean()) < 5e-4, (o, dl, r.mean_DiD, d.mean())
            rows.append((o, b, dl, n, d.mean(), d.mean() - q * se, d.mean() + q * se, r.p, r.p_holm))
    did = pd.DataFrame(rows, columns=["oversampler", "base", "delta", "n", "mean_DiD", "ci_lo", "ci_hi", "p", "p_holm"])
    did["sig"] = np.where(did.p_holm < 0.05, "**", np.where(did.p < 0.05, "*", ""))
    print("\n=== real DiD with intervals ===\n", did.round(4).to_string(index=False))
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    y = 0; yt, yl = [], []
    shade = {0.1: 0.45, 0.5: 0.7, 1.0: 1.0}
    lo_x = min(-0.12, did.ci_lo.min() - 0.03); hi_x = max(0.14, did.ci_hi.max() + 0.03)
    for o, b in PAIRS[::-1]:
        for dl in DELTAS[:0:-1]:
            r = did[(did.oversampler == o) & (did.delta.round(1) == dl)].iloc[0]
            ax.plot([r.ci_lo, r.ci_hi], [y, y], color=col(o), lw=2, alpha=shade[dl], solid_capstyle="round")
            ax.plot(r.mean_DiD, y, "o", ms=6.5, color=col(o), alpha=shade[dl], mec="white", mew=1)
            ax.text(hi_x - 0.012, y, r.sig, va="center", fontsize=9, color=INK)
            ax.text(lo_x + 0.002, y, f"δ={dl:g}%", va="center", fontsize=7.5, color=INK2)
            y += 1
        yt.append(y - 2); yl.append(f"{lab(o)}\nvs {lab(b)}"); y += 0.8
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(yt); ax.set_yticklabels(yl, color=INK, fontsize=8.5); ax.tick_params(axis="y", length=0)
    ax.set_xlim(lo_x, hi_x); ax.set_xlabel("DiD = ΔG(oversampler) − ΔG(base), mean and 95% CI over the datasets")
    ax.set_title("Marginal contribution of oversampling under re-evaluation\n** Holm-adjusted p < 0.05,  * unadjusted p < 0.05",
                 loc="left", fontsize=9.5, fontweight="bold")
    ax.grid(True, axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for k in ("top", "right", "left"): ax.spines[k].set_visible(False)
    for ext in ("png", "pdf"): fig.savefig(FIG / f"real_rq3_did.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------ Figures: gain lost at arrival, one file per track
    # (used as two subfigures in the paper). gain lost at arrival = gain over the base after re-evaluation minus gain at
    # arrival = dG(oversampler) - dG(base). ** Holm-adjusted p < 0.05, * unadjusted p < 0.05 (explained in the caption).
    sd = pd.read_csv(TAB / "synthetic_did.csv")
    sd["sig"] = np.where(sd.p_holm < 0.05, "**", np.where(sd.p < 0.05, "*", ""))
    save(did.round(4), "real_did_intervals", index=False)
    for name, data, key, levels, fmt in [("gain_lost_synthetic", sd, "rho", [0.25, 1.0, 2.0], "ρ={:g}"),
                                         ("gain_lost_real", did, "delta", [0.1, 0.5, 1.0], "δ={:g}%")]:
        fig, ax = plt.subplots(figsize=(6.4, 6.0))
        span = data.ci_hi.max() - data.ci_lo.min()
        lo_x = data.ci_lo.min() - 0.13 * span; hi_x = data.ci_hi.max() + 0.10 * span
        y = 0; yt, yl = [], []
        for o, b in PAIRS[::-1]:
            for k, lv in enumerate(levels[::-1]):
                r = data[(data.oversampler == o) & (np.isclose(data[key], lv))].iloc[0]
                al = [1.0, 0.7, 0.45][k]
                ax.plot([r.ci_lo, r.ci_hi], [y, y], color=col(o), lw=2, alpha=al, solid_capstyle="round")
                ax.plot(r.mean_DiD, y, "o", ms=6, color=col(o), alpha=al, mec="white", mew=1)
                ax.annotate(r.sig, (r.ci_hi, y), xytext=(5, -2.5), textcoords="offset points", va="center", ha="left",
                            fontsize=10, color=INK)
                ax.text(lo_x + 0.01 * span, y, fmt.format(lv), va="center", fontsize=7.5, color=INK2)
                y += 1
            yt.append(y - 2); yl.append(f"{lab(o)}\nvs {lab(b)}"); y += 0.8
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks(yt); ax.set_yticklabels(yl, color=INK, fontsize=9); ax.tick_params(axis="y", length=0)
        ax.set_xlim(lo_x, hi_x)
        ax.set_xlabel("gain lost at arrival: gain after re-evaluation − gain at arrival")
        ax.grid(True, axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
        for k in ("top", "right", "left"): ax.spines[k].set_visible(False)
        fig.tight_layout()
        for ext in ("png", "pdf"): fig.savefig(FIG / f"{name}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------ Figure: accuracy against cost (counterpart of synthetic_rq4_pareto)
    sc = s[s.dataset.isin(COMMON)].copy()
    sc["replay"] = sc.n_replayed / sc.n_instances
    acc = sc[sc.delta > 0].groupby("learner").refined_gmean.mean()
    rep = sc.groupby("learner").replay.mean()
    ms = sc.groupby(["dataset", "learner"]).ms_per_inst.mean().unstack("learner")
    rel = np.exp(np.log(ms.div(ms.min(axis=1), axis=0)).mean())          # geometric mean over datasets of time / cheapest learner
    pm = pd.DataFrame({"refined_gmean": acc, "replay_ratio": rep, "rel_cost": rel}).loc[ORDER]
    def pareto(df, c):
        return [not ((df[c] <= r[c]) & (df.refined_gmean >= r.refined_gmean) & ((df[c] < r[c]) | (df.refined_gmean > r.refined_gmean))).any()
                for _, r in df.iterrows()]
    pm["pareto_replays"] = pareto(pm, "replay_ratio"); pm["pareto_cpu"] = pareto(pm, "rel_cost")
    out = pm.copy(); out.index = [lab(i) for i in out.index]
    save(out.round(4), "real_pareto_common")
    print("\n=== accuracy against cost, %d common datasets ===\n" % len(COMMON), out.round(3).to_string())
    pmx = pm.reset_index().rename(columns={"index": "learner"})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    for ax, (cx, flag, xl, logx) in zip(axes, [("replay_ratio", "pareto_replays", "replayed instances per stream instance", False),
                                              ("rel_cost", "pareto_cpu", "CPU time per instance relative to the cheapest learner (log scale)", True)]):
        fr = pmx[pmx[flag]].sort_values(cx)
        ax.step(fr[cx], fr.refined_gmean, where="post", color=INK2, lw=1, ls=(0, (3, 2)), zorder=1)
        for k, (_, r) in enumerate(pmx.sort_values("refined_gmean").iterrows()):
            on = r[flag]
            ax.scatter(r[cx], r.refined_gmean, s=70 if on else 42, color=col(r.learner),
                       marker="o" if r.learner in BARE else ("D" if r.learner.startswith("VFC") else "s"),
                       edgecolor=INK if on else "white", lw=1.2 if on else 1, zorder=3)
            dx, dy, ha = ((6, 4, "left") if k % 2 == 0 else (-6, -10, "right"))
            if cx == "replay_ratio":                      # the four synthesis-based points near x = 1 crowd each other
                dx, dy, ha = {"CSMOTE": (-7, -3, "right"), "VFCSMOTE_NV": (0, 8, "center"), "VFCSMOTE_SWT": (8, 3, "left"),
                              "VFCSMOTE_ARF": (8, -9, "left")}.get(r.learner, (dx, dy, ha))
            ax.annotate(lab(r.learner), (r[cx], r.refined_gmean), xytext=(dx, dy), textcoords="offset points",
                        fontsize=7.5, ha=ha, color=INK if on else INK2)
        if logx: ax.set_xscale("log")
        else: ax.set_xscale("symlog", linthresh=1.0); ax.set_xticks([0, 1, 2, 5, 15]); ax.set_xticklabels(["0", "1", "2", "5", "15"])
        ax.set_xlabel(xl); ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        for k in ("top", "right"): ax.spines[k].set_visible(False)
    axes[0].set_ylabel("re-evaluated G-mean (mean of %d streams)" % len(COMMON))
    axes[0].set_title("Accuracy against replay count", loc="left", fontsize=10, fontweight="bold")
    axes[1].set_title("Accuracy against measured CPU time (relative)", loc="left", fontsize=10, fontweight="bold")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=INK2, label="plain learner"),
                        Line2D([], [], marker="D", ls="", color=INK2, label="VFC-SMOTE"),
                        Line2D([], [], marker="s", ls="", color=INK2, label="other oversampler"),
                        Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="not dominated (outlined)")],
               frameon=False, fontsize=8, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "pdf"): fig.savefig(FIG / f"real_rq4_pareto.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("\nfigures ->", FIG, "\ntables  ->", TAB)
