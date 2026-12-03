"""
synthetic_final.py -- paper-ready synthetic-track tables and figures for the revision.

Protocol (as V1 Section 4.5-4.7, with the reviewer-requested rigour):
  metric  : whole-stream G-mean = sqrt(R0 * R1), no window, no post-drift filter
  streams : 12 multi-drift streams (sea, seaG, sine, sineG x 1:9, 2:8, 3:7)
  seeds   : 10 per stochastic learner (1 for deterministic ones), averaged per stream
  tests   : two-sided Wilcoxon signed-rank over the 12 streams, Holm-corrected per family
  RQ1 arrival G vs rho | RQ2 dG = refined - arrival | RQ3 DiD = dG_over - dG_base
  RQ4 Pareto on (replays/N, refined G) [V1 cost axis] and on (CPU ms/instance, refined G)

RB (RebalanceStream) never rebalances under stock MOA 2020.07 (ADWIN.getWarning() is a stub),
so it is listed for transparency but excluded from the oversampler comparisons.
CSMOTE_HAT is the matched cheap-base variant (one seed; HAT and C-SMOTE are deterministic).

Outputs: results/tables/revision/synthetic_*.{csv,tex}, results/figures/revision/synthetic_*.{png,pdf}
"""
from __future__ import annotations

import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import io_revision as io

ROOT = io.DEFAULT_ROOT
REPO = Path(__file__).resolve().parents[2]
TAB = REPO / "results" / "tables" / "revision"
FIG = REPO / "results" / "figures" / "revision"
CACHE = ROOT / "analysis" / "synthetic_final_cells.parquet"

BARE = ["ARF", "HAT", "KNN", "NV", "SWT", "OzaBag"]
VFC = ["VFCSMOTE_ARF", "VFCSMOTE_HAT", "VFCSMOTE_KNN", "VFCSMOTE_NV", "VFCSMOTE_SWT"]
OTHER = ["CSMOTE", "CSMOTE_HAT", "OOB", "UOB"]
INACTIVE = ["RB"]
ORDER = BARE + VFC + OTHER + INACTIVE
PAIRS = [("VFCSMOTE_ARF", "ARF"), ("VFCSMOTE_HAT", "HAT"), ("VFCSMOTE_KNN", "KNN"),
         ("VFCSMOTE_NV", "NV"), ("VFCSMOTE_SWT", "SWT"), ("CSMOTE", "ARF"),
         ("CSMOTE_HAT", "HAT"), ("OOB", "OzaBag"), ("UOB", "OzaBag")]
BASE_OF = dict(PAIRS)
LABEL = {"VFCSMOTE_ARF": "VFC-SMOTE (ARF)", "VFCSMOTE_HAT": "VFC-SMOTE (HAT)",
         "VFCSMOTE_KNN": "VFC-SMOTE (KNN)", "VFCSMOTE_NV": "VFC-SMOTE (NB)", "NV": "NB",
         "VFCSMOTE_SWT": "VFC-SMOTE (SWT)", "CSMOTE": "C-SMOTE (ARF)",
         "CSMOTE_HAT": "C-SMOTE (HAT)", "RB": "RB (inactive)"}
lab = lambda l: LABEL.get(l, l)
# colour follows the BASE learner (fixed categorical order)
BASE_COL = {"ARF": "#2a78d6", "HAT": "#eb6834", "KNN": "#1baf7a", "NV": "#eda100",
            "SWT": "#e87ba4", "OzaBag": "#008300"}
col = lambda l: BASE_COL[BASE_OF.get(l, l)] if BASE_OF.get(l, l) in BASE_COL else "#52514e"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


# ---------------------------------------------------------------- cell metrics
def _gm(tc, pc):
    r0 = (pc[tc == 0] == 0).mean(); r1 = (pc[tc == 1] == 1).mean()
    return float(np.sqrt(r0 * r1)), float(r1), float(r0)


def _delay_cell(path):
    cfg = io.synthetic_config(ROOT)
    m = cfg.parse(os.path.basename(path))
    df = (pd.read_parquet(path, columns=["true_class", "pred_class"]) if path.endswith(".parquet")
          else pd.read_csv(path, usecols=["true_class", "pred_class"]))
    g, r1, r0 = _gm(df.true_class.to_numpy(), df.pred_class.to_numpy())
    return {"stream": m["group"], "learner": m["learner"], "rho": m["sweep"], "seed": m["seed"],
            "arrival_gmean": g, "arrival_rec1": r1, "arrival_rec0": r0}


def _reeval_hat_cell(args):
    path, gt = args
    cfg = io.synthetic_config(ROOT)
    m = cfg.parse(os.path.basename(path))
    df = pd.read_csv(path, usecols=["t_arrival", "arrival_pred", "refined_pred"])
    tc = df.t_arrival.map(gt).to_numpy()
    ga, _, _ = _gm(tc, df.arrival_pred.to_numpy()); gr, r1, r0 = _gm(tc, df.refined_pred.to_numpy())
    return {"stream": m["group"], "learner": m["learner"], "rho": m["sweep"], "seed": m["seed"],
            "arrival_gmean": ga, "refined_gmean": gr, "refined_rec1": r1, "refined_rec0": r0}


def build_cells():
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    files = (glob.glob(str(ROOT / "syn_delay" / "*.parquet"))
             + [f for f in glob.glob(str(ROOT / "syn_delay_hat" / "*.csv")) if "Stats" not in f])
    _cfg = io.synthetic_config(ROOT)
    files = [f for f in files if _cfg.parse(os.path.basename(f)) is not None]   # skip replay/cost stats
    with ProcessPoolExecutor(max_workers=8) as ex:
        delay = pd.DataFrame(list(ex.map(_delay_cell, files, chunksize=64)))
    old = pd.read_parquet(ROOT / "analysis" / "reeval_synthetic_cell_metrics.parquet")
    old = old[["stream", "learner", "rho", "seed", "arrival_gmean", "refined_gmean", "refined_rec1", "refined_rec0"]]
    gt = io.build_ground_truth(io.synthetic_config(ROOT))
    hat = [(f, gt[io.synthetic_config(ROOT).parse(os.path.basename(f))["group"]])
           for f in glob.glob(str(ROOT / "syn_reeval_hat" / "*__refined.csv"))]
    with ProcessPoolExecutor(max_workers=8) as ex:
        new = pd.DataFrame(list(ex.map(_reeval_hat_cell, hat)))
    reev = pd.concat([old, new], ignore_index=True)
    cells = delay.merge(reev, on=["stream", "learner", "rho", "seed"], how="left", suffixes=("", "_reeval"))
    cost = pd.concat(pd.read_csv(f).assign(stream=os.path.basename(f).split("__")[1])
                     for d in ("syn_delay", "syn_delay_hat") for f in glob.glob(str(ROOT / d / "*costStats.csv")))
    cost["replay_ratio"] = cost.n_replayed / cost.n_instances
    cost["ms_per_inst"] = cost.cpu_ms / cost.n_instances
    cells = cells.merge(cost[["stream", "learner", "rho", "seed", "replay_ratio", "ms_per_inst"]],
                        on=["stream", "learner", "rho", "seed"], how="left")
    cells.to_parquet(CACHE, index=False)
    return cells


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def wil(d):
    d = np.asarray(d, float)
    return wilcoxon(d).pvalue if np.any(d != 0) else 1.0


def pareto(df, cost, gain):
    out = []
    for _, r in df.iterrows():
        dom = ((df[cost] <= r[cost]) & (df[gain] >= r[gain]) & ((df[cost] < r[cost]) | (df[gain] > r[gain]))).any()
        out.append(not dom)
    return out


def save(df, name, **kw):
    df.to_csv(TAB / f"{name}.csv", **kw)
    try:
        df.to_latex(TAB / f"{name}.tex", float_format="%.3f", escape=True, **kw)
    except Exception as e:                                  # latex export is optional
        print("  (no .tex for %s: %s)" % (name, e))


# ---------------------------------------------------------------------- main
if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
                         "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "figure.facecolor": "white", "axes.facecolor": "white"})

    cells = build_cells()
    cells = cells[cells.learner.isin(ORDER)]
    print("cells:", len(cells), "| seeds per (stream,learner,rho):",
          sorted(cells.groupby(["stream", "learner", "rho"]).size().unique()))
    chk = cells.dropna(subset=["arrival_gmean_reeval"])
    print("arrival G-mean, delay track vs reeval track: max |diff| = %.4f"
          % (chk.arrival_gmean - chk.arrival_gmean_reeval).abs().max())
    # seed -> stream level
    s = cells.groupby(["stream", "learner", "rho"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    s["dG"] = s.refined_gmean - s.arrival_gmean_reeval
    RHO = [0.0, 0.25, 1.0, 2.0]; RHOD = [0.25, 1.0, 2.0]

    # ---- Table 1: levels (RQ1 + RQ2)
    arr = s.pivot_table(index="learner", columns="rho", values="arrival_gmean").loc[ORDER]
    ref = s[s.rho > 0].pivot_table(index="learner", columns="rho", values="refined_gmean").loc[ORDER]
    dG = s[s.rho > 0].pivot_table(index="learner", columns="rho", values="dG").loc[ORDER]
    t1 = pd.concat({"arrival G": arr, "refined G": ref, "dG": dG}, axis=1)
    t1.index = [lab(i) for i in t1.index]
    save(t1.round(3), "synthetic_levels")
    print("\n=== Table 1: arrival / refined G-mean and dG by rho ===\n", t1.round(3).to_string())

    # ---- RQ1: does arrival G fall with rho?  (rho=0 vs rho=2, per learner, 12 streams)
    w = s.pivot_table(index=["learner", "stream"], columns="rho", values="arrival_gmean")
    rq1 = pd.DataFrame([(l, (w.loc[l][2.0] - w.loc[l][0.0]).mean(), int(((w.loc[l][2.0] - w.loc[l][0.0]) < 0).sum()),
                         wil(w.loc[l][2.0] - w.loc[l][0.0])) for l in ORDER],
                       columns=["learner", "mean_change_rho0_to_2", "streams_lower", "p"])
    rq1["p_holm"] = holm(rq1.p)
    act = ~rq1.learner.isin(INACTIVE)                       # family used in the paper: the 15 active learners
    rq1["p_holm_active"] = np.nan
    rq1.loc[act, "p_holm_active"] = holm(rq1.p[act])
    # ---- RQ2: dG > 0 ?
    rq2 = pd.DataFrame([(l, r, sub.dG.mean(), int((sub.dG > 0).sum()), wil(sub.dG))
                        for (l, r), sub in s[s.rho > 0].groupby(["learner", "rho"])],
                       columns=["learner", "rho", "mean_dG", "streams_pos", "p"])
    rq2["p_holm"] = holm(rq2.p)
    save(rq1.round(4), "synthetic_rq1_tests", index=False); save(rq2.round(4), "synthetic_rq2_tests", index=False)
    print("\nRQ1: learners whose arrival G is lower at rho=2 than rho=0 on all 12 streams: %d/%d; Holm-sig: %d"
          % ((rq1.streams_lower == 12).sum(), len(rq1), (rq1.p_holm < 0.05).sum()))
    print(rq1.round(4).to_string(index=False))
    print("RQ2: cells with dG>0 on all 12 streams: %d/%d; Holm-sig: %d"
          % ((rq2.streams_pos == 12).sum(), len(rq2), (rq2.p_holm < 0.05).sum()))

    # ---- Table 2: DiD (RQ3)
    wd = s[s.rho > 0].pivot_table(index=["stream", "rho"], columns="learner", values="dG")
    rows = []
    for o, b in PAIRS:
        for rho, sub in (wd[o] - wd[b]).groupby("rho"):
            d = sub.values; se = d.std(ddof=1) / np.sqrt(len(d))
            rows.append((o, b, rho, d.mean(), d.mean() - 2.201 * se, d.mean() + 2.201 * se,
                         int((d > 0).sum()), int((d < 0).sum()), wil(d)))
    did = pd.DataFrame(rows, columns=["oversampler", "base", "rho", "mean_DiD", "ci_lo", "ci_hi", "pos", "neg", "p"])
    did["p_holm"] = holm(did.p)
    did["sig"] = np.where(did.p_holm < 0.05, "**", np.where(did.p < 0.05, "*", ""))
    save(did.round(4), "synthetic_did", index=False)
    print("\n=== Table 2: DiD (Holm over %d cells) ===\n" % len(did), did.round(4).to_string(index=False))

    # ---- level gain over own base (refined G), for context
    wr = s[s.rho > 0].groupby(["stream", "learner"]).refined_gmean.mean().unstack("learner")
    lg = pd.DataFrame([(o, b, (wr[o] - wr[b]).mean(), int(((wr[o] - wr[b]) > 0).sum()), wil(wr[o] - wr[b]))
                       for o, b in PAIRS], columns=["oversampler", "base", "refined_G_gain", "streams_won", "p"])
    lg["p_holm"] = holm(lg.p)
    save(lg.round(4), "synthetic_level_gain", index=False)
    print("\n=== refined G-mean gain over own base (mean over rho>0; 12 streams) ===\n", lg.round(4).to_string(index=False))

    # ---- Table 3: Pareto (RQ4), RB excluded
    c = (s[(s.rho > 0) & ~s.learner.isin(INACTIVE)].groupby(["learner", "rho"])
         [["refined_gmean", "replay_ratio", "ms_per_inst"]].mean().reset_index())
    out = []
    for rho, sub in c.groupby("rho"):
        sub = sub.copy()
        sub["pareto_replays"] = pareto(sub, "replay_ratio", "refined_gmean")
        sub["pareto_cpu"] = pareto(sub, "ms_per_inst", "refined_gmean")
        out.append(sub)
    par = pd.concat(out)
    save(par.round(4), "synthetic_pareto", index=False)
    print("\n=== Table 3: Pareto-optimal per rho ===")
    for rho, sub in par.groupby("rho"):
        print(f"rho={rho}: replays -> {sorted(sub[sub.pareto_replays].learner)} | CPU -> {sorted(sub[sub.pareto_cpu].learner)}")
    pm = par.groupby("learner")[["refined_gmean", "replay_ratio", "ms_per_inst"]].mean()
    every_rho = {"replays": set(par.groupby("learner").pareto_replays.all().pipe(lambda x: x[x].index)),
                 "cpu": set(par.groupby("learner").pareto_cpu.all().pipe(lambda x: x[x].index))}
    # time per stream; relative figures are geometric means over streams of per-stream ratios (same definition as the real track)
    ms = (s[(s.rho > 0) & ~s.learner.isin(INACTIVE)].groupby(["stream", "learner"]).ms_per_inst.mean().unstack("learner"))
    pm["rel_cost"] = np.exp(np.log(ms.div(ms.min(axis=1), axis=0)).mean())      # CPU time relative to the cheapest learner
    # "not dominated" on the averages over the delays (the definition used for both tracks in the paper)
    pm["pareto_replays_all_rho"] = pareto(pm, "replay_ratio", "refined_gmean")
    pm["pareto_cpu_all_rho"] = pareto(pm, "rel_cost", "refined_gmean")
    print("not dominated on the averages: replays", sorted(pm[pm.pareto_replays_all_rho].index), "| cpu", sorted(pm[pm.pareto_cpu_all_rho].index))
    print("Pareto-optimal at every rho:    replays", sorted(every_rho["replays"]), "| cpu", sorted(every_rho["cpu"]))
    print(pm.loc[[l for l in ORDER if l in pm.index]].round(3).to_string())
    # time of each oversampler relative to its own base (geometric mean over streams of the per-stream ratio)
    lg["time_ratio_to_base"] = [float(np.exp(np.log(ms[o] / ms[b]).mean())) for o, b in PAIRS]
    lg["replay_ratio"] = [pm.replay_ratio[o] for o, b in PAIRS]
    save(lg.round(4), "synthetic_level_gain", index=False)
    print("\n=== level gain with time ratio to own base ===\n", lg.round(3).to_string(index=False))

    # ================= figures =================
    xs = np.arange(4)
    fam = [("Bare learners", BARE), ("VFC-SMOTE variants", VFC), ("Other oversamplers", OTHER)]
    mk = {"OOB": "o", "UOB": "s", "CSMOTE": "o", "CSMOTE_HAT": "o"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), sharey=True)
    for ax, (title, ls) in zip(axes, fam):
        for l in ls:
            a = arr.loc[l, RHO].values; r = ref.loc[l, RHOD].values
            ax.plot(xs, a, color=col(l), lw=2, marker=mk.get(l, "o"), ms=5.5, mec="white", mew=1, label=lab(l))
            ax.plot(xs[1:], r, color=col(l), lw=1.6, ls=(0, (4, 2)), marker=mk.get(l, "o"), ms=4.5, mec="white", mew=1)
        ax.set_xticks(xs); ax.set_xticklabels(["0", "0.25", "1.0", "2.0"])
        ax.set_xlabel("delay-to-drift ratio ρ"); ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        ax.grid(True, axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        for k in ("top", "right"): ax.spines[k].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    axes[0].set_ylabel("G-mean (mean of 12 streams)"); axes[0].set_ylim(0.45, 0.95)
    fig.legend(handles=[Line2D([], [], color=INK2, lw=2, label="at arrival"),
                        Line2D([], [], color=INK2, lw=1.6, ls=(0, (4, 2)), label="after re-evaluation")],
               frameon=False, fontsize=8.5, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext in ("png", "pdf"): fig.savefig(FIG / f"synthetic_rq1_rq2_gmean.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # DiD forest
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    y = 0; yt, yl = [], []
    shade = {0.25: 0.45, 1.0: 0.7, 2.0: 1.0}
    for o, b in PAIRS[::-1]:
        for rho in RHOD[::-1]:
            r = did[(did.oversampler == o) & (did.rho == rho)].iloc[0]
            ax.plot([r.ci_lo, r.ci_hi], [y, y], color=col(o), lw=2, alpha=shade[rho], solid_capstyle="round")
            ax.plot(r.mean_DiD, y, "o", ms=6.5, color=col(o), alpha=shade[rho], mec="white", mew=1)
            ax.text(0.272, y, r.sig, va="center", fontsize=9, color=INK)
            ax.text(-0.118, y, f"ρ={rho:g}", va="center", fontsize=7.5, color=INK2)
            y += 1
        yt.append(y - 2); yl.append(f"{lab(o)}\nvs {lab(b)}"); y += 0.8
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(yt); ax.set_yticklabels(yl, color=INK, fontsize=8.5); ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.12, 0.29); ax.set_xlabel("DiD = ΔG(oversampler) − ΔG(base), mean and 95% CI over 12 streams")
    ax.set_title("Marginal contribution of oversampling under re-evaluation\n** Holm-adjusted p < 0.05,  * unadjusted p < 0.05",
                 loc="left", fontsize=9.5, fontweight="bold")
    ax.grid(True, axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for k in ("top", "right", "left"): ax.spines[k].set_visible(False)
    for ext in ("png", "pdf"): fig.savefig(FIG / f"synthetic_rq3_did.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Pareto: two cost axes
    pmx = pm.reset_index()
    OFF = [{"VFCSMOTE_HAT": (-7, 3, "right"), "VFCSMOTE_SWT": (7, -10, "left"), "CSMOTE": (-7, 4, "right"),
            "CSMOTE_HAT": (-7, -10, "right"), "ARF": (7, -4, "left"), "SWT": (7, -11, "left"),
            "OzaBag": (7, -10, "left")},
           {"UOB": (-6, 5, "right"), "OzaBag": (7, -11, "left"), "SWT": (0, 8, "center"),
            "CSMOTE_HAT": (0, -14, "center"), "CSMOTE": (0, -14, "center"), "VFCSMOTE_SWT": (0, 8, "center"),
            "ARF": (-7, 4, "right"), "VFCSMOTE_KNN": (0, -14, "center")}]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    for ax, off, (cx, flag, xl, logx) in zip(axes, OFF, [("replay_ratio", "pareto_replays_all_rho", "replayed instances per stream instance", False),
                                               ("rel_cost", "pareto_cpu_all_rho", "CPU time per instance relative to the cheapest learner, NB = 1 (log scale)", True)]):
        fr = pmx[pmx[flag]].sort_values(cx)
        ax.step(fr[cx], fr.refined_gmean, where="post", color=INK2, lw=1, ls=(0, (3, 2)), zorder=1)
        for _, r in pmx.iterrows():
            on = r[flag]
            ax.scatter(r[cx], r.refined_gmean, s=70 if on else 42, color=col(r.learner),
                       marker="o" if r.learner in BARE else ("D" if r.learner.startswith("VFC") else "s"),
                       edgecolor=INK if on else "white", lw=1.2 if on else 1, zorder=3)
            dx, dy, ha = off.get(r.learner, (6, 4, "left"))
            ax.annotate(lab(r.learner), (r[cx], r.refined_gmean), xytext=(dx, dy), textcoords="offset points",
                        fontsize=7.5, ha=ha, color=INK if on else INK2)
        if logx: ax.set_xscale("log")
        else: ax.set_xscale("symlog", linthresh=1.0); ax.set_xticks([0, 1, 2, 5, 15]); ax.set_xticklabels(["0", "1", "2", "5", "15"])
        ax.set_xlabel(xl); ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        for k in ("top", "right"): ax.spines[k].set_visible(False)
    axes[0].set_ylabel("refined G-mean (mean over ρ > 0)")
    axes[0].set_title("Pareto front on replay count", loc="left", fontsize=10, fontweight="bold")
    axes[1].set_title("Pareto front on measured CPU time (relative)", loc="left", fontsize=10, fontweight="bold")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=INK2, label="bare learner"),
                        Line2D([], [], marker="D", ls="", color=INK2, label="VFC-SMOTE"),
                        Line2D([], [], marker="s", ls="", color=INK2, label="other oversampler"),
                        Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="not dominated (outlined)")],
               frameon=False, fontsize=8, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "pdf"): fig.savefig(FIG / f"synthetic_rq4_pareto.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("\nfigures ->", FIG, "\ntables  ->", TAB)
