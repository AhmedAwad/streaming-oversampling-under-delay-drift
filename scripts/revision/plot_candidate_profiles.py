"""Place candidate real datasets next to the six in use: minority share vs error-drift density."""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.environ.get("REVISION_ROOT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "revision_results")
C = os.path.join(R, "real_candidates")
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "results", "figures", "revision", "real_candidates_profile.png")
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

# existing six: error drift (V1 probe), prior drift (this revision), minority share / burstiness
ex = pd.read_csv(os.path.join(R, "real_error_drift", "drift_summary.csv")).set_index("dataset")
exp = pd.read_csv(os.path.join(R, "real_prior_drift", "prior_drift_summary.csv")).set_index("dataset")
exm = pd.DataFrame({"minority_pct": [42.45, 28.50, 19.69, 0.47, 0.17, 19.75], "zero_min_windows": [0, 0, 67, 84, 7, 0]},
                   index=["Elec", "Insects", "KDDCup", "Covertype", "CreditCard", "PAKDD"])
existing = ex[["n_instances", "drifts_per_1k"]].join(exp[["changes_per_1k", "gate_open_frac"]]).join(exm).assign(kind="in use")

ce = pd.read_csv(os.path.join(C, "profiles", "error", "drift_summary.csv")).set_index("dataset")
cp = pd.read_csv(os.path.join(C, "profiles", "prior", "prior_drift_summary.csv")).set_index("dataset")
prof = pd.read_csv(os.path.join(C, "cano_binary", "profile.csv"))
prof["dataset"] = prof.file.str.replace(".arff", "", regex=False)
prof = prof.set_index("dataset")
cand = ce[["n_instances", "drifts_per_1k"]].join(cp[["changes_per_1k", "gate_open_frac"]]).join(prof[["minority_pct", "zero_min_windows", "n_attr"]]).assign(kind="candidate")
allp = pd.concat([existing, cand])
allp.to_csv(os.path.join(C, "profiles", "combined_profile.csv"))
pd.set_option("display.width", 200)
print(allp.sort_values(["drifts_per_1k", "minority_pct"]).round(3).to_string())

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, ax = plt.subplots(figsize=(10.5, 6))
OFF = {"twitter": (7, 6), "amazon": (-7, 6), "nomao": (7, -11), "SPAM": (-7, 6), "Elec": (7, -11), "census": (-7, 6), "poker-lsn-1-2vsAll": (7, -11), "amazon-employee": (-7, 8), "coil2000": (-7, -12), "GMSC": (7, -12), "internet_ads": (-7, 8), "PAKDD": (7, -12), "hepatitis": (7, 6), "KDDCup": (7, -11)}
for kind, col, mk in (("in use", INK, "s"), ("candidate", "#2a78d6", "o")):
    d = allp[(allp.kind == kind) & (allp.index != "tripadvisor")]
    ax.scatter(d.minority_pct, d.drifts_per_1k, s=30 + 22 * np.log10(d.n_instances / 3000), color=col, marker=mk,
               edgecolor="white", lw=1.2, zorder=3, label=kind)
    for n, r in d.iterrows():
        ax.annotate(n + ("  (bursty)" if r.zero_min_windows >= 20 else ""), (r.minority_pct, r.drifts_per_1k),
                    xytext=OFF.get(n, (7, 4)), textcoords="offset points", fontsize=8, ha="right" if OFF.get(n, (7, 4))[0] < 0 else "left", color=INK if kind == "in use" else INK2)
ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=0.05)
ax.set_xticks([0.2, 0.5, 1, 2, 5, 10, 20, 50]); ax.set_xticklabels(["0.2", "0.5", "1", "2", "5", "10", "20", "50"])
ax.set_yticks([0, 0.05, 0.2, 0.5, 1, 2, 3]); ax.set_yticklabels(["0", "0.05", "0.2", "0.5", "1", "2", "3"])
ax.set_ylim(-0.02, 4.5)
ax.set_xlabel("minority-class share, % (log scale)")
ax.set_ylabel("error drifts per 1,000 instances (Hoeffding tree + ADWIN)")
ax.set_title("Real streams in use and candidates: imbalance versus drift density\nmarker size grows with stream length",
             loc="left", fontsize=10, fontweight="bold")
ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
for k in ("top", "right"): ax.spines[k].set_visible(False)
ax.legend(frameon=False, loc="upper left")
fig.savefig(OUT, dpi=170, bbox_inches="tight")
print("saved", os.path.abspath(OUT))
