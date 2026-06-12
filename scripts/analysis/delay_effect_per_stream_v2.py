"""
delay_effect_per_stream_v2.py

One figure per (stream/dataset x metric). X-axis = delay setting (rho for
synthetic, delta for real); Y-axis = metric value; one line per learner.
No figure titles. Each figure saved to its own file.

v2 additions:
    - Alongside the figures, a long-format CSV is written to OUTPUT_DIR with
      one row per (entity, learner, delay) cell and one column per metric.
      Filename: "{TRACK}-{METRIC_SOURCE}-values.csv".
    - Same in-memory pass; no extra I/O on the parquet files.

Run once per track: set TRACK = "synthetic" or "real" below.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ── Configuration ─────────────────────────────────────────────────────────────

TRACK         = "real"          # "synthetic" or "real"
METRIC_SOURCE = "delta"        # "arrival" | "refined" | "delta" (refined - arrival)
OUTPUT_DIR    = Path("delay_effect_figs")

# Learners to plot. Default = the 9 oversamplers ("all oversampling methods").
# Uncomment the bare learners if you want them as baselines.
LEARNERS = [
    "CSMOTE", "RB", "OOB", "UOB",
    "VFCSMOTE_ARF", "VFCSMOTE_HAT", "VFCSMOTE_KNN", "VFCSMOTE_NV", "VFCSMOTE_SWT",
    # "ARF", "HAT", "KNN", "NV", "OzaBag", "SWT",
]

METRICS = ["gmean", "r0", "r1", "f1_0", "f1_1", "accuracy"]

# ── Track-specific settings ───────────────────────────────────────────────────
# !! VERIFY the synthetic naming/paths against your actual files. The real
#    naming is taken directly from the Java runner and should be correct.

if TRACK == "synthetic":
    DATA_DIR = Path("C:/Users/Ahmed Awad/OneDrive/Work/BUiD/Research/ECHO/Label delay study/results_all_rhos_parquet")   # <-- set to your synthetic dir
    # DATA_DIR = Path("C:\Users\Ahmed Awad\OneDrive\Work/BUiD/Research/ECHO/Label delay study/results_real_all_datasets_parquet")
    ENTITIES = ["P_y_x__cd__sea_1,9", "P_y_x__cd__sea_2,8", "P_y_x__cd__sea_3,7", 
                "P_y_x__cd__seaG_1,9", "P_y_x__cd__seaG_2,8", "P_y_x__cd__seaG_3,7"]
    # delay values as (label_for_axis, tag_used_in_filename)
    DELAYS = [("0", "rho0p0"), ("0.25", "rho0p25"), ("1.0", "rho1p0"), ("2.0", "rho2p0")]
    XLABEL = r"$\rho$"
elif TRACK == "real":
    DATA_DIR = Path("C:/Users/Ahmed Awad/OneDrive/Work/BUiD/Research/ECHO/Label delay study/results_real_all_datasets_parquet")
    ENTITIES = ["Elec", "KDDCup", "PAKDD", "Covertype", "Insects", "CreditCard"]
    # tags match Java runner: deltaTag = ("delta" + delayPct*100 + "pct").replace(".","p")
    DELAYS = [("0", "delta0p0pct"), ("0.1%", "delta0p1pct"),
              ("0.5%", "delta0p5pct"), ("1.0%", "delta1p0pct")]
    XLABEL = r"$\delta$"
else:
    raise ValueError("TRACK must be 'synthetic' or 'real'")

# ── Path builders ─────────────────────────────────────────────────────────────

def arrival_path(entity: str, learner: str, tag: str) -> Path:
    """Arrival-only file: columns t_arrival, t_release, true_class, pred_class."""
    return DATA_DIR / f"{entity}__{learner}__{tag}.parquet"

def refined_path(entity: str, learner: str, tag: str) -> Path:
    """Refined file: instance_id, t_arrival, t_refinement, arrival_pred, refined_pred, delta_t."""
    return DATA_DIR / f"{entity}__{learner}__{tag}__refined.parquet"

# ── Loaders ───────────────────────────────────────────────────────────────────

def _read(path: Path, columns=None) -> pd.DataFrame:
    """Read parquet or csv based on extension; try the sibling extension if missing."""
    if path.exists():
        return (pd.read_parquet(path, columns=columns) if path.suffix == ".parquet"
                else pd.read_csv(path, usecols=columns))
    alt = path.with_suffix(".csv" if path.suffix == ".parquet" else ".parquet")
    if alt.exists():
        return (pd.read_parquet(alt, columns=columns) if alt.suffix == ".parquet"
                else pd.read_csv(alt, usecols=columns))
    raise FileNotFoundError(path)

def load_true_pred(entity: str, learner: str, tag: str, source: str):
    """
    Return (y_true, y_pred) for a single source.
      "arrival" -> arrival-only file's pred_class vs true_class
      "refined" -> refined file's refined_pred joined to arrival file's true_class
                   (at delay=0, the refined file may not exist; fall back to arrival)
    "delta" is NOT handled here — it is computed in metrics_for_cell by differencing
    the arrival and refined metric dicts.
    """
    if source == "arrival":
        df = _read(arrival_path(entity, learner, tag), columns=["true_class", "pred_class"])
        return df["true_class"].to_numpy(), df["pred_class"].to_numpy()

    # source == "refined"
    rpath = refined_path(entity, learner, tag)
    if not rpath.exists() and not rpath.with_suffix(".csv").exists():
        # No refinement at this delay (e.g. delay=0): arrival == refined by convention.
        df = _read(arrival_path(entity, learner, tag), columns=["true_class", "pred_class"])
        return df["true_class"].to_numpy(), df["pred_class"].to_numpy()

    refined = _read(rpath, columns=["t_arrival", "refined_pred"])
    arrival = _read(arrival_path(entity, learner, tag), columns=["t_arrival", "true_class"])
    merged  = refined.merge(arrival, on="t_arrival", how="inner")
    return merged["true_class"].to_numpy(), merged["refined_pred"].to_numpy()


def metrics_for_cell(entity: str, learner: str, tag: str, source: str) -> dict:
    """
    Compute the metric dict for one (entity, learner, delay) cell.
      arrival / refined -> metrics on that source's predictions.
      delta             -> refined metrics minus arrival metrics, per metric key.
                           At delay=0 (no refined file) delta is 0 by construction,
                           since refined == arrival there.
    Restriction for delta: arrival metrics are recomputed on the SAME refinable
    subset as refined (joined on t_arrival), so the difference is apples-to-apples.
    """
    if source in ("arrival", "refined"):
        yt, yp = load_true_pred(entity, learner, tag, source)
        return compute_metrics(yt, yp)

    # source == "delta": refined - arrival on the shared refinable subset
    rpath = refined_path(entity, learner, tag)
    if not rpath.exists() and not rpath.with_suffix(".csv").exists():
        # No delay -> arrival == refined -> delta is exactly zero for every metric.
        return {m: 0.0 for m in METRICS}

    refined = _read(rpath, columns=["t_arrival", "arrival_pred", "refined_pred"])
    arrival = _read(arrival_path(entity, learner, tag), columns=["t_arrival", "true_class"])
    merged  = refined.merge(arrival, on="t_arrival", how="inner")

    yt = merged["true_class"].to_numpy()
    m_arrival = compute_metrics(yt, merged["arrival_pred"].to_numpy())
    m_refined = compute_metrics(yt, merged["refined_pred"].to_numpy())
    return {m: m_refined[m] - m_arrival[m] for m in METRICS}

# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Binary {0,1} metrics. Division-by-zero -> 0.0."""
    tp1 = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn1 = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn0 = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp0 = int(np.sum((y_true == 0) & (y_pred == 1)))

    def safe(n, d):
        return n / d if d else 0.0

    r1 = safe(tp1, tp1 + fn1)            # recall class 1 (minority)
    r0 = safe(tn0, tn0 + fp0)            # recall class 0 (majority)
    p1 = safe(tp1, tp1 + fp0)            # precision class 1
    p0 = safe(tn0, tn0 + fn1)            # precision class 0
    f1_1 = safe(2 * p1 * r1, p1 + r1)
    f1_0 = safe(2 * p0 * r0, p0 + r0)
    acc  = safe(tp1 + tn0, tp1 + fn1 + tn0 + fp0)
    return {
        "gmean":    float(np.sqrt(r0 * r1)),
        "r0":       r0,
        "r1":       r1,
        "f1_0":     f1_0,
        "f1_1":     f1_1,
        "accuracy": acc,
    }

METRIC_YLABEL = {
    "gmean": "G-mean", "r0": "R0", "r1": "R1",
    "f1_0": "F1 (class 0)", "f1_1": "F1 (class 1)", "accuracy": "Accuracy",
}

# ── Plotting ──────────────────────────────────────────────────────────────────

def clean_name(s: str) -> str:
    """LaTeX-safe filename fragment: drop the verbose prefix, turn commas and
    underscores into hyphens so \\includegraphics needs no catcode tricks."""
    return s.replace("P_y_x__cd__", "").replace(",", "-").replace("_", "-")


def main() -> None:
    import shutil
    shutil.rmtree(OUTPUT_DIR, ignore_errors=True)   # no stale files survive
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    x_pos        = list(range(len(DELAYS)))
    x_labels     = [lbl for lbl, _ in DELAYS]
    delay_tags   = [tag for _, tag in DELAYS]

    # collect long-format rows for the dump CSV, in addition to plotting
    csv_rows: list[dict] = []

    # cache metric values: results[entity][learner][metric] = [v per delay]
    for entity in ENTITIES:
        # collect all metric series for this entity, all learners, all delays
        series = {lr: {m: [] for m in METRICS} for lr in LEARNERS}
        for lr in LEARNERS:
            for tag_idx, tag in enumerate(delay_tags):
                try:
                    mvals = metrics_for_cell(entity, lr, tag, METRIC_SOURCE)
                except FileNotFoundError as e:
                    print(f"[WARN] missing {entity} {lr} {tag}: {e}")
                    mvals = {m: np.nan for m in METRICS}
                for m in METRICS:
                    series[lr][m].append(mvals[m])

                # record one row per (entity, learner, delay) for the CSV
                row = {
                    "entity":        entity,
                    "entity_clean":  clean_name(entity),
                    "learner":       lr,
                    "delay_label":   x_labels[tag_idx],
                    "delay_tag":     tag,
                    "metric_source": METRIC_SOURCE,
                }
                row.update(mvals)
                csv_rows.append(row)

        # one figure per (entity x metric)
        for metric in METRICS:
            fig, ax = plt.subplots(figsize=(6, 4))
            for lr in LEARNERS:
                ax.plot(x_pos, series[lr][metric], marker="o", linewidth=1.5,
                        markersize=5, label=lr)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(x_labels)
            ax.set_xlabel(XLABEL)

            if METRIC_SOURCE == "delta":
                ax.set_ylabel(r"$\Delta$ " + METRIC_YLABEL[metric] + " (refined $-$ arrival)")
                ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
                # symmetric limits around 0, driven by the data spread
                vals = [v for lr in LEARNERS for v in series[lr][metric]
                        if v is not None and not np.isnan(v)]
                lim = max(0.05, max(abs(v) for v in vals)) * 1.1 if vals else 0.1
                ax.set_ylim(-lim, lim)
            else:
                ax.set_ylabel(METRIC_YLABEL[metric])
                ax.set_ylim(0, 1)

            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7, ncol=2, loc="best")
            # NO title (per spec)
            fig.tight_layout()
            out = OUTPUT_DIR / f"{TRACK}-{clean_name(entity)}-{metric}-{METRIC_SOURCE}.png"
            fig.savefig(out, dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"wrote {out}")

    # ── dump the long-format CSV ──────────────────────────────────────────────
    csv_path = OUTPUT_DIR / f"{TRACK}-{METRIC_SOURCE}-values.csv"
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)
    print(f"wrote {csv_path}  ({len(csv_rows)} rows)")


if __name__ == "__main__":
    main()
