"""
per_dataset_pareto.py

Per-dataset Pareto-front analysis for the real-data re-evaluation study.

Schemas (recovered from the Java runners):
    Arrival parquet — {dataset}__{learner}__delta{X}p{Y}pct.parquet
        columns: t_arrival, t_release, true_class, pred_class
    Refined parquet — {dataset}__{learner}__delta{X}p{Y}pct__refined.parquet
        columns: instance_id, t_arrival, t_refinement, arrival_pred, refined_pred, delta_t
    Replay stats   — {dataset}__{learner}__delta{X}p{Y}pct__replayStats.csv
        columns: learner, delta_pct, n_replayed   (single row per file)

Computing refined G-mean requires joining the refined parquet (predictions)
with the arrival parquet (ground truth) on t_arrival, because the refined
parquet does not carry true_class.
"""

from pathlib import Path
import numpy as np
import pandas as pd

# ── Configuration ─────────────────────────────────────────────────────────────

# Repo-anchored paths (independent of where python is launched)
REPO_ROOT   = Path(__file__).resolve().parents[2]
RESULTS     = REPO_ROOT / "results"

PARQUET_DIR = RESULTS / "parquet" / "results_real_all_datasets_parquet"
REPLAY_DIR  = RESULTS / "parquet" / "results_replay_stats_real"
OUTPUT_TXT  = RESULTS / "tables" / "real" / "per_dataset_pareto.txt"
OUTPUT_CSV  = RESULTS / "tables" / "real" / "per_dataset_pareto.csv"

DATASETS = ["Elec", "KDDCup", "PAKDD", "Covertype", "Insects", "CreditCard"]
LEARNERS = [
    "ARF", "CSMOTE", "HAT", "KNN", "NV", "OOB", "OzaBag", "RB", "SWT", "UOB",
    "VFCSMOTE_ARF", "VFCSMOTE_HAT", "VFCSMOTE_KNN", "VFCSMOTE_NV", "VFCSMOTE_SWT",
]
DELTAS = [0.1, 0.5, 1.0]   # percent of stream size

# ── G-mean from joined arrival + refined ──────────────────────────────────────

def compute_refined_gmean(arrival_path: Path, refined_path: Path) -> float:
    """
    Inner-join refined to arrival on t_arrival, then G-mean = sqrt(R0 * R1)
    using arrival.true_class as ground truth and refined.refined_pred as
    prediction. Restricted to the refinable subset (instances that have
    a refined row), which matches the convention used elsewhere.
    """
    arrival = pd.read_parquet(arrival_path, columns=["t_arrival", "true_class"])
    refined = pd.read_parquet(refined_path, columns=["t_arrival", "refined_pred"])

    merged = refined.merge(arrival, on="t_arrival", how="inner")
    if merged.empty:
        return 0.0

    y_true = merged["true_class"].to_numpy()
    y_pred = merged["refined_pred"].to_numpy()

    mask0 = y_true == 0
    mask1 = y_true == 1
    R0 = (y_pred[mask0] == 0).mean() if mask0.any() else 0.0
    R1 = (y_pred[mask1] == 1).mean() if mask1.any() else 0.0
    return float(np.sqrt(R0 * R1))

# ── Replay-stats loader (180-file unconsolidated layout) ──────────────────────

def parse_delta_tag(tag: str) -> float:
    """'delta0p1pct' -> 0.001 (fraction of stream).  'delta1p0pct' -> 0.01."""
    s = tag.replace("delta", "").replace("pct", "").replace("p", ".")
    return float(s) / 100.0

def load_replay_stats(replay_dir: Path) -> dict[tuple[str, str, float], float]:
    """
    Walk replay_dir for *__replayStats.csv files and build a lookup keyed
    by (dataset, learner, delta_fraction). Each file is single-row with
    columns: learner, delta_pct, n_replayed.
    """
    lookup: dict[tuple[str, str, float], float] = {}
    for path in replay_dir.glob("*__replayStats.csv"):
        parts = path.stem.split("__")   # stem = filename without .csv
        # Expected: [dataset, learner, deltaTag, 'replayStats']
        if len(parts) != 4:
            print(f"[WARN] unexpected filename, skipping: {path.name}")
            continue
        dataset, learner, delta_tag, _ = parts
        try:
            delta_frac = parse_delta_tag(delta_tag)
        except ValueError:
            print(f"[WARN] cannot parse delta from {delta_tag} in {path.name}")
            continue
        df = pd.read_csv(path)
        if df.empty:
            continue
        lookup[(dataset, learner, delta_frac)] = float(df.iloc[0]["n_replayed"])
    return lookup

# ── Pareto computation ────────────────────────────────────────────────────────

def pareto_mask(costs: np.ndarray, benefits: np.ndarray) -> np.ndarray:
    """
    Pareto-optimal: no other point j satisfies cost_j <= cost_i AND
    benefit_j >= benefit_i, with at least one strict.
    Costs minimised, benefits maximised.
    """
    n = len(costs)
    optimal = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if costs[j] <= costs[i] and benefits[j] >= benefits[i] and (
                costs[j] < costs[i] or benefits[j] > benefits[i]
            ):
                optimal[i] = False
                break
    return optimal

# ── File-name helpers ─────────────────────────────────────────────────────────

def delta_tag(delta_pct: float) -> str:
    """0.1 -> 'delta0p1pct';  1.0 -> 'delta1p0pct' (matches Java runner)."""
    return f"delta{delta_pct}pct".replace(".", "p")

# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:

    # Replay stats
    print(f"Loading replay stats from: {REPLAY_DIR}")
    replay_lookup = load_replay_stats(REPLAY_DIR)
    print(f"  {len(replay_lookup)} replay records loaded.")

    # G-mean per cell — join arrival + refined parquets
    rows: list[dict] = []
    for ds in DATASETS:
        for delta in DELTAS:
            tag = delta_tag(delta)
            for learner in LEARNERS:
                arrival_path = PARQUET_DIR / f"{ds}__{learner}__{tag}.parquet"
                refined_path = PARQUET_DIR / f"{ds}__{learner}__{tag}__refined.parquet"
                if not arrival_path.exists():
                    print(f"[WARN] missing arrival: {arrival_path.name}")
                    continue
                if not refined_path.exists():
                    print(f"[WARN] missing refined: {refined_path.name}")
                    continue
                try:
                    g = compute_refined_gmean(arrival_path, refined_path)
                except Exception as e:
                    print(f"[ERROR] {refined_path.name}: {e}")
                    continue
                n_rep = replay_lookup.get((ds, learner, delta / 100.0), 0.0)
                rows.append({
                    "dataset":    ds,
                    "delta":      delta,
                    "learner":    learner,
                    "n_replayed": n_rep,
                    "gmean":      g,
                })

    results = pd.DataFrame(rows)
    if results.empty:
        print("No data loaded. Check paths and schemas.")
        return

    # Pareto-optimal flag per (dataset, delta)
    results["pareto"] = False
    for (ds, d), sub in results.groupby(["dataset", "delta"]):
        idx = sub.index
        optimal = pareto_mask(
            sub["n_replayed"].to_numpy(), sub["gmean"].to_numpy()
        )
        results.loc[idx, "pareto"] = optimal

    # ── Formatted text report ────────────────────────────────────────────────
    out: list[str] = []
    out.append("=" * 100)
    out.append("PER-DATASET PARETO-OPTIMALITY FLAGS")
    out.append("=" * 100)
    out.append("Dominance: lower-equal n_replayed AND higher-equal refined G-mean,"
               " with at least one strict.")
    out.append("")

    for ds in DATASETS:
        ds_block = results[results["dataset"] == ds]
        if ds_block.empty:
            continue
        out.append(f"\n{'─' * 60}")
        out.append(f"  Dataset: {ds}")
        out.append(f"{'─' * 60}")
        for delta in DELTAS:
            sub = ds_block[ds_block["delta"] == delta].sort_values("learner")
            if sub.empty:
                continue
            n_opt = int(sub["pareto"].sum())
            out.append(
                f"\n  delta={delta}%  (Pareto-optimal: {n_opt}/{len(sub)})"
            )
            out.append(
                f"    {'Learner':<16} {'n_replayed':>14} {'refined_Gmean':>15} {'Pareto':>7}"
            )
            out.append(f"    {'-' * 16} {'-' * 14} {'-' * 15} {'-' * 7}")
            for _, row in sub.iterrows():
                mark = "Y" if row["pareto"] else "N"
                out.append(
                    f"    {row['learner']:<16} "
                    f"{row['n_replayed']:>14.1f} "
                    f"{row['gmean']:>15.3f} "
                    f"{mark:>7}"
                )

    # Pareto-optimal learner SET per dataset (union across deltas)
    out.append("\n\n" + "=" * 100)
    out.append("PARETO-OPTIMAL LEARNER SET PER DATASET")
    out.append("  (learners that are Pareto-optimal at any δ on that dataset)")
    out.append("=" * 100)
    for ds in DATASETS:
        ds_block = results[(results["dataset"] == ds) & (results["pareto"])]
        if ds_block.empty:
            continue
        optimal_set = sorted(ds_block["learner"].unique())
        out.append(f"\n  {ds:<12}: {optimal_set}")

    # NV-coverage diagnostic
    out.append("\n\n" + "=" * 100)
    out.append("DIAGNOSTIC: Bare-learner Pareto coverage")
    out.append("  Counts (dataset × delta) cells where each bare learner is Pareto-optimal.")
    out.append("  If NV dominates ALL 18 cells, drift sparsity is NOT the driver.")
    out.append("  If NV fails on dense-drift datasets (Elec), drift sparsity IS supported.")
    out.append("=" * 100)
    bare = ["ARF", "HAT", "KNN", "NV", "OzaBag", "SWT"]
    total = len(DATASETS) * len(DELTAS)
    for lr in bare:
        n_opt = int(((results["learner"] == lr) & (results["pareto"])).sum())
        out.append(f"  {lr:<10}: Pareto-optimal in {n_opt}/{total} cells")

    text = "\n".join(out)
    print(text)
    OUTPUT_TXT.write_text(text, encoding="utf-8")
    results.to_csv(OUTPUT_CSV, index=False)
    print(f"\nWrote: {OUTPUT_TXT}")
    print(f"Wrote: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()