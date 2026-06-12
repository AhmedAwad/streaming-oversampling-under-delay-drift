"""
Oversampler vs Bare-Learner Analysis with Replay Overhead
==========================================================
Per oversampler, per δ%, per dataset: report which bare learners it beats on
refined G-mean, plus its replay overhead (n_replayed) from the matching
replayStats CSV.

This extends the "VFCSMOTE PAPER FRAMING" section of analyze_reevaluation_gmean_metrics.py
to ALL oversamplers (not just VFCSMOTE_*) and adds an overhead column, so that
we can identify oversamplers that match VFCSMOTE's bare-learner-beating behaviour
at lower processing cost.

Input parquet files (auto-discovered from --parquet-folder):
  Arrival:  P_y_x__cd__<dataset>__<learner>__delta_pct<value>.parquet
            columns: t_arrival, t_release, true_class, pred_class
  Refined:  P_y_x__cd__<dataset>__<learner>__delta_pct<value>__refined.parquet
            columns: instance_id, t_arrival, t_refinement,
                     arrival_pred, refined_pred, delta_t

Input replay-stats CSV files (auto-discovered from --replay-folder):
  P_y_x__cd__<dataset_with_underscores>__replayStats.csv
  columns: learner, delta_pct, n_replayed

  dataset name in the CSV filename uses underscores (e.g. seaG_1_9),
  whereas the parquet files use commas (e.g. seaG_1,9). The script
  normalises both for matching.

Output:
  Single text file at OUTPUT_FILE (set below).

Usage:
    python analyze_oversampler_vs_bare_overhead.py \
        --parquet-folder <path> \
        --replay-folder <path>
"""

import os
import re
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Output file. Change this to control where the report is written.
OUTPUT_FILE = "real_oversampler_vs_bare_overhead_report.txt"

ARRIVAL_PATTERN = re.compile(
    r"^(?P<dataset>.+?)__(?P<learner>.+?)__delta(?P<delta_pct>[^_]+)pct\.parquet$"
)
REFINED_SUFFIX = "__refined.parquet"

REPLAY_PATTERN = re.compile(
    r"^(?P<dataset>.+?)__(?P<learner>.+?)__delta(?P<delta_pct>[^_]+)pct__replayStats\.csv$"
)

# Oversamplers: methods with replay/synthesis overhead.
OVERSAMPLERS = [
    "CSMOTE", "RB", "OOB", "UOB",
    "VFCSMOTE_ARF", "VFCSMOTE_HAT", "VFCSMOTE_KNN",
    "VFCSMOTE_NV", "VFCSMOTE_SWT",
]

# Bare-learner reference set (the methods the oversampler must beat).
# OzaBag is included as it is an ensemble without resampling.
BARE_LEARNERS = ["ARF", "HAT", "KNN", "NV", "SWT", "OzaBag"]

# Primary metric for the comparison.
PRIMARY_METRIC = "Gmean"

# Only report on these δ% values
REAL_ALLOWED_DELAYS = {"0p1", "0p5", "1p0"}

def delta_pct_to_float(delta_pct_str):
    """Convert filename delta_pct encoding ('0p25', '1p0', '2p0') to float."""
    return float(delta_pct_str.replace("p", "."))


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

def discover_parquet_pairs(folder):
    """Find (arrival, refined) Parquet pairs in a folder."""
    pairs = []
    for fname in sorted(os.listdir(folder)):
        if not fname.endswith(".parquet"):
            continue
        if fname.endswith(REFINED_SUFFIX):
            continue
        m = ARRIVAL_PATTERN.match(fname)
        if m is None:
            continue
        delta_pct = m.group("delta_pct")
        if delta_pct not in REAL_ALLOWED_DELAYS:
            continue
        base = fname[:-len(".parquet")]
        refined_fname = base + REFINED_SUFFIX
        refined_path = os.path.join(folder, refined_fname)
        if not os.path.exists(refined_path):
            print(f"  [WARN] No refined file for {fname} — skipping")
            continue
        pairs.append({
            "arrival_path": os.path.join(folder, fname),
            "refined_path": refined_path,
            "dataset":  m.group("dataset"),
            "learner": m.group("learner"),
            "delta_pct":     m.group("delta_pct"),
        })
    return pairs


def delta_pct_to_key(value):
    """
    Convert delay encodings to filename-style keys.

    Real replay CSVs encode:
      0.001 -> 0p1
      0.005 -> 0p5
      0.01  -> 1p0

    Real filenames encode:
      delta0p1pct
      delta0p5pct
      delta1p0pct
    """
    s = str(value).strip()
    s = s.replace("delta", "").replace("pct", "").replace("%", "")

    if "p" in s:
        return s

    f = float(s)

    # replay CSV stores fractions of stream size, not percent labels
    if np.isclose(f, 0.001):
        return "0p1"
    if np.isclose(f, 0.005):
        return "0p5"
    if np.isclose(f, 0.01):
        return "1p0"
    if np.isclose(f, 0.0):
        return "0p0"

    # fallback
    return f"{f:.3f}".rstrip("0").rstrip(".").replace(".", "p")


def discover_replay_stats(folder):
    """
    Load real replayStats CSVs.

    Real format:
      <dataset>__<learner>__delta<delay>pct__replayStats.csv

    Columns:
      learner, delta_pct, n_replayed

    Returns:
      {(dataset, learner, delta_key): n_replayed}
    """
    by_cell = {}

    if not folder or not os.path.isdir(folder):
        print(f"  [WARN] Replay folder not found: {folder}")
        return by_cell

    csv_files = sorted(fname for fname in os.listdir(folder) if fname.endswith(".csv"))
    print(f"  Found {len(csv_files)} CSV file(s) in replay folder.")

    skipped_extra_delay = 0
    skipped_bad_name = 0

    for fname in csv_files:
        m = REPLAY_PATTERN.match(fname)
        if m is None:
            skipped_bad_name += 1
            continue

        dataset = m.group("dataset")
        learner_from_name = m.group("learner")
        delta_key_from_name = m.group("delta_pct")

        if delta_key_from_name not in REAL_ALLOWED_DELAYS:
            skipped_extra_delay += 1
            continue

        path = os.path.join(folder, fname)

        try:
            df = pd.read_csv(path)
        except Exception as e:
            print(f"  [WARN] Could not read {fname}: {e}")
            continue

        if df.empty:
            print(f"  [WARN] Empty replayStats file: {fname}")
            continue

        required = {"learner", "delta_pct", "n_replayed"}
        missing = required - set(df.columns)
        if missing:
            print(f"  [WARN] Missing columns {missing} in {fname}")
            continue

        row = df.iloc[0]

        learner = str(row["learner"])
        delta_key_from_csv = delta_pct_to_key(row["delta_pct"])

        if learner != learner_from_name:
            print(
                f"  [WARN] Learner mismatch in {fname}: "
                f"filename={learner_from_name}, csv={learner}"
            )

        if delta_key_from_csv != delta_key_from_name:
            print(
                f"  [WARN] Delta mismatch in {fname}: "
                f"filename={delta_key_from_name}, csv={delta_key_from_csv}"
            )

        n_replayed = int(row["n_replayed"])

        by_cell[(dataset, learner_from_name, delta_key_from_name)] = n_replayed

    print(f"  Skipped extra delta0p0 replayStats files: {skipped_extra_delay}")
    if skipped_bad_name:
        print(f"  [WARN] Skipped files with unexpected names: {skipped_bad_name}")

    return by_cell


def lookup_n_replayed(replay_by_cell, dataset, learner, delta_pct_str):
    """
    Look up n_replayed for:
      dataset × learner × delta_pct
    """
    delta_key = delta_pct_to_key(delta_pct_str)
    return replay_by_cell.get((dataset, learner, delta_key))


# ---------------------------------------------------------------------------
# Metrics (reused from analyze_reevaluation_gmean_metrics.py)
# ---------------------------------------------------------------------------

def per_class_recall(y_true, y_pred, cls):
    mask = (y_true == cls)
    n_class = int(mask.sum())
    if n_class == 0:
        return np.nan
    return float(((y_pred == cls) & mask).sum() / n_class)


def gmean(y_true, y_pred):
    r0 = per_class_recall(y_true, y_pred, 0)
    r1 = per_class_recall(y_true, y_pred, 1)
    if np.isnan(r0) or np.isnan(r1):
        return np.nan
    return float(np.sqrt(max(r0, 0.0) * max(r1, 0.0)))


def load_and_dedupe(arrival_path, refined_path):
    """Load arrival + refined Parquet, keep latest refinement per instance."""
    arr = pd.read_parquet(arrival_path)
    ref = pd.read_parquet(refined_path)

    if arr["t_arrival"].duplicated().any():
        raise ValueError(f"t_arrival not unique in {arrival_path}")

    ref = (ref.sort_values(["instance_id", "t_refinement"])
              .groupby("instance_id", as_index=False)
              .last())

    merged = ref.merge(
        arr[["t_arrival", "true_class"]],
        on="t_arrival",
        how="left",
    )
    if merged["true_class"].isna().any():
        merged = merged.dropna(subset=["true_class"])

    for col in ("true_class", "arrival_pred", "refined_pred"):
        merged[col] = merged[col].astype("int64")

    return merged


def refined_gmean_for_cell(merged):
    y_true = merged["true_class"].to_numpy()
    y_ref = merged["refined_pred"].to_numpy()
    return gmean(y_true, y_ref)


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def build_report(parquet_folder, replay_folder):
    print(f"Discovering Parquet pairs in: {parquet_folder}")
    pairs = discover_parquet_pairs(parquet_folder)
    if not pairs:
        return "No parquet pairs found."

    print(f"Found {len(pairs)} pair(s). Loading replay stats...")
    replay_by_dataset = discover_replay_stats(replay_folder)
    print(f"Loaded replay stats for {len(replay_by_dataset)} dataset/learner/delay cell(s).")

    # Compute refined Gmean per cell
    print("Computing refined Gmean per cell...")
    by_cell = {}  # (learner, delta_pct, dataset) -> refined Gmean
    for p in pairs:
        try:
            merged = load_and_dedupe(p["arrival_path"], p["refined_path"])
            g = refined_gmean_for_cell(merged)
            by_cell[(p["learner"], p["delta_pct"], p["dataset"])] = g
        except Exception as e:
            print(f"  [ERROR] {p['dataset']} | {p['learner']} | delta_pct={p['delta_pct']}: {e}")

    # All δ% values present in the data
    delta_pcts = sorted({p["delta_pct"] for p in pairs}, key=delta_pct_to_float)
    learners_present = {p["learner"] for p in pairs}

    bare_present = [b for b in BARE_LEARNERS if b in learners_present]
    if not bare_present:
        return "No bare learners found in data."

    oversamplers_present = [o for o in OVERSAMPLERS if o in learners_present]
    if not oversamplers_present:
        return "No oversamplers found in data."

    lines = [
        "=" * 110,
        "OVERSAMPLER vs BARE-LEARNER COMPARISON WITH REPLAY OVERHEAD",
        f"Primary metric: refined {PRIMARY_METRIC}",
        f"Bare-learner reference set: {bare_present}",
        f"Oversamplers analysed:      {oversamplers_present}",
        f"Parquet folder: {parquet_folder}",
        f"Replay folder:  {replay_folder}",
        "=" * 110,
        "",
        "Format: per oversampler, per δ%, per dataset:",
        "  beats [<bare>(+Δ), ...]   |  n_replayed=N",
        "  (Δ = refined_Gmean(oversampler) − refined_Gmean(bare))",
        "  n_replayed is the cumulative replay/synthetic count for that (dataset, learner, δ%).",
        "  n_replayed=N/A means no replay-stats entry was found for that cell.",
        "",
    ]

    for oversampler in oversamplers_present:
        lines.append("")
        lines.append(f"[{oversampler}]")
        lines.append("-" * 80)

        for delta_pct in delta_pcts:
            datasets_with_overs = sorted({
                s for (l, r, s) in by_cell
                if l == oversampler and r == delta_pct
            })
            if not datasets_with_overs:
                lines.append(f"  δ%={delta_pct}: no data")
                continue

            for s in datasets_with_overs:
                over_val = by_cell.get((oversampler, delta_pct, s), np.nan)
                if np.isnan(over_val):
                    continue

                # Compare against each bare learner present for this (delta_pct, dataset)
                bases_beaten = []
                bases_compared = []
                for base in bare_present:
                    base_val = by_cell.get((base, delta_pct, s), np.nan)
                    if np.isnan(base_val):
                        continue
                    bases_compared.append(base)
                    if over_val > base_val:
                        bases_beaten.append(f"{base} ({over_val - base_val:+.4f})")

                # Lookup overhead
                n_rep = lookup_n_replayed(replay_by_dataset, s, oversampler, delta_pct)
                overhead_str = f"n_replayed={n_rep}" if n_rep is not None else "n_replayed=N/A"

                if not bases_compared:
                    lines.append(
                        f"  δ%={delta_pct}  {s}: no bare-base reference  |  {overhead_str}"
                    )
                    continue
                if bases_beaten:
                    lines.append(
                        f"  δ%={delta_pct}  {s}: beats {bases_beaten}  |  {overhead_str}"
                    )
                else:
                    deficits = [
                        f"{b} ({over_val - by_cell[(b, delta_pct, s)]:+.4f})"
                        for b in bases_compared
                    ]
                    lines.append(
                        f"  δ%={delta_pct}  {s}: beats none — deficits {deficits}  |  {overhead_str}"
                    )

    lines.append("")
    lines.append("=" * 110)
    lines.append("INTERPRETATION NOTES")
    lines.append("=" * 110)
    lines.append("""
  * "Beats" means strictly greater refined Gmean than the bare learner on
    the same dataset × δ% cell. Δ values in parentheses are the margin.
  * n_replayed is read directly from the replayStats CSVs; the value is the
    cumulative count of replayed / synthesised instances reported by the
    learner over the run. Lower is better (less overhead).
  * Use this section to find oversamplers that match the bare-learner-
    beating behaviour of OOB / VFCSMOTE at a lower processing cost.
  * datasets use the parquet naming convention (commas, e.g. seaG_1,9);
    replayStats CSV filenames use underscores (e.g. seaG_1_9). The script
    normalises both for matching.
""")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Oversampler vs bare-learner refined-Gmean comparison with replay overhead."
    )
    parser.add_argument("--parquet-folder", required=True,
                        help="Folder containing arrival and __refined Parquet files")
    parser.add_argument("--replay-folder", required=True,
                        help="Folder containing P_y_x__cd__<dataset>__replayStats.csv files")
    args = parser.parse_args()

    if not os.path.isdir(args.parquet_folder):
        print(f"Error: {args.parquet_folder} is not a directory.")
        return 1

    report = build_report(args.parquet_folder, args.replay_folder)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Report written to: {OUTPUT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
