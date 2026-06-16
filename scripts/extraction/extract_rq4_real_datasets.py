#!/usr/bin/env python3
"""
extract_rq4.py
--------------
Build the per-cell input for the real-data RQ4 (Pareto) analysis by joining:

  (a) refined G-mean per (dataset, learner, delta)
      -- from the PER-FILE SUMMARY block of real_reevaluation_gmean_report.txt
  (b) n_replayed per (oversampler, dataset, delta)
      -- from real_oversampler_vs_bare_overhead_report.txt
      -- bare learners (ARF, HAT, KNN, NV, SWT, OzaBag) have no entry in the
         overhead report and are assigned n_replayed = 0 by construction.

The output CSV is the complete auditable input for the Pareto analysis script;
no aggregation, filtering, or Pareto computation happens here.

Input
-----
    real_reevaluation_gmean_report.txt
    real_oversampler_vs_bare_overhead_report.txt

Output
------
    rq4_cells.csv
        Columns:
            dataset, learner, delta,
            arrival_gmean, refined_gmean,
            n_replayed,
            is_bare  (1 if learner has no overhead by construction, else 0)
"""

import re
import csv
from pathlib import Path

# Repo-anchored paths (independent of where python is launched)
REPO_ROOT      = Path(__file__).resolve().parents[2]
TABLES         = REPO_ROOT / "results" / "tables" / "real"

GMEAN_INPUT    = TABLES / "real_reevaluation_gmean_report.txt"
OVERHEAD_INPUT = TABLES / "real_oversampler_vs_bare_overhead_report.txt"
OUTPUT         = TABLES / "rq4_cells.csv"

DATASETS = ["Covertype", "CreditCard", "Elec", "Insects", "KDDCup", "PAKDD"]

BARE_LEARNERS = ["ARF", "HAT", "KNN", "NV", "SWT", "OzaBag"]
OVERSAMPLERS  = ["CSMOTE", "RB", "OOB", "UOB",
                 "VFCSMOTE_ARF", "VFCSMOTE_HAT", "VFCSMOTE_KNN",
                 "VFCSMOTE_NV", "VFCSMOTE_SWT"]
ALL_LEARNERS  = BARE_LEARNERS + OVERSAMPLERS

DELTAS = [0.1, 0.5, 1.0]

# Per-file summary row format (whitespace-separated):
#   Dataset Learner δ% n_ref acc R0 R1 F1_0 F1_1 Gmean(arrival→refined (+Δ))
# The G-mean column is the LAST "X.XXX→Y.YYY (+Z.ZZZ)" token on the line.
GMEAN_ROW_RE = re.compile(
    r"^\s*(?P<dataset>\w+)\s+(?P<learner>\w+)\s+"
    r"(?P<delta>\d+\.\d+)\s+\d+\s+"     # δ% and n_ref
    r".*?(?P<arr>\d+\.\d+)→(?P<ref>\d+\.\d+)\s*\([+\-]\d+\.\d+\)\s*$"
)

# Overhead report:
# Each oversampler is in a [NAME] section. Cell lines:
#   "  δ%=0p1  Covertype: beats [...]  |  n_replayed=48903"
OVERSAMPLER_HEADER_RE = re.compile(r"^\[(\S+)\]\s*$")
OVERHEAD_CELL_RE      = re.compile(
    r"^\s*δ%=(?P<delta>\dp\d)\s+(?P<dataset>\w+):\s+.*?n_replayed=(?P<n>\d+|N/A)"
)

def parse_gmean():
    """Parse the per-file summary table -> dict[(dataset, learner, delta)] = (arr, ref)."""
    if not GMEAN_INPUT.exists():
        raise FileNotFoundError(GMEAN_INPUT)

    src = GMEAN_INPUT.read_text(encoding="utf-8")
    # The per-file summary is sandwiched between its header and "Q1: WILCOXON"
    start = src.index("PER-FILE SUMMARY")
    end   = src.index("Q1: WILCOXON")
    block = src[start:end]

    data = {}
    for line in block.split("\n"):
        m = GMEAN_ROW_RE.match(line)
        if not m:
            continue
        ds      = m.group("dataset")
        learner = m.group("learner")
        delta   = float(m.group("delta"))
        arrival = float(m.group("arr"))
        refined = float(m.group("ref"))
        if ds not in DATASETS:
            continue
        if learner not in ALL_LEARNERS:
            continue
        data[(ds, learner, delta)] = (arrival, refined)
    return data

def parse_overhead():
    """Parse overhead report -> dict[(oversampler, dataset, delta)] = n_replayed (int or None)."""
    if not OVERHEAD_INPUT.exists():
        raise FileNotFoundError(OVERHEAD_INPUT)

    src = OVERHEAD_INPUT.read_text(encoding="utf-8")
    data = {}
    current_over = None
    for line in src.split("\n"):
        m = OVERSAMPLER_HEADER_RE.match(line)
        if m:
            name = m.group(1)
            current_over = name if name in OVERSAMPLERS else None
            continue
        if current_over is None:
            continue
        m = OVERHEAD_CELL_RE.match(line)
        if not m:
            continue
        delta_str = m.group("delta")          # e.g. "0p1"
        delta     = float(delta_str.replace("p", "."))
        ds        = m.group("dataset")
        n_str     = m.group("n")
        if ds not in DATASETS:
            continue
        n_replayed = int(n_str) if n_str != "N/A" else None
        data[(current_over, ds, delta)] = n_replayed
    return data

def main():
    gmean    = parse_gmean()
    overhead = parse_overhead()

    print(f"G-mean records parsed:    {len(gmean)}  (expected {len(DATASETS)*len(ALL_LEARNERS)*len(DELTAS)} = 270)")
    print(f"Overhead records parsed:  {len(overhead)}  (expected {len(DATASETS)*len(OVERSAMPLERS)*len(DELTAS)} = 162)")

    missing_gmean    = []
    missing_overhead = []

    rows = []
    for ds in DATASETS:
        for learner in ALL_LEARNERS:
            for delta in DELTAS:
                gm = gmean.get((ds, learner, delta))
                if gm is None:
                    missing_gmean.append((ds, learner, delta))
                    continue
                arrival, refined = gm

                if learner in BARE_LEARNERS:
                    n_replayed = 0
                    is_bare    = 1
                else:
                    n_replayed = overhead.get((learner, ds, delta))
                    is_bare    = 0
                    if n_replayed is None:
                        missing_overhead.append((learner, ds, delta))
                        continue

                rows.append({
                    "dataset":       ds,
                    "learner":       learner,
                    "delta":         delta,
                    "arrival_gmean": arrival,
                    "refined_gmean": refined,
                    "n_replayed":    n_replayed,
                    "is_bare":       is_bare,
                })

    if missing_gmean:
        print(f"\nWARNING: missing G-mean for {len(missing_gmean)} cells:")
        for x in missing_gmean[:10]:
            print(f"   {x}")
    if missing_overhead:
        print(f"\nWARNING: missing n_replayed for {len(missing_overhead)} cells:")
        for x in missing_overhead[:10]:
            print(f"   {x}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {len(rows)} rows -> {OUTPUT}")
    expected = len(DATASETS) * len(ALL_LEARNERS) * len(DELTAS)
    print(f"Expected {expected} rows (6 datasets × 15 learners × 3 deltas)")

    # Quick audit: show a few entries that are easy to spot-check against the report
    print("\nSpot-check samples (compare against the raw reports):")
    for sample in [("Covertype", "ARF", 0.1),
                   ("CreditCard", "VFCSMOTE_NV", 0.5),
                   ("PAKDD", "OOB", 1.0),
                   ("Elec", "VFCSMOTE_KNN", 0.5),
                   ("KDDCup", "RB", 0.1)]:
        match = next((r for r in rows if (r["dataset"], r["learner"], r["delta"]) == sample), None)
        if match:
            print(f"   {sample}: refined={match['refined_gmean']:.4f}, n_replayed={match['n_replayed']}")

if __name__ == "__main__":
    main()
