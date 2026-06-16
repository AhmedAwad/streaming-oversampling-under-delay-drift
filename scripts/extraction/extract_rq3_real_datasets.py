#!/usr/bin/env python3
"""
extract_rq3.py
--------------
Extract per-cell DiD data from the real-data RQ3 (re-evaluation G-mean) report,
producing a flat CSV that is easy to audit before running any statistical test.

Input
-----
    real_reevaluation_gmean_report.txt
    -- specifically the Q2: DIFFERENCE-IN-DIFFERENCES section.

Output
------
    rq3_cells.csv
        Columns:
            oversampler  -- the oversampling method being tested
            base         -- the bare base-learner it is paired against
            dataset      -- one of {Covertype, CreditCard, Elec, Insects, KDDCup, PAKDD}
            delta        -- label delay as fraction of stream length (0.1, 0.5, 1.0)
            delta_over   -- Δ_G^oversampler (refined - arrival G-mean for the oversampler)
            delta_base   -- Δ_G^base (refined - arrival G-mean for the bare base)
            did          -- difference-in-differences = delta_over - delta_base
            eligible     -- 1 if delta_over > 0 else 0; eligibility for the pooled test

Each row corresponds to one (oversampler, base, dataset, delta) cell.
The CSV is the *complete* input for the analysis script; nothing is filtered here.
"""

import re
import csv
from pathlib import Path

# Repo-anchored paths (independent of where python is launched)
REPO_ROOT = Path(__file__).resolve().parents[2]
TABLES    = REPO_ROOT / "results" / "tables" / "real"

INPUT  = TABLES / "real_reevaluation_gmean_report.txt"
OUTPUT = TABLES / "rq3_cells.csv"

# Report structure inside Q2:
#   [OVER vs BASE]
#       ----------
#       <6 cell lines for delta_1>
#     δ=X%: DiD
#       n cells = 6 ...
#       median Δ = ...
#       Wilcoxon: ...
#       rank-biserial r = ...
#       <6 cell lines for delta_2>
#     δ=X%: DiD
#       ...
#       <6 cell lines for delta_3>
#     δ=X%: DiD
#       ...
#
# Cell lines look like:
#   "    Covertype: Δ_VFCSMOTE_NV=+0.1207  Δ_NV=+0.0583  DiD=+0.0624"
#
# Cells appear BEFORE the δ header that summarises them.

PAIR_RE  = re.compile(r"\[(\S+)\s+vs\s+(\S+)\]")
CELL_RE  = re.compile(
    r"^\s+(\w+):\s+Δ_\S+=([+\-][0-9.]+)\s+Δ_\S+=([+\-][0-9.]+)\s+DiD=([+\-][0-9.]+)\s*$"
)
DELTA_RE = re.compile(r"^\s+δ=([0-9.]+)%:\s+DiD\s*$")

def extract():
    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    src = INPUT.read_text(encoding="utf-8")
    # Bound the parse to the Q2 section so we don't accidentally pick up other Δ lines.
    q2_start = src.index("Q2: DIFFERENCE-IN-DIFFERENCES")
    q2_end   = src.index("VFCSMOTE PAPER FRAMING")
    q2 = src[q2_start:q2_end]

    rows = []
    current_pair = None
    buffer       = []   # cells accumulated since last δ header

    for line in q2.split("\n"):
        m = PAIR_RE.search(line)
        if m:
            if buffer:
                # Defensive: shouldn't happen with a well-formed report
                print(f"WARNING: discarding {len(buffer)} buffered cells at new pair {m.group(1,2)}")
            current_pair = (m.group(1), m.group(2))
            buffer = []
            continue

        m = CELL_RE.match(line)
        if m and current_pair is not None:
            ds      = m.group(1)
            d_over  = float(m.group(2))
            d_base  = float(m.group(3))
            did     = float(m.group(4))
            buffer.append((ds, d_over, d_base, did))
            continue

        m = DELTA_RE.match(line)
        if m and current_pair is not None:
            delta_val = float(m.group(1))
            over, base = current_pair
            for (ds, d_over, d_base, did) in buffer:
                rows.append({
                    "oversampler": over,
                    "base":        base,
                    "dataset":     ds,
                    "delta":       delta_val,
                    "delta_over":  d_over,
                    "delta_base":  d_base,
                    "did":         did,
                    "eligible":    int(d_over > 0),
                })
            buffer = []

    # Sanity checks
    n_pairs = len({(r["oversampler"], r["base"]) for r in rows})
    n_datasets = len({r["dataset"] for r in rows})
    n_deltas   = len({r["delta"] for r in rows})

    print(f"Pairs:    {n_pairs}        (expected 9)")
    print(f"Datasets: {n_datasets}     (expected 6)")
    print(f"Deltas:   {n_deltas}       (expected 3)")
    print(f"Rows:     {len(rows)}      (expected 9*6*3 = 162)")

    if len(rows) != 162:
        print("WARNING: row count mismatch -- inspect parser before proceeding")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows -> {OUTPUT}")

    # Per-pair eligibility preview (for quick audit)
    by_pair = {}
    for r in rows:
        k = (r["oversampler"], r["base"])
        by_pair.setdefault(k, {"total": 0, "eligible": 0})
        by_pair[k]["total"]    += 1
        by_pair[k]["eligible"] += r["eligible"]
    print("\nPer-pair eligibility preview:")
    for (o, b), v in sorted(by_pair.items()):
        print(f"  {o:>16s} vs {b:<8s}  total={v['total']:>2d}  eligible={v['eligible']:>2d}")

if __name__ == "__main__":
    extract()
