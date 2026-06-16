#!/usr/bin/env python3
"""
analyze_rq3.py
--------------
Run the per-pair pooled Wilcoxon signed-rank test on the eligible cells
extracted by extract_rq3.py.

Design
------
For each (oversampler, base) pair, pool all eligible (dataset, delta) cells
(eligibility = Δ_G^oversampler > 0 on that cell) and run a two-sided Wilcoxon
signed-rank test on the DiD values against H_0: median DiD = 0.

Input
-----
    rq3_cells.csv   (output of extract_rq3.py)

Output
------
    rq3_results.csv
        Columns:
            oversampler, base,
            n_eligible, n_pos, n_neg, n_zero,
            mean_did, median_did,
            W, p,
            significant_at_alpha_0p05
"""

import csv
import statistics
from pathlib import Path
from scipy.stats import wilcoxon

# Repo-anchored paths (independent of where python is launched)
REPO_ROOT = Path(__file__).resolve().parents[2]
TABLES    = REPO_ROOT / "results" / "tables" / "real"

INPUT  = TABLES / "rq3_cells.csv"
OUTPUT = TABLES / "rq3_results.csv"
ALPHA  = 0.05

def analyze():
    if not INPUT.exists():
        raise FileNotFoundError(f"Run extract_rq3.py first to produce {INPUT}")

    # Load cells, grouped by (oversampler, base) pair
    pairs = {}
    with INPUT.open() as f:
        for row in csv.DictReader(f):
            key = (row["oversampler"], row["base"])
            pairs.setdefault(key, []).append({
                "dataset":    row["dataset"],
                "delta":      float(row["delta"]),
                "delta_over": float(row["delta_over"]),
                "did":        float(row["did"]),
                "eligible":   bool(int(row["eligible"])),
            })

    results = []
    for (over, base), cells in sorted(pairs.items()):
        eligible_cells = [c for c in cells if c["eligible"]]
        n_total = len(cells)
        n       = len(eligible_cells)
        dids    = [c["did"] for c in eligible_cells]

        n_pos  = sum(1 for d in dids if d > 0)
        n_neg  = sum(1 for d in dids if d < 0)
        n_zero = sum(1 for d in dids if d == 0)
        assert n_pos + n_neg + n_zero == n

        mean_did   = sum(dids) / n if n else float("nan")
        median_did = statistics.median(dids) if n else float("nan")

        # scipy.stats.wilcoxon: two-sided test of H_0: median(d) = 0
        # zero_method='wilcox' drops zeros from the ranking (standard practice)
        W, p = wilcoxon(dids, zero_method="wilcox", alternative="two-sided")

        results.append({
            "oversampler":               over,
            "base":                      base,
            "n_total_cells":             n_total,
            "n_eligible":                n,
            "n_pos":                     n_pos,
            "n_neg":                     n_neg,
            "n_zero":                    n_zero,
            "mean_did":                  round(mean_did, 6),
            "median_did":                round(median_did, 6),
            "W":                         round(float(W), 4),
            "p":                         round(float(p), 6),
            "significant_at_alpha_0p05": "YES" if p < ALPHA else "no",
        })

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"Wrote {len(results)} pair results -> {OUTPUT}\n")

    # Pretty-print to stdout for review
    headers = ["Pair", "n", "+/−/=", "mean DiD", "median DiD", "W", "p", "sig"]
    print(f"{headers[0]:<26s} {headers[1]:>3s} {headers[2]:>8s} "
          f"{headers[3]:>10s} {headers[4]:>10s} {headers[5]:>6s} "
          f"{headers[6]:>8s} {headers[7]:>5s}")
    print("-" * 90)
    for r in sorted(results, key=lambda x: x["p"]):
        pair_label = f"{r['oversampler']} vs {r['base']}"
        plus_minus = f"{r['n_pos']}/{r['n_neg']}/{r['n_zero']}"
        sig        = "YES" if r['significant_at_alpha_0p05'] == "YES" else "no"
        print(f"{pair_label:<26s} {r['n_eligible']:>3d} {plus_minus:>8s} "
              f"{r['mean_did']:>+10.4f} {r['median_did']:>+10.4f} "
              f"{r['W']:>6.1f} {r['p']:>8.4f} {sig:>5s}")

if __name__ == "__main__":
    analyze()
