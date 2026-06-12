"""
Recovery Analysis for Re-evaluation Study
==========================================
Analyzes whether prediction refinements represent genuine recovery (wrong → correct)
or regression (correct → wrong), and tests whether methods differ significantly.

Input files (auto-discovered in a folder):
  Arrival:  P_y_x__cd__<stream>__<learner>__<rho>.csv
            columns: t_arrival, t_release, true_class, pred_class
  Refined:  P_y_x__cd__<stream>__<learner>__<rho>__refined.csv
            columns: instance_id, t_arrival, t_refinement, arrival_pred, refined_pred, delta_t

Join key: t_arrival (unique per instance in arrival file)

Usage:
    python analyze_recovery.py --folder <path_to_data_folder> [--output <report.txt>]
"""

import os
import re
import argparse
import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency, mannwhitneyu
from itertools import combinations
from collections import defaultdict


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

ARRIVAL_PATTERN = re.compile(
    r"^P_y_x__cd__(?P<stream>.+?)__(?P<learner>.+?)__(?P<rho>[^_]+)\.csv$"
)
REFINED_SUFFIX = "__refined.csv"


def discover_pairs(folder):
    """
    Discover all (arrival_file, refined_file) pairs in folder.
    Returns list of dicts with keys: arrival_path, refined_path, stream, learner, rho
    """
    pairs = []
    for fname in sorted(os.listdir(folder)):
        if fname.endswith("__refined.csv"):
            continue
        m = ARRIVAL_PATTERN.match(fname)
        if m is None:
            continue
        base = fname[:-4]  # strip .csv
        refined_fname = base + REFINED_SUFFIX
        refined_path = os.path.join(folder, refined_fname)
        if not os.path.exists(refined_path):
            print(f"  [WARN] No refined file for {fname} — skipping")
            continue
        pairs.append({
            "arrival_path":  os.path.join(folder, fname),
            "refined_path":  refined_path,
            "stream":        m.group("stream"),
            "learner":       m.group("learner"),
            "rho":           m.group("rho"),
            "label":         f"{m.group('stream')} | {m.group('learner')} | {m.group('rho')}",
        })
    return pairs


# ---------------------------------------------------------------------------
# Per-pair analysis
# ---------------------------------------------------------------------------

def analyse_pair(arrival_path, refined_path):
    """
    Join arrival and refined files on t_arrival.
    Classify each refined instance into one of four outcome cells:
        true_recovery : initial wrong → refined correct
        regression    : initial correct → refined wrong
        stable_correct: initial correct → refined correct  (flip but stays correct — rare)
        persistent_err: initial wrong → refined wrong
    Also counts unrefined instances (no entry in refined file).

    Returns a dict of counts and derived metrics.
    """
    arr = pd.read_csv(arrival_path, dtype={
        "t_arrival": int, "t_release": int,
        "true_class": int, "pred_class": int
    })
    ref = pd.read_csv(refined_path, dtype={
        "instance_id": int, "t_arrival": int, "t_refinement": int,
        "arrival_pred": int, "refined_pred": int, "delta_t": int
    })

    # Validate join key uniqueness
    if arr["t_arrival"].duplicated().any():
        raise ValueError(f"t_arrival not unique in {arrival_path}")

    # Join: only instances that were refined
    merged = ref.merge(
        arr[["t_arrival", "true_class"]],
        on="t_arrival",
        how="left"
    )
    if merged["true_class"].isna().any():
        n_missing = merged["true_class"].isna().sum()
        print(f"  [WARN] {n_missing} refined instances have no matching t_arrival in arrival file")
        merged = merged.dropna(subset=["true_class"])
        merged["true_class"] = merged["true_class"].astype(int)

    n_total        = len(arr)
    n_refined      = len(merged)
    n_not_refined  = n_total - n_refined

    # Classify each refined instance
    initial_correct  = merged["arrival_pred"]  == merged["true_class"]
    refined_correct  = merged["refined_pred"]  == merged["true_class"]
    prediction_changed = merged["arrival_pred"] != merged["refined_pred"]

    true_recovery  = (~initial_correct &  refined_correct).sum()   # wrong → correct ✅
    regression     = ( initial_correct & ~refined_correct).sum()   # correct → wrong ❌
    stable_correct = ( initial_correct &  refined_correct & prediction_changed).sum()  # correct → correct (different pred — edge case in multiclass)
    persistent_err = (~initial_correct & ~refined_correct).sum()   # wrong → wrong

    # Base rates on refined subset
    n_initially_wrong   = (~initial_correct).sum()
    n_initially_correct = ( initial_correct).sum()

    recovery_rate  = true_recovery  / n_initially_wrong   if n_initially_wrong   > 0 else np.nan
    regression_rate= regression     / n_initially_correct if n_initially_correct > 0 else np.nan
    net_benefit    = recovery_rate - regression_rate       if not np.isnan(recovery_rate) and not np.isnan(regression_rate) else np.nan

    # Churn (for reference — what was measured before)
    churn_rate = prediction_changed.sum() / n_refined if n_refined > 0 else np.nan

    return {
        "n_total":            n_total,
        "n_refined":          n_refined,
        "n_not_refined":      n_not_refined,
        "n_initially_wrong":  int(n_initially_wrong),
        "n_initially_correct":int(n_initially_correct),
        "true_recovery":      int(true_recovery),
        "regression":         int(regression),
        "stable_correct":     int(stable_correct),
        "persistent_err":     int(persistent_err),
        "recovery_rate":      recovery_rate,
        "regression_rate":    regression_rate,
        "net_benefit":        net_benefit,
        "churn_rate":         churn_rate,
    }


# ---------------------------------------------------------------------------
# Statistical tests between two methods
# ---------------------------------------------------------------------------

def test_recovery_rates(results_a, results_b, label_a, label_b):
    """
    Chi-square test on recovery contingency table:
        rows = [method_a, method_b]
        cols = [true_recovery, not_recovered]

    Also Chi-square on regression contingency table.
    Also Mann-Whitney U on net_benefit distributions (if multiple runs).
    """
    lines = []

    def _chi2(ra, rb, key_pos, key_total, name):
        pos_a = sum(r[key_pos] for r in ra)
        tot_a = sum(r[key_total] for r in ra)
        pos_b = sum(r[key_pos] for r in rb)
        tot_b = sum(r[key_total] for r in rb)
        neg_a = tot_a - pos_a
        neg_b = tot_b - pos_b
        table = [[pos_a, neg_a], [pos_b, neg_b]]
        chi2, p, dof, _ = chi2_contingency(table, correction=False)
        rate_a = pos_a / tot_a if tot_a > 0 else np.nan
        rate_b = pos_b / tot_b if tot_b > 0 else np.nan
        lines.append(f"\n  {name}")
        lines.append(f"    {label_a}: {pos_a}/{tot_a} = {rate_a:.2%}")
        lines.append(f"    {label_b}: {pos_b}/{tot_b} = {rate_b:.2%}")
        lines.append(f"    Chi-square: χ²={chi2:.4f}, p={p:.4f}")
        sig = "SIGNIFICANT" if p < 0.05 else "NOT significant"
        lines.append(f"    → {sig} difference (p {'<' if p < 0.05 else '≥'} 0.05)")
        return rate_a, rate_b, p

    # Recovery rate test
    rec_a, rec_b, p_rec = _chi2(
        results_a, results_b,
        "true_recovery", "n_initially_wrong",
        "Test: Recovery rate (wrong → correct / initially wrong)"
    )

    # Regression rate test
    reg_a, reg_b, p_reg = _chi2(
        results_a, results_b,
        "regression", "n_initially_correct",
        "Test: Regression rate (correct → wrong / initially correct)"
    )

    # Net benefit (per run) — Mann-Whitney if enough runs
    nb_a = [r["net_benefit"] for r in results_a if not np.isnan(r["net_benefit"])]
    nb_b = [r["net_benefit"] for r in results_b if not np.isnan(r["net_benefit"])]
    lines.append(f"\n  Net Benefit (recovery_rate - regression_rate)")
    lines.append(f"    {label_a}: mean={np.mean(nb_a):.4f}  runs={nb_a}")
    lines.append(f"    {label_b}: mean={np.mean(nb_b):.4f}  runs={nb_b}")
    if len(nb_a) >= 2 and len(nb_b) >= 2:
        u, p_nb = mannwhitneyu(nb_a, nb_b, alternative="two-sided")
        lines.append(f"    Mann-Whitney U: U={u:.1f}, p={p_nb:.4f}")
        sig = "SIGNIFICANT" if p_nb < 0.05 else "NOT significant"
        lines.append(f"    → {sig} difference in net benefit (p {'<' if p_nb < 0.05 else '≥'} 0.05)")
    else:
        lines.append(f"    (Insufficient runs for Mann-Whitney — need ≥2 per method)")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Report builder
# ---------------------------------------------------------------------------

def build_report(folder, pairs, all_results):
    lines = []
    lines.append("=" * 80)
    lines.append("RECOVERY ANALYSIS REPORT")
    lines.append(f"Folder: {folder}")
    lines.append("=" * 80)

    # ---- Per-pair summary table ----
    lines.append("\nPER-FILE SUMMARY")
    lines.append("-" * 80)
    header = f"{'Label':<50} {'RecovRate':>10} {'RegrRate':>10} {'NetBenefit':>11} {'Churn':>8}"
    lines.append(header)
    lines.append("-" * 80)
    for p, r in zip(pairs, all_results):
        rec  = f"{r['recovery_rate']:.2%}"  if not np.isnan(r['recovery_rate'])  else "N/A"
        reg  = f"{r['regression_rate']:.2%}" if not np.isnan(r['regression_rate']) else "N/A"
        nb   = f"{r['net_benefit']:.4f}"    if not np.isnan(r['net_benefit'])    else "N/A"
        ch   = f"{r['churn_rate']:.2%}"     if not np.isnan(r['churn_rate'])     else "N/A"
        lines.append(f"{p['label']:<50} {rec:>10} {reg:>10} {nb:>11} {ch:>8}")

    # ---- Counts table ----
    lines.append("\nDETAILED COUNTS")
    lines.append("-" * 80)
    for p, r in zip(pairs, all_results):
        lines.append(f"\n  {p['label']}")
        lines.append(f"    Total instances     : {r['n_total']}")
        lines.append(f"    Refined instances   : {r['n_refined']}")
        lines.append(f"    Initially wrong     : {r['n_initially_wrong']}")
        lines.append(f"      → True recovery   : {r['true_recovery']}  (wrong→correct ✅)")
        lines.append(f"      → Persistent error: {r['persistent_err']}  (wrong→wrong)")
        lines.append(f"    Initially correct   : {r['n_initially_correct']}")
        lines.append(f"      → Regression      : {r['regression']}  (correct→wrong ❌)")
        lines.append(f"      → Stable correct  : {r['stable_correct']}")

    # ---- Statistical comparisons ----
    # Group by (stream, rho) and compare learners
    lines.append("\n" + "=" * 80)
    lines.append("STATISTICAL COMPARISONS")
    lines.append("=" * 80)

    # Index results by (stream, rho, learner)
    idx = defaultdict(list)
    for p, r in zip(pairs, all_results):
        idx[(p["stream"], p["rho"], p["learner"])].append(r)

    # Find all unique (stream, rho) combos
    conditions = defaultdict(dict)  # (stream, rho) → {learner: [results]}
    for (stream, rho, learner), res_list in idx.items():
        conditions[(stream, rho)][learner] = res_list

    for (stream, rho), learner_map in sorted(conditions.items()):
        learners = sorted(learner_map.keys())
        if len(learners) < 2:
            lines.append(f"\n[{stream} | {rho}] Only one learner found — no comparison possible")
            continue
        for la, lb in combinations(learners, 2):
            lines.append(f"\n[Stream: {stream} | ρ={rho}]  {la}  vs  {lb}")
            lines.append("-" * 60)
            comp = test_recovery_rates(
                learner_map[la], learner_map[lb], la, lb
            )
            lines.append(comp)

    # ---- Cross-rho comparison per learner (if multiple rho values) ----
    rho_vals = sorted(set(p["rho"] for p in pairs))
    if len(rho_vals) > 1:
        lines.append("\n" + "=" * 80)
        lines.append("CROSS-ρ COMPARISON (same learner, different ρ)")
        lines.append("=" * 80)
        learner_vals = sorted(set(p["learner"] for p in pairs))
        stream_vals  = sorted(set(p["stream"]  for p in pairs))
        for stream in stream_vals:
            for learner in learner_vals:
                rho_results = {}
                for p, r in zip(pairs, all_results):
                    if p["stream"] == stream and p["learner"] == learner:
                        rho_results.setdefault(p["rho"], []).append(r)
                if len(rho_results) < 2:
                    continue
                rho_list = sorted(rho_results.keys())
                for ra, rb in combinations(rho_list, 2):
                    lines.append(f"\n[{stream} | {learner}]  ρ={ra}  vs  ρ={rb}")
                    lines.append("-" * 60)
                    comp = test_recovery_rates(
                        rho_results[ra], rho_results[rb], f"ρ={ra}", f"ρ={rb}"
                    )
                    lines.append(comp)

    lines.append("\n" + "=" * 80)
    lines.append("END OF REPORT")
    lines.append("=" * 80)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Recovery analysis for re-evaluation study")
    parser.add_argument("--folder", required=True, help="Folder containing arrival and refined CSV files")
    parser.add_argument("--output", default=None, help="Output report file (default: print to stdout)")
    args = parser.parse_args()

    folder = args.folder
    print(f"Discovering file pairs in: {folder}")
    pairs = discover_pairs(folder)

    if not pairs:
        print("No valid file pairs found. Check filenames match expected pattern.")
        return

    print(f"Found {len(pairs)} pair(s):")
    for p in pairs:
        print(f"  {p['label']}")

    print("\nAnalysing pairs...")
    all_results = []
    for p in pairs:
        print(f"  Processing: {p['label']}")
        try:
            r = analyse_pair(p["arrival_path"], p["refined_path"])
            all_results.append(r)
        except Exception as e:
            print(f"  [ERROR] {p['label']}: {e}")
            all_results.append(None)

    # Filter out failed pairs
    valid = [(p, r) for p, r in zip(pairs, all_results) if r is not None]
    if not valid:
        print("No pairs analysed successfully.")
        return
    pairs, all_results = zip(*valid)

    report = build_report(folder, pairs, all_results)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\nReport written to: {args.output}")
    else:
        print("\n" + report)


if __name__ == "__main__":
    main()
