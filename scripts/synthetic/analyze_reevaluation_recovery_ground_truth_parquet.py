"""
Recovery & Reevaluation-Benefit Analysis
========================================
Analyses re-evaluation effects on delayed-label streams. Replaces the prior
chi-square/Mann-Whitney design with paired Wilcoxon signed-rank tests,
which respect run-level variance (Demšar 2006).

Two research questions answered:

  Q1 (per method, per ρ): Does re-evaluation significantly improve accuracy
      over arrival predictions, on the refinable subset? If not, the
      compute overhead is unjustified.

  Q2 (oversampling isolation, VFCSMOTE_ARF vs ARF): Is any observed
      benefit due to re-evaluation alone, or to the interaction with
      oversampling? Tested via difference-in-differences:
          DiD = (refined_VFC − arrival_VFC) − (refined_ARF − arrival_ARF)

Input files (Parquet, auto-discovered in a folder):
  Arrival:  P_y_x__cd__<stream>__<learner>__<rho>.parquet
            columns: t_arrival, t_release, true_class, pred_class
  Refined:  P_y_x__cd__<stream>__<learner>__<rho>__refined.parquet
            columns: instance_id, t_arrival, t_refinement,
                     arrival_pred, refined_pred, delta_t

Refined files may contain MULTIPLE rows per instance (one per re-evaluation
tick). The script keeps only the latest refinement per instance — the
prediction the model would commit to at release.

Usage:
    python analyze_reevaluation_recovery_ground_truth.py --folder <path> [--output <report.txt>]
"""

import os
import re
import argparse
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Arrival filename pattern. Refined file = same stem + "__refined.parquet".
# ARRIVAL_PATTERN = re.compile(
#     r"^P_y_x__cd__(?P<stream>.+?)__(?P<learner>.+?)__(?P<rho>[^_]+)\.parquet$"
# )

ARRIVAL_PATTERN = re.compile(
    r"^P_y_x__cd__(?P<stream>.+?)__(?P<learner>.+?)__rho(?P<rho>[^_]+)\.parquet$"
)
REFINED_SUFFIX = "__refined.parquet"

# Pairs for the difference-in-differences isolation analysis.
# Format: (oversampler_learner, base_learner). Add tuples here when
# additional bare-base runs are available (e.g. if HAT alone is added,
# also add ("VFCSMOTE_HAT", "HAT")).
ISOLATION_PAIRS = [
    ("VFCSMOTE_ARF", "ARF"),
]

# Significance level for reporting.
ALPHA = 0.05


def rho_to_float(rho_str):
    """Convert filename rho encoding ('0p25', '1p0', '2p0') to float."""
    return float(rho_str.replace("p", "."))

# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

def discover_pairs(folder):
    """Find (arrival, refined) Parquet pairs in a folder. CSVs are ignored."""
    pairs = []
    for fname in sorted(os.listdir(folder)):
        if not fname.endswith(".parquet"):
            continue
        if fname.endswith(REFINED_SUFFIX):
            continue
        m = ARRIVAL_PATTERN.match(fname)
        if m is None:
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
            "stream":  m.group("stream"),
            "learner": m.group("learner"),
            "rho":     m.group("rho"),
            "label":   f"{m.group('stream')} | {m.group('learner')} | ρ={m.group('rho')}",
        })
    return pairs


# ---------------------------------------------------------------------------
# Per-pair processing
# ---------------------------------------------------------------------------

def load_and_dedupe(arrival_path, refined_path):
    """
    Load arrival + refined Parquet files. Deduplicate the refined file to
    keep only the latest refinement per instance (highest t_refinement).
    Returns a merged dataframe with one row per refined instance:
        instance_id, t_arrival, true_class, arrival_pred, refined_pred
    """
    arr = pd.read_parquet(arrival_path)
    ref = pd.read_parquet(refined_path)

    if arr["t_arrival"].duplicated().any():
        raise ValueError(f"t_arrival not unique in {arrival_path}")

    # Keep only the latest refinement per instance.
    ref = (ref.sort_values(["instance_id", "t_refinement"])
              .groupby("instance_id", as_index=False)
              .last())

    # Join on t_arrival to attach the true class.
    merged = ref.merge(
        arr[["t_arrival", "true_class"]],
        on="t_arrival",
        how="left",
    )
    if merged["true_class"].isna().any():
        n_missing = int(merged["true_class"].isna().sum())
        print(f"  [WARN] {n_missing} refined instances have no matching "
              f"t_arrival in arrival file ({os.path.basename(arrival_path)})")
        merged = merged.dropna(subset=["true_class"])

    # Cast to consistent integer dtypes after the join (downcast may have
    # left columns as different widths).
    for col in ("true_class", "arrival_pred", "refined_pred"):
        merged[col] = merged[col].astype("int64")

    return arr, merged


def cell_metrics(merged, n_total_arrival):
    """
    Compute per-cell metrics on the deduped, merged dataframe.

    Returns a dict with:
      n_total, n_refined, n_initially_wrong, n_initially_correct,
      true_recovery, regression, persistent_err, stable_correct,
      recovery_rate, regression_rate, net_benefit, churn_rate,
      arrival_acc, refined_acc, delta_acc
    """
    initial_correct    = merged["arrival_pred"]  == merged["true_class"]
    refined_correct    = merged["refined_pred"]  == merged["true_class"]
    prediction_changed = merged["arrival_pred"]  != merged["refined_pred"]

    true_recovery  = int(((~initial_correct) &  refined_correct).sum())
    regression     = int(( initial_correct  & ~refined_correct).sum())
    stable_correct = int(( initial_correct  &  refined_correct & prediction_changed).sum())
    persistent_err = int(((~initial_correct) & ~refined_correct).sum())

    n_refined           = len(merged)
    n_initially_wrong   = int((~initial_correct).sum())
    n_initially_correct = int( initial_correct.sum())

    arrival_acc = float(initial_correct.mean()) if n_refined else np.nan
    refined_acc = float(refined_correct.mean()) if n_refined else np.nan
    delta_acc   = (refined_acc - arrival_acc)   if n_refined else np.nan

    recovery_rate   = (true_recovery / n_initially_wrong)   if n_initially_wrong   else np.nan
    regression_rate = (regression    / n_initially_correct) if n_initially_correct else np.nan
    net_benefit     = (recovery_rate - regression_rate)
    churn_rate      = (prediction_changed.sum() / n_refined) if n_refined else np.nan

    return {
        "n_total":             n_total_arrival,
        "n_refined":           n_refined,
        "n_not_refined":       n_total_arrival - n_refined,
        "n_initially_wrong":   n_initially_wrong,
        "n_initially_correct": n_initially_correct,
        "true_recovery":       true_recovery,
        "regression":          regression,
        "stable_correct":      stable_correct,
        "persistent_err":      persistent_err,
        "recovery_rate":       recovery_rate,
        "regression_rate":     regression_rate,
        "net_benefit":         net_benefit,
        "churn_rate":          churn_rate,
        "arrival_acc":         arrival_acc,
        "refined_acc":         refined_acc,
        "delta_acc":           delta_acc,
    }


# ---------------------------------------------------------------------------
# Wilcoxon helpers
# ---------------------------------------------------------------------------

def _fmt_p(p):
    if np.isnan(p):
        return "  N/A"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def wilcoxon_against_zero(diffs, label):
    """
    Wilcoxon signed-rank test: H0 median(diffs) == 0, two-sided.
    Returns a formatted multi-line string. Handles small-n / all-zero edge cases.
    """
    diffs = np.asarray([d for d in diffs if not np.isnan(d)], dtype=float)
    n = len(diffs)
    n_pos = int(np.sum(diffs > 0))
    n_neg = int(np.sum(diffs < 0))
    n_zero = int(np.sum(diffs == 0))
    median = float(np.median(diffs)) if n else np.nan
    iqr = (float(np.percentile(diffs, 25)),
           float(np.percentile(diffs, 75))) if n else (np.nan, np.nan)

    out = []
    out.append(f"  {label}")
    out.append(f"    n cells = {n}  (improved: {n_pos}, worsened: {n_neg}, tied: {n_zero})")
    if n == 0:
        out.append("    No data.")
        return "\n".join(out)

    out.append(f"    median Δ = {median:+.4f}   IQR = [{iqr[0]:+.4f}, {iqr[1]:+.4f}]")

    if n < 6:
        out.append(f"    Wilcoxon: n={n} too small for reliable p-value "
                   f"(need ≥6 for two-sided p<0.05).")
        return "\n".join(out)

    # All zeros → undefined; all-same-sign with no zeros → still valid.
    nonzero = diffs[diffs != 0]
    if len(nonzero) == 0:
        out.append("    Wilcoxon: all differences are zero — no effect to test.")
        return "\n".join(out)

    try:
        stat, p = wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")
        sig = "SIGNIFICANT" if p < ALPHA else "not significant"
        direction = ""
        if p < ALPHA:
            direction = " (improvement)" if median > 0 else " (degradation)"
        # rank-biserial effect size: r = (n_pos - n_neg) / (n_pos + n_neg)
        denom = n_pos + n_neg
        rb = (n_pos - n_neg) / denom if denom else np.nan
        out.append(f"    Wilcoxon: W={stat:.1f}, p={_fmt_p(p)}  →  {sig}{direction}")
        out.append(f"    rank-biserial r = {rb:+.3f}")
    except ValueError as e:
        out.append(f"    Wilcoxon: not computable ({e}).")

    return "\n".join(out)


# ---------------------------------------------------------------------------
# Report sections
# ---------------------------------------------------------------------------

def section_per_file_summary(pairs, results):
    lines = ["", "PER-FILE SUMMARY (deduped — latest refinement per instance)", "-" * 100]
    header = (f"{'Stream':<18} {'Learner':<18} {'ρ':>5}  "
              f"{'n_ref':>8} {'arr_acc':>9} {'ref_acc':>9} {'Δacc':>9} "
              f"{'recov':>8} {'regr':>8} {'net':>9}")
    lines.append(header)
    lines.append("-" * 100)
    for p, r in zip(pairs, results):
        lines.append(
            f"{p['stream']:<18} {p['learner']:<18} {p['rho']:>5}  "
            f"{r['n_refined']:>8} "
            f"{r['arrival_acc']:>9.4f} {r['refined_acc']:>9.4f} {r['delta_acc']:>+9.4f} "
            f"{r['recovery_rate']:>8.2%} {r['regression_rate']:>8.2%} "
            f"{r['net_benefit']:>+9.4f}"
        )
    return "\n".join(lines)


def section_q1_per_learner_per_rho(pairs, results):
    """
    Q1: For each (learner, ρ), Wilcoxon signed-rank on per-stream Δacc
    against zero. Answers: does re-evaluation significantly improve
    accuracy at this ρ for this learner?
    """
    lines = ["", "=" * 100,
             "Q1: WILCOXON — Does re-evaluation improve accuracy?",
             "    (per-stream Δacc = refined_acc − arrival_acc, paired Wilcoxon vs zero)",
             "=" * 100]

    # Index: (learner, rho) -> list of per-stream delta_acc
    grid = defaultdict(list)
    for p, r in zip(pairs, results):
        grid[(p["learner"], p["rho"])].append((p["stream"], r["delta_acc"]))

    learners = sorted({p["learner"] for p in pairs})
    # rhos     = sorted({p["rho"]     for p in pairs}, key=lambda x: float(x))
    rhos     = sorted({p["rho"]     for p in pairs}, key=rho_to_float)
    for learner in learners:
        lines.append("")
        lines.append(f"[{learner}]")
        lines.append("-" * 60)
        for rho in rhos:
            cells = grid.get((learner, rho), [])
            if not cells:
                lines.append(f"  ρ={rho}: no data")
                continue
            diffs = [d for _, d in cells]
            # Per-stream breakdown (transparency at small n)
            stream_lines = "    streams: " + "  ".join(
                f"{s}={d:+.4f}" for s, d in sorted(cells)
            )
            lines.append(stream_lines)
            lines.append(wilcoxon_against_zero(diffs, f"ρ={rho}"))

    # Summary table: which ρ values give significant improvement per method?
    lines.append("")
    lines.append("Q1 SUMMARY TABLE — significance of Δacc by (learner, ρ)")
    lines.append("-" * 80)
    header = f"{'Learner':<22} " + "  ".join(f"{'ρ='+r:>14}" for r in rhos)
    lines.append(header)
    lines.append("-" * 80)
    for learner in learners:
        row = [f"{learner:<22}"]
        for rho in rhos:
            cells = grid.get((learner, rho), [])
            diffs = [d for _, d in cells if not np.isnan(d)]
            if len(diffs) < 6:
                row.append(f"{'n<6':>14}")
                continue
            try:
                _, p = wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")
                med = np.median(diffs)
                marker = "*" if p < ALPHA else " "
                row.append(f"{med:+.4f} p={_fmt_p(p)}{marker}".rjust(14))
            except ValueError:
                row.append(f"{'n/a':>14}")
        lines.append("  ".join(row))
    lines.append("")
    lines.append("  * = significant at α=0.05.  Median is per-stream median Δacc.")
    return "\n".join(lines)


def section_q2_did_isolation(pairs, results):
    """
    Q2: Difference-in-differences for VFCSMOTE_ARF vs ARF (and any other
    configured pairs). Per stream, per ρ, compute:
        DiD = Δacc(oversampler) − Δacc(base)
    Then Wilcoxon on the per-stream DiD values vs zero, separately per ρ.
    """
    lines = ["", "=" * 100,
             "Q2: DIFFERENCE-IN-DIFFERENCES — Is benefit due to re-evaluation alone,",
             "    or to the interaction of re-evaluation with oversampling?",
             "    DiD = Δacc(oversampler) − Δacc(base), paired by stream",
             "=" * 100]

    # Index: (learner, rho, stream) -> delta_acc
    by_cell = {}
    for p, r in zip(pairs, results):
        by_cell[(p["learner"], p["rho"], p["stream"])] = r["delta_acc"]

    # rhos = sorted({p["rho"] for p in pairs}, key=lambda x: float(x))
    rhos = sorted({p["rho"] for p in pairs}, key=rho_to_float)
    for oversampler, base in ISOLATION_PAIRS:
        lines.append("")
        lines.append(f"[{oversampler}  vs  {base}]")
        lines.append("-" * 60)

        # Identify streams present for both methods at any ρ
        any_data = False
        for rho in rhos:
            streams_over = {s for (l, r, s) in by_cell if l == oversampler and r == rho}
            streams_base = {s for (l, r, s) in by_cell if l == base        and r == rho}
            common = sorted(streams_over & streams_base)
            if not common:
                lines.append(f"  ρ={rho}: no overlapping streams between {oversampler} and {base}")
                continue
            any_data = True
            dids = []
            stream_lines = []
            for s in common:
                d_over = by_cell[(oversampler, rho, s)]
                d_base = by_cell[(base,        rho, s)]
                if np.isnan(d_over) or np.isnan(d_base):
                    continue
                did = d_over - d_base
                dids.append(did)
                stream_lines.append(f"{s}: Δ_{oversampler}={d_over:+.4f}  "
                                    f"Δ_{base}={d_base:+.4f}  DiD={did:+.4f}")
            for sl in stream_lines:
                lines.append("    " + sl)
            lines.append(wilcoxon_against_zero(dids, f"ρ={rho}: DiD"))

        if not any_data:
            lines.append("  No usable data for this isolation pair.")

    if not ISOLATION_PAIRS:
        lines.append("  No isolation pairs configured.")

    return "\n".join(lines)


def section_detailed_counts(pairs, results):
    lines = ["", "=" * 100, "DETAILED COUNTS (per file)", "=" * 100]
    for p, r in zip(pairs, results):
        lines.append("")
        lines.append(f"  {p['label']}")
        lines.append(f"    Total instances     : {r['n_total']}")
        lines.append(f"    Refined (deduped)   : {r['n_refined']}")
        lines.append(f"    Not refined         : {r['n_not_refined']}")
        lines.append(f"    Initially wrong     : {r['n_initially_wrong']}")
        lines.append(f"      → True recovery   : {r['true_recovery']}  (wrong → correct)")
        lines.append(f"      → Persistent err  : {r['persistent_err']}  (wrong → wrong)")
        lines.append(f"    Initially correct   : {r['n_initially_correct']}")
        lines.append(f"      → Regression      : {r['regression']}  (correct → wrong)")
        lines.append(f"      → Stable correct  : {r['stable_correct']}  (label-changing, multiclass only)")
    return "\n".join(lines)


def build_report(folder, pairs, results):
    lines = ["=" * 100,
             "RE-EVALUATION ANALYSIS REPORT",
             f"Folder: {folder}",
             f"Files analysed: {len(pairs)}",
             "=" * 100]
    lines.append(section_per_file_summary(pairs, results))
    lines.append(section_q1_per_learner_per_rho(pairs, results))
    lines.append(section_q2_did_isolation(pairs, results))
    lines.append(section_detailed_counts(pairs, results))
    lines.append("")
    lines.append("=" * 100)
    lines.append("INTERPRETATION NOTES")
    lines.append("=" * 100)
    lines.append("""
  * Δacc, recovery_rate, regression_rate are computed on the REFINABLE subset
    only — instances that were refined at least once. Instances that arrived
    and were released before the first re-evaluation tick are excluded from
    rate denominators.
  * Multiple refinements per instance are deduped to the latest one before
    release (the prediction the model would actually commit to).
  * n=6 streams is the inherent ceiling. Two-sided Wilcoxon at n=6 reaches
    p≈0.03 only when all 6 differences agree in sign. With mixed signs
    (e.g. 4/6) p>0.10 regardless of effect size. Read sign-direction counts
    alongside p-values.
  * Q2 DiD has higher variance than Q1 (subtraction of two noisy quantities).
    Where both Δ_oversampler and Δ_base are positive and similar, the honest
    conclusion is "both methods benefit from re-evaluation; data does not
    show oversampling adds extra benefit" — not "oversampling does not help."
""")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Re-evaluation analysis (Parquet input, Wilcoxon tests)"
    )
    parser.add_argument("--folder", required=True,
                        help="Folder containing arrival and __refined Parquet files")
    parser.add_argument("--output", default=None,
                        help="Output report file (default: print to stdout)")
    args = parser.parse_args()

    folder = args.folder
    if not os.path.isdir(folder):
        print(f"Error: {folder} is not a directory.")
        return 1

    print(f"Discovering Parquet pairs in: {folder}")
    pairs = discover_pairs(folder)
    if not pairs:
        print("No valid Parquet pairs found.")
        return 0

    print(f"Found {len(pairs)} pair(s). Analysing...")
    valid_pairs, results = [], []
    for p in pairs:
        try:
            arr, merged = load_and_dedupe(p["arrival_path"], p["refined_path"])
            r = cell_metrics(merged, n_total_arrival=len(arr))
            valid_pairs.append(p)
            results.append(r)
        except Exception as e:  # noqa: BLE001
            print(f"  [ERROR] {p['label']}: {type(e).__name__}: {e}")

    if not valid_pairs:
        print("No pairs processed successfully.")
        return 1

    report = build_report(folder, valid_pairs, results)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"Report written to: {args.output}")
    else:
        print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
