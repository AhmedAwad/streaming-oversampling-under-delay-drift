"""
Re-evaluation Analysis on Imbalance-Sensitive Metrics
=====================================================
Extends the prior accuracy-only analysis to compute G-mean, per-class recall
(R[0], R[1]), and per-class F1 (F1[0], F1[1]) on the refinable subset.

Following the VFCSMOTE paper's framing (and the broader streaming-imbalance
literature: Wang 2015, Bernardo 2020), G-mean is the PRIMARY metric for
statistical tests. The other metrics are reported descriptively.

Two research questions:

  Q1 (per method, per δ%): Does re-evaluation significantly improve G-mean
      over the arrival predictions on the refinable subset? Tested via
      paired Wilcoxon signed-rank on per-dataset Δ(G-mean) vs zero.

  Q2 (oversampling isolation, VFCSMOTE_ARF vs ARF): Is the G-mean benefit
      of re-evaluation different under oversampling? Tested via
      difference-in-differences:
          DiD = Δ(G-mean)_VFC − Δ(G-mean)_ARF

Input files (Parquet, auto-discovered):
  Arrival:  <dataset>__<learner>__delta<value>pct.parquet
            columns: t_arrival, t_release, true_class, pred_class
  Refined:  <dataset>__<learner>__delta<value>pct__refined.parquet
            columns: instance_id, t_arrival, t_refinement,
                     arrival_pred, refined_pred, delta_t

Refined files may contain multiple rows per instance — only the latest
refinement per instance (highest t_refinement) is kept.

Usage:
    python analyze_reevaluation_gmean_metrics_real.py --folder <path> [--output <report.txt>]
"""

import os
import re
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ARRIVAL_PATTERN = re.compile(
    r"^(?P<dataset>.+?)__(?P<learner>.+?)__delta(?P<delta_pct>[^_]+)pct\.parquet$"
)
REFINED_SUFFIX = "__refined.parquet"


def delta_pct_to_float(delta_pct_str):
    """Convert filename delta_pct encoding ('0p1', '0p5', '1p0') to float."""
    return float(delta_pct_str.replace("p", "."))


# Pairs for the difference-in-differences isolation analysis.
# Add tuples here when additional bare-base runs become available.
ISOLATION_PAIRS = [
    ("VFCSMOTE_ARF", "ARF"),
    ("CSMOTE","HAT"),

]

ISOLATION_PAIRS = [
    ("VFCSMOTE_ARF", "ARF"),
    ("CSMOTE",       "ARF"),
    ("VFCSMOTE_HAT", "HAT"),
    ("VFCSMOTE_NV",  "NV"),
    ("VFCSMOTE_KNN", "KNN"),
    ("VFCSMOTE_SWT", "SWT"),
    ("RB",           "SWT"),
    ("OOB",          "OzaBag"),
    ("UOB",          "OzaBag"),
]

# Primary metric for Wilcoxon and DiD tests. Other metrics are reported
# descriptively only. Choices: "Gmean", "R1", "R0", "F1_1", "F1_0", "acc".
PRIMARY_METRIC = "Gmean"

# Significance level.
ALPHA = 0.05

# Minimum n for a meaningful Wilcoxon at α=0.05 two-sided.
MIN_N_WILCOXON = 6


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
            "dataset": m.group("dataset"),
            "learner": m.group("learner"),
            "delta_pct": m.group("delta_pct"),
            "label": f"{m.group('dataset')} | {m.group('learner')} | δ={delta_pct_to_float(m.group('delta_pct')):.1f}%",
        })
    return pairs


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def per_class_recall(y_true, y_pred, cls):
    """R[cls] = TP / (TP + FN) for the given class. NaN if class absent."""
    mask = (y_true == cls)
    n_class = int(mask.sum())
    if n_class == 0:
        return np.nan
    return float(((y_pred == cls) & mask).sum() / n_class)


def per_class_f1(y_true, y_pred, cls):
    """F1[cls] = 2·P·R / (P+R). NaN if undefined."""
    tp = int(((y_pred == cls) & (y_true == cls)).sum())
    fp = int(((y_pred == cls) & (y_true != cls)).sum())
    fn = int(((y_pred != cls) & (y_true == cls)).sum())
    if tp == 0 and (fp == 0 or fn == 0):
        # If no positives predicted and no positives in truth → undefined
        return np.nan
    denom = 2 * tp + fp + fn
    if denom == 0:
        return np.nan
    return float(2 * tp / denom)


def gmean(y_true, y_pred):
    """G-mean = sqrt(R[0] * R[1])."""
    r0 = per_class_recall(y_true, y_pred, 0)
    r1 = per_class_recall(y_true, y_pred, 1)
    if np.isnan(r0) or np.isnan(r1):
        return np.nan
    # Geometric mean is zero if either recall is zero — that's the intended
    # behaviour (G-mean penalises ignoring a class).
    return float(np.sqrt(max(r0, 0.0) * max(r1, 0.0)))


def all_metrics(y_true, y_pred):
    """Compute the full metric bundle for one set of predictions."""
    if len(y_true) == 0:
        return {k: np.nan for k in ("acc", "R0", "R1", "F1_0", "F1_1", "Gmean")}
    return {
        "acc":   float((y_pred == y_true).mean()),
        "R0":    per_class_recall(y_true, y_pred, 0),
        "R1":    per_class_recall(y_true, y_pred, 1),
        "F1_0":  per_class_f1(y_true, y_pred, 0),
        "F1_1":  per_class_f1(y_true, y_pred, 1),
        "Gmean": gmean(y_true, y_pred),
    }


# ---------------------------------------------------------------------------
# Per-pair processing
# ---------------------------------------------------------------------------

def load_and_dedupe(arrival_path, refined_path):
    """
    Load arrival + refined Parquet files. Keep only the latest refinement
    per instance. Join on t_arrival to attach the true class.
    """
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
        n_missing = int(merged["true_class"].isna().sum())
        print(f"  [WARN] {n_missing} refined instances unmatched in "
              f"{os.path.basename(arrival_path)}")
        merged = merged.dropna(subset=["true_class"])

    for col in ("true_class", "arrival_pred", "refined_pred"):
        merged[col] = merged[col].astype("int64")

    return arr, merged


def cell_metrics(merged, n_total_arrival):
    """
    Compute per-cell metrics on the deduped, merged dataframe.
    Returns a dict containing arrival_*, refined_*, and delta_* for each
    metric in {acc, R0, R1, F1_0, F1_1, Gmean}, plus the four-cell
    classification counts and rates from the original analysis.
    """
    y_true = merged["true_class"].to_numpy()
    y_arr  = merged["arrival_pred"].to_numpy()
    y_ref  = merged["refined_pred"].to_numpy()

    arrival_m = all_metrics(y_true, y_arr)
    refined_m = all_metrics(y_true, y_ref)

    out = {"n_total": n_total_arrival, "n_refined": len(merged),
           "n_not_refined": n_total_arrival - len(merged)}

    for k, v in arrival_m.items():
        out[f"arrival_{k}"] = v
    for k, v in refined_m.items():
        out[f"refined_{k}"] = v
    for k in arrival_m:
        a, r = arrival_m[k], refined_m[k]
        out[f"delta_{k}"] = (r - a) if (not np.isnan(a) and not np.isnan(r)) else np.nan

    # Recovery / regression breakdown (kept from original analysis)
    initial_correct    = (y_arr == y_true)
    refined_correct    = (y_ref == y_true)
    prediction_changed = (y_arr != y_ref)

    out["true_recovery"]       = int(((~initial_correct) &  refined_correct).sum())
    out["regression"]          = int(( initial_correct  & ~refined_correct).sum())
    out["stable_correct"]      = int(( initial_correct  &  refined_correct & prediction_changed).sum())
    out["persistent_err"]      = int(((~initial_correct) & ~refined_correct).sum())
    out["n_initially_wrong"]   = int((~initial_correct).sum())
    out["n_initially_correct"] = int( initial_correct.sum())

    # Class balance for context (some datasets may be invariant within a run)
    out["n_class_0"] = int((y_true == 0).sum())
    out["n_class_1"] = int((y_true == 1).sum())

    return out


# ---------------------------------------------------------------------------
# Wilcoxon helper
# ---------------------------------------------------------------------------

def _fmt_p(p):
    if np.isnan(p):
        return "  N/A"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def wilcoxon_against_zero(diffs, label):
    """Wilcoxon signed-rank: H0 median(diffs) == 0, two-sided. Formatted output."""
    diffs = np.asarray([d for d in diffs if not np.isnan(d)], dtype=float)
    n = len(diffs)
    n_pos = int(np.sum(diffs > 0))
    n_neg = int(np.sum(diffs < 0))
    n_zero = int(np.sum(diffs == 0))
    median = float(np.median(diffs)) if n else np.nan
    iqr = (float(np.percentile(diffs, 25)),
           float(np.percentile(diffs, 75))) if n else (np.nan, np.nan)

    out = [f"  {label}",
           f"    n cells = {n}  (improved: {n_pos}, worsened: {n_neg}, tied: {n_zero})"]
    if n == 0:
        out.append("    No data.")
        return "\n".join(out)

    out.append(f"    median Δ = {median:+.4f}   IQR = [{iqr[0]:+.4f}, {iqr[1]:+.4f}]")

    if n < MIN_N_WILCOXON:
        out.append(f"    Wilcoxon: n={n} too small for reliable p-value "
                   f"(need ≥{MIN_N_WILCOXON} for two-sided p<{ALPHA}).")
        return "\n".join(out)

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
    """Per-file table with all metrics."""
    lines = ["",
             "PER-FILE SUMMARY (deduped — latest refinement per instance)",
             "Columns: arr→ref values for each metric. Δ shown for G-mean only.",
             "-" * 130]
    header = (f"{'Dataset':<14} {'Learner':<14} {'δ%':>7}  {'n_ref':>7}  "
              f"{'acc':>14}  {'R0':>14}  {'R1':>14}  "
              f"{'F1_0':>14}  {'F1_1':>14}  {'Gmean':>16}")
    lines.append(header)
    lines.append("-" * 130)
    for p, r in zip(pairs, results):
        def cell(metric):
            a = r[f"arrival_{metric}"]
            ref = r[f"refined_{metric}"]
            if np.isnan(a) or np.isnan(ref):
                return f"{'N/A':>14}"
            return f"{a:.3f}→{ref:.3f}".rjust(14)
        gmean_cell = (f"{r['arrival_Gmean']:.3f}→{r['refined_Gmean']:.3f} "
                      f"({r['delta_Gmean']:+.3f})")
        lines.append(
            f"{p['dataset']:<14} {p['learner']:<14} {delta_pct_to_float(p['delta_pct']):>7.1f}  "
            f"{r['n_refined']:>7}  "
            f"{cell('acc')}  {cell('R0')}  {cell('R1')}  "
            f"{cell('F1_0')}  {cell('F1_1')}  {gmean_cell:>16}"
        )
    return "\n".join(lines)


def section_descriptive_means(pairs, results):
    """Aggregate by (learner, δ%): mean of arrival/refined for each metric."""
    lines = ["",
             "AGGREGATE BY (LEARNER, δ%) — mean across datasets",
             "-" * 110]

    grid = defaultdict(list)
    for p, r in zip(pairs, results):
        grid[(p["learner"], p["delta_pct"])].append(r)

    learners = sorted({p["learner"] for p in pairs})
    delta_pcts     = sorted({p["delta_pct"]     for p in pairs}, key=delta_pct_to_float)

    metrics = ["acc", "R0", "R1", "F1_0", "F1_1", "Gmean"]
    for metric in metrics:
        lines.append(f"\n  Metric: {metric}")
        header = f"    {'Learner':<18}" + "  ".join(
            f"{'δ='+str(delta_pct_to_float(r))+'%':>22}" for r in delta_pcts
        )
        lines.append(header)
        lines.append("    " + "-" * (18 + 24 * len(delta_pcts)))
        for learner in learners:
            row = [f"    {learner:<18}"]
            for delta_pct in delta_pcts:
                cells = grid.get((learner, delta_pct), [])
                if not cells:
                    row.append(f"{'no data':>22}")
                    continue
                a_vals = [c[f"arrival_{metric}"] for c in cells if not np.isnan(c[f"arrival_{metric}"])]
                r_vals = [c[f"refined_{metric}"] for c in cells if not np.isnan(c[f"refined_{metric}"])]
                n = len(a_vals)
                if n == 0:
                    row.append(f"{'N/A':>22}")
                    continue
                a_mean = np.mean(a_vals)
                r_mean = np.mean(r_vals)
                row.append(f"{a_mean:.3f}→{r_mean:.3f} (n={n})".rjust(22))
            lines.append("  ".join(row))
    return "\n".join(lines)


def section_q1_per_learner_per_delta_pct(pairs, results, metric=PRIMARY_METRIC):
    """Q1: per-learner, per-δ% Wilcoxon on per-dataset Δ(metric) vs zero."""
    lines = ["", "=" * 100,
             f"Q1: WILCOXON — Does re-evaluation improve {metric}?",
             f"    (per-dataset Δ{metric} = refined − arrival, paired Wilcoxon vs zero)",
             "=" * 100]

    grid = defaultdict(list)
    for p, r in zip(pairs, results):
        grid[(p["learner"], p["delta_pct"])].append((p["dataset"], r[f"delta_{metric}"]))

    learners = sorted({p["learner"] for p in pairs})
    delta_pcts     = sorted({p["delta_pct"]     for p in pairs}, key=delta_pct_to_float)

    for learner in learners:
        lines.append("")
        lines.append(f"[{learner}]")
        lines.append("-" * 60)
        for delta_pct in delta_pcts:
            cells = grid.get((learner, delta_pct), [])
            if not cells:
                lines.append(f"  δ={delta_pct_to_float(delta_pct):.1f}%: no data")
                continue
            diffs = [d for _, d in cells]
            dataset_lines = "    datasets: " + "  ".join(
                f"{s}={d:+.4f}" for s, d in sorted(cells) if not np.isnan(d)
            )
            lines.append(dataset_lines)
            lines.append(wilcoxon_against_zero(diffs, f"δ={delta_pct_to_float(delta_pct):.1f}%"))

    # Compact summary table
    lines.append("")
    lines.append(f"Q1 SUMMARY TABLE — significance of Δ{metric} by (learner, δ%)")
    lines.append("-" * 90)
    header = f"{'Learner':<22} " + "  ".join(f"{('δ='+str(delta_pct_to_float(r))+'%'):>18}" for r in delta_pcts)
    lines.append(header)
    lines.append("-" * 90)
    for learner in learners:
        row = [f"{learner:<22}"]
        for delta_pct in delta_pcts:
            cells = grid.get((learner, delta_pct), [])
            diffs = [d for _, d in cells if not np.isnan(d)]
            if len(diffs) < MIN_N_WILCOXON:
                row.append(f"n={len(diffs)} (n<{MIN_N_WILCOXON})".rjust(18))
                continue
            try:
                _, p = wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")
                med = np.median(diffs)
                marker = "*" if p < ALPHA else " "
                row.append(f"{med:+.4f} p={_fmt_p(p)}{marker}".rjust(18))
            except ValueError:
                row.append(f"{'n/a':>18}")
        lines.append("  ".join(row))
    lines.append("")
    lines.append(f"  * = significant at α={ALPHA}.  Median is per-dataset median Δ{metric}.")
    return "\n".join(lines)


def section_q2_did_isolation(pairs, results, metric=PRIMARY_METRIC):
    """Q2: difference-in-differences on the configured isolation pairs."""
    lines = ["", "=" * 100,
             f"Q2: DIFFERENCE-IN-DIFFERENCES on {metric}",
             f"    Is benefit due to re-evaluation alone, or to its interaction with oversampling?",
             f"    DiD = Δ{metric}(oversampler) − Δ{metric}(base), paired by dataset",
             "=" * 100]

    by_cell = {}
    for p, r in zip(pairs, results):
        by_cell[(p["learner"], p["delta_pct"], p["dataset"])] = r[f"delta_{metric}"]

    delta_pcts = sorted({p["delta_pct"] for p in pairs}, key=delta_pct_to_float)

    for oversampler, base in ISOLATION_PAIRS:
        lines.append("")
        lines.append(f"[{oversampler}  vs  {base}]")
        lines.append("-" * 60)

        any_data = False
        for delta_pct in delta_pcts:
            datasets_over = {s for (l, r, s) in by_cell if l == oversampler and r == delta_pct}
            datasets_base = {s for (l, r, s) in by_cell if l == base        and r == delta_pct}
            common = sorted(datasets_over & datasets_base)
            if not common:
                lines.append(f"  δ={delta_pct_to_float(delta_pct):.1f}%: no overlapping datasets")
                continue
            any_data = True
            dids = []
            for s in common:
                d_over = by_cell[(oversampler, delta_pct, s)]
                d_base = by_cell[(base,        delta_pct, s)]
                if np.isnan(d_over) or np.isnan(d_base):
                    continue
                did = d_over - d_base
                dids.append(did)
                lines.append(f"    {s}: Δ_{oversampler}={d_over:+.4f}  "
                             f"Δ_{base}={d_base:+.4f}  DiD={did:+.4f}")
            lines.append(wilcoxon_against_zero(dids, f"δ={delta_pct_to_float(delta_pct):.1f}%: DiD"))

        if not any_data:
            lines.append("  No usable data for this isolation pair.")

    if not ISOLATION_PAIRS:
        lines.append("  No isolation pairs configured.")

    return "\n".join(lines)


def section_vfc_beats_some_base(pairs, results, metric=PRIMARY_METRIC):
    """
    VFCSMOTE-paper-style question: per δ% and per dataset, does each VFCSMOTE
    variant beat at least one bare base learner on refined-{metric}? In your
    setup, "base learners" present are: ARF (only). For variants whose own
    base wasn't run as a bare learner (HAT, KNN, NV, SWT), we still ask: do
    they beat the bare learners that WERE run (currently just ARF)?
    """
    lines = ["", "=" * 100,
             f"VFCSMOTE PAPER FRAMING — Does any VFCSMOTE variant beat at least",
             f"  one bare base learner on refined {metric}, per δ%?",
             "=" * 100]

    bare_learners_present = sorted({p["learner"] for p in pairs}
                                   if False else
                                   {l for l in {p["learner"] for p in pairs}
                                    if not l.startswith("VFCSMOTE_")
                                    and l in {"ARF", "HAT", "NV", "KNN", "SWT"}})
    if not bare_learners_present:
        lines.append("  No bare base learners in data — section skipped.")
        return "\n".join(lines)

    lines.append(f"  Bare base learners in data: {bare_learners_present}")

    # Index refined-metric values
    refined_metric_key = f"refined_{metric}"
    by_cell = {(p["learner"], p["delta_pct"], p["dataset"]): r[refined_metric_key]
               for p, r in zip(pairs, results)}

    delta_pcts = sorted({p["delta_pct"] for p in pairs}, key=delta_pct_to_float)
    vfc_variants = sorted({p["learner"] for p in pairs
                          if p["learner"].startswith("VFCSMOTE_")})

    for variant in vfc_variants:
        lines.append("")
        lines.append(f"[{variant}]")
        lines.append("-" * 60)
        for delta_pct in delta_pcts:
            datasets_with_variant = sorted({s for (l, r, s) in by_cell
                                           if l == variant and r == delta_pct})
            if not datasets_with_variant:
                lines.append(f"  δ={delta_pct_to_float(delta_pct):.1f}%: no data")
                continue
            for s in datasets_with_variant:
                v_val = by_cell.get((variant, delta_pct, s), np.nan)
                if np.isnan(v_val):
                    continue
                bases_beaten = []
                bases_compared = []
                for base in bare_learners_present:
                    b_val = by_cell.get((base, delta_pct, s), np.nan)
                    if np.isnan(b_val):
                        continue
                    bases_compared.append(base)
                    if v_val > b_val:
                        bases_beaten.append(f"{base} ({v_val - b_val:+.4f})")
                if not bases_compared:
                    lines.append(f"  δ={delta_pct_to_float(delta_pct):.1f}%  {s}: no bare-base reference")
                    continue
                if bases_beaten:
                    lines.append(f"  δ={delta_pct_to_float(delta_pct):.1f}%  {s}: beats {bases_beaten}")
                else:
                    deficits = [f"{b} ({v_val - by_cell[(b, delta_pct, s)]:+.4f})"
                                for b in bases_compared]
                    lines.append(f"  δ={delta_pct_to_float(delta_pct):.1f}%  {s}: beats none — deficits {deficits}")
    return "\n".join(lines)


def section_detailed_counts(pairs, results):
    """Recovery / regression cell counts (kept from original)."""
    lines = ["", "=" * 100, "DETAILED COUNTS (per file)", "=" * 100]
    for p, r in zip(pairs, results):
        lines.append("")
        lines.append(f"  {p['label']}")
        lines.append(f"    Total instances     : {r['n_total']}")
        lines.append(f"    Refined (deduped)   : {r['n_refined']}")
        lines.append(f"    Class balance       : {r['n_class_0']}:{r['n_class_1']} (0:1)")
        lines.append(f"    Initially wrong     : {r['n_initially_wrong']}")
        lines.append(f"      → True recovery   : {r['true_recovery']}  (wrong → correct)")
        lines.append(f"      → Persistent err  : {r['persistent_err']}  (wrong → wrong)")
        lines.append(f"    Initially correct   : {r['n_initially_correct']}")
        lines.append(f"      → Regression      : {r['regression']}  (correct → wrong)")
        lines.append(f"      → Stable correct  : {r['stable_correct']}  (label-changing, multiclass)")
    return "\n".join(lines)


def section_coverage(pairs):
    """Show which (dataset, learner, δ%) cells are present and which are missing."""
    datasets = sorted({p["dataset"] for p in pairs})
    learners = sorted({p["learner"] for p in pairs})
    delta_pcts     = sorted({p["delta_pct"]     for p in pairs}, key=delta_pct_to_float)
    cells    = {(p["dataset"], p["learner"], p["delta_pct"]) for p in pairs}

    expected = len(datasets) * len(learners) * len(delta_pcts)
    present  = len(cells)
    missing  = expected - present

    lines = ["", "=" * 100, "COVERAGE", "=" * 100,
             f"  Datasets ({len(datasets)}): {datasets}",
             f"  Learners ({len(learners)}): {learners}",
             f"  δ% values: {[delta_pct_to_float(d) for d in delta_pcts]}",
             f"  Cells: {present}/{expected}  (missing: {missing})"]

    if missing == 0:
        lines.append("  All combinations present.")
        return "\n".join(lines)

    missing_pairs = defaultdict(list)
    for s in datasets:
        for l in learners:
            for r in delta_pcts:
                if (s, l, r) not in cells:
                    missing_pairs[(s, l)].append(r)

    lines.append("")
    lines.append("  Missing combinations:")
    for (s, l), missing_delta_pcts in sorted(missing_pairs.items()):
        if len(missing_delta_pcts) == len(delta_pcts):
            lines.append(f"    {s:14s} × {l:18s}  (all δ%)")
        else:
            lines.append(f"    {s:14s} × {l:18s}  δ ∈ {missing_delta_pcts}")

    return "\n".join(lines)


def build_report(folder, pairs, results):
    lines = ["=" * 100,
             "RE-EVALUATION ANALYSIS — IMBALANCE-SENSITIVE METRICS",
             f"Folder: {folder}",
             f"Files analysed: {len(pairs)}",
             f"Primary statistical metric: {PRIMARY_METRIC}",
             f"Descriptive metrics: acc, R0, R1, F1_0, F1_1, Gmean",
             "=" * 100]
    lines.append(section_coverage(pairs))
    lines.append(section_per_file_summary(pairs, results))
    lines.append(section_descriptive_means(pairs, results))
    lines.append(section_q1_per_learner_per_delta_pct(pairs, results, metric=PRIMARY_METRIC))
    lines.append(section_q2_did_isolation(pairs, results, metric=PRIMARY_METRIC))
    lines.append(section_vfc_beats_some_base(pairs, results, metric=PRIMARY_METRIC))
    lines.append(section_detailed_counts(pairs, results))
    lines.append("")
    lines.append("=" * 100)
    lines.append("INTERPRETATION NOTES")
    lines.append("=" * 100)
    lines.append(f"""
  * G-mean is the primary statistical metric (matches the VFCSMOTE paper's
    framing and the streaming-imbalance literature). Other metrics are
    reported descriptively without per-cell significance markers.
  * All metrics are computed on the REFINABLE subset only — instances that
    were refined at least once. Instances released before the first
    re-evaluation tick are excluded.
  * Multiple refinements per instance are deduped to the latest one before
    release.
  * G-mean = sqrt(R[0] · R[1]); a model that ignores the minority class
    gets G-mean = 0 regardless of overall accuracy.
  * n=6 datasets is the inherent ceiling for the paired Wilcoxon. Two-sided
    p reaches ≈0.031 only when all 6 differences agree in sign.
  * R[0] and R[1] are NaN when the corresponding class is absent in the
    refinable subset of a particular run; this typically means the dataset
    is severely imbalanced and the (small) test set captured only one class.
  * "VFCSMOTE PAPER FRAMING" section asks the literature-style question:
    can each VFCSMOTE variant beat at least one bare-base learner on
    refined {PRIMARY_METRIC}? In the current data the only bare base
    available for comparison is ARF.
""")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Re-evaluation analysis with G-mean / R[0] / R[1] / F1 metrics"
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
        output_dir = os.path.dirname(args.output)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"Report written to: {args.output}")
    else:
        print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
