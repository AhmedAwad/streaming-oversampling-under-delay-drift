#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from itertools import zip_longest
from pathlib import Path

import pandas as pd

import analyze_oversampler_vs_bare_overhead as synthetic_overhead
import analyze_oversampler_vs_bare_overhead_real as real_overhead
import analyze_reevaluation_gmean_metrics as synthetic_reeval
import analyze_reevaluation_gmean_metrics_real as real_reeval

from plotting_utils import repo_root_from_here
from plotting_utils import attach_replay_stats
from plotting_utils import compute_metrics_for_pairs
from plotting_utils import discover_real_pairs
from plotting_utils import discover_synthetic_pairs
from plotting_utils import load_real_replay_stats
from plotting_utils import load_synthetic_replay_stats
from plotting_utils import real_delay_label
from plotting_utils import section_pareto_overhead_vs_refined_gmean
from plotting_utils import synthetic_delay_label


MAX_ERRORS = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the delay-analysis reports, plots, and dedup invariants."
    )
    parser.add_argument(
        "--track",
        choices=("synthetic", "real", "both"),
        default="both",
        help="Which track(s) to validate.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip plot artifact checks and only validate text reports and data invariants.",
    )
    return parser.parse_args()


def _track_config(track: str) -> dict[str, object]:
    if track == "synthetic":
        return {
            "reeval_module": synthetic_reeval,
            "overhead_module": synthetic_overhead,
            "parquet_dir": "experiments/results/label_delay_study/results_all_rhos_parquet",
            "replay_dir": "experiments/results/label_delay_study/results_replay_stats_synthetic",
            "reeval_output": "experiments/label_delay_analysis/outputs/synthetic_reevaluation_gmean_report.txt",
            "overhead_output": "experiments/label_delay_analysis/outputs/synthetic_oversampler_vs_bare_overhead_report.txt",
            "consolidated_output": "experiments/label_delay_analysis/outputs/consolidated/synthetic_consolidated_report.txt",
            "plot_dir": "experiments/label_delay_analysis/outputs/plots/synthetic",
            "expected_pairs": 270,
            "metrics_csv": "synthetic_plot_metrics_by_cell.csv",
            "plot_stems": [
                "synthetic_delay_effect_refined_gmean",
                "synthetic_arrival_vs_refined_gmean",
                "synthetic_delay_effect_refined_R0",
                "synthetic_delay_effect_refined_R1",
                "synthetic_heatmap_refined_gmean",
                "synthetic_pareto_overhead_vs_refined_gmean",
            ],
            "standalone_parquet_folder": "experiments/results/label_delay_study/results_all_rhos_parquet",
            "standalone_replay_folder": "experiments/results/label_delay_study/results_replay_stats_synthetic",
            "track_title": "SYNTHETIC",
            "pareto_title": "Synthetic Pareto-optimality flags",
            "pareto_subtitle": "Mean n_replayed and refined G-mean across synthetic streams; Y marks Pareto-optimal cells per delay.",
            "pareto_delay_labeler": lambda value: f"rho={value:g}",
        }

    return {
        "reeval_module": real_reeval,
        "overhead_module": real_overhead,
        "parquet_dir": "experiments/results/label_delay_study/results_real_all_datasets_parquet",
        "replay_dir": "experiments/results/label_delay_study/results_replay_stats_real",
        "reeval_output": "experiments/label_delay_analysis/outputs/real_reevaluation_gmean_report.txt",
        "overhead_output": "experiments/label_delay_analysis/outputs/real_oversampler_vs_bare_overhead_report.txt",
        "consolidated_output": "experiments/label_delay_analysis/outputs/consolidated/real_consolidated_report.txt",
        "plot_dir": "experiments/label_delay_analysis/outputs/plots/real",
        "expected_pairs": 270,
        "metrics_csv": "real_plot_metrics_by_cell.csv",
        "plot_stems": [
            "real_delay_effect_refined_gmean",
            "real_arrival_vs_refined_gmean",
            "real_delay_effect_refined_R0",
            "real_delay_effect_refined_R1",
            "real_heatmap_refined_gmean",
            "real_pareto_overhead_vs_refined_gmean",
        ],
        "standalone_parquet_folder": "experiments/results/label_delay_study/results_real_all_datasets_parquet",
        "standalone_replay_folder": "experiments/results/label_delay_study/results_replay_stats_real",
        "track_title": "REAL",
        "pareto_title": "Real Pareto-optimality flags",
        "pareto_subtitle": "Mean n_replayed and refined G-mean across datasets; Y marks Pareto-optimal cells per delay.",
        "pareto_delay_labeler": lambda value: f"delta={value:g}%",
    }


def _shorten(text: str | None, limit: int = 220) -> str:
    if text is None:
        return "<missing>"
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _first_diff(expected: str, actual: str) -> tuple[int, str | None, str | None] | None:
    for line_no, (exp_line, act_line) in enumerate(
        zip_longest(expected.splitlines(), actual.splitlines(), fillvalue=None),
        start=1,
    ):
        if exp_line != act_line:
            return line_no, exp_line, act_line
    return None


def _append_error(errors: list[str], message: str) -> None:
    if len(errors) < MAX_ERRORS:
        errors.append(message)
    elif len(errors) == MAX_ERRORS:
        errors.append(f"Further errors omitted after {MAX_ERRORS} findings.")


def _validate_text_report(
    *,
    label: str,
    expected_text: str,
    actual_path: Path,
    errors: list[str],
) -> None:
    if not actual_path.exists():
        _append_error(errors, f"{label}: missing file {actual_path}")
        return

    actual_text = actual_path.read_text(encoding="utf-8")
    if expected_text == actual_text:
        print(f"  [OK] {label}")
        return

    diff = _first_diff(expected_text, actual_text)
    if diff is None:
        _append_error(errors, f"{label}: content differs but no line-level diff was found")
        return

    line_no, expected_line, actual_line = diff
    _append_error(
        errors,
        "\n".join(
            [
                f"{label}: mismatch at line {line_no}",
                f"  expected: {_shorten(expected_line)}",
                f"  actual:   {_shorten(actual_line)}",
            ]
        ),
    )


def _build_pareto_section(track: str, root: Path, config: dict[str, object]) -> str:
    plot_dir = root / str(config["plot_dir"])
    csv_path = plot_dir / str(config["metrics_csv"])
    metrics = pd.read_csv(csv_path)
    return section_pareto_overhead_vs_refined_gmean(
        metrics,
        title=str(config["pareto_title"]),
        subtitle=str(config["pareto_subtitle"]),
        delay_labeler=config["pareto_delay_labeler"],
    )


def _validate_track(track: str, root: Path, errors: list[str], check_plots: bool) -> None:
    config = _track_config(track)
    reeval_module = config["reeval_module"]
    overhead_module = config["overhead_module"]

    parquet_dir = root / str(config["parquet_dir"])
    replay_dir = root / str(config["replay_dir"])
    plot_dir = root / str(config["plot_dir"])

    print(f"Validating {track} track...")

    pairs = reeval_module.discover_pairs(parquet_dir)
    expected_pairs = int(config["expected_pairs"])
    if len(pairs) != expected_pairs:
        _append_error(
            errors,
            f"{track}: expected {expected_pairs} re-evaluation pairs, found {len(pairs)}",
        )
    else:
        print(f"  [OK] {track}: discovered {len(pairs)} re-evaluation pairs")

    track_error_count = len(errors)
    valid_pairs = []
    results = []
    for pair in pairs:
        arrival, merged = reeval_module.load_and_dedupe(pair["arrival_path"], pair["refined_path"])
        valid_pairs.append(pair)
        results.append(reeval_module.cell_metrics(merged, n_total_arrival=len(arrival)))

        refined_raw = pd.read_parquet(pair["refined_path"])

        if arrival["t_arrival"].duplicated().any():
            _append_error(
                errors,
                f"{track}: duplicate t_arrival values in {pair['arrival_path']}",
            )

        deduped = (
            refined_raw.sort_values(["instance_id", "t_refinement"])
            .groupby("instance_id", as_index=False)
            .last()
        )

        expected_unique = int(refined_raw["instance_id"].nunique())
        if len(deduped) != expected_unique:
            _append_error(
                errors,
                f"{track}: dedup row count mismatch in {pair['refined_path']} (expected {expected_unique}, got {len(deduped)})",
            )

        if deduped["instance_id"].duplicated().any():
            _append_error(
                errors,
                f"{track}: dedup still contains duplicate instance_id values in {pair['refined_path']}",
            )

        expected_latest = refined_raw.groupby("instance_id", as_index=True)["t_refinement"].max().sort_index()
        kept_latest = deduped.set_index("instance_id")["t_refinement"].sort_index()
        try:
            pd.testing.assert_series_equal(
                kept_latest,
                expected_latest,
                check_names=False,
                check_dtype=False,
            )
        except AssertionError as exc:
            _append_error(
                errors,
                f"{track}: latest-refinement check failed for {pair['refined_path']}: {exc}",
            )

        merged_check = deduped.merge(
            arrival[["t_arrival", "true_class"]],
            on="t_arrival",
            how="left",
        )
        if merged_check["true_class"].isna().any():
            _append_error(
                errors,
                f"{track}: unmatched refined rows after merge in {pair['refined_path']}",
            )

        if len(merged_check) != len(deduped):
            _append_error(
                errors,
                f"{track}: merge dropped rows unexpectedly in {pair['refined_path']}",
            )

    if len(errors) == track_error_count:
        print(f"  [OK] {track}: latest-refinement dedup invariant verified on {len(pairs)} pairs")

    expected_reeval = reeval_module.build_report(str(config["standalone_parquet_folder"]), valid_pairs, results)
    _validate_text_report(
        label=f"{track}: standalone re-evaluation report",
        expected_text=expected_reeval,
        actual_path=root / str(config["reeval_output"]),
        errors=errors,
    )

    expected_overhead = overhead_module.build_report(
        str(config["standalone_parquet_folder"]),
        str(config["standalone_replay_folder"]),
    )
    _validate_text_report(
        label=f"{track}: oversampler-vs-bare report",
        expected_text=expected_overhead,
        actual_path=root / str(config["overhead_output"]),
        errors=errors,
    )

    pareto_section = _build_pareto_section(track, root, config)
    expected_reeval_consolidated = reeval_module.build_report(str(root / str(config["parquet_dir"])), valid_pairs, results)
    expected_overhead_consolidated = overhead_module.build_report(
        str(root / str(config["parquet_dir"])),
        str(root / str(config["replay_dir"])),
    )
    expected_consolidated = "\n".join(
        [
            "=" * 100,
            f"CONSOLIDATED DELAY-ANALYSIS REPORT — {config['track_title']}",
            "=" * 100,
            f"Re-evaluation source: {root / str(config['parquet_dir'])}",
            f"Oversampler-overhead source: {root / str(config['parquet_dir'])} and {root / str(config['replay_dir'])}",
            "This report bundles coverage, per-cell metrics, Q1, Q2 DiD, oversampler-vs-bare-with-overhead,",
            "and Pareto-optimality flags for the track.",
            "=" * 100,
            "",
            "[Re-evaluation]",
            expected_reeval_consolidated.strip(),
            "",
            "[Oversampler-vs-bare-with-overhead]",
            expected_overhead_consolidated.strip(),
            "",
            "[Pareto-optimality flags]",
            pareto_section.strip(),
            "",
        ]
    ).rstrip() + "\n"
    _validate_text_report(
        label=f"{track}: consolidated report",
        expected_text=expected_consolidated,
        actual_path=root / str(config["consolidated_output"]),
        errors=errors,
    )

    if check_plots:
        if not plot_dir.exists():
            _append_error(errors, f"{track}: missing plot directory {plot_dir}")
        else:
            csv_path = plot_dir / str(config["metrics_csv"])
            if not csv_path.exists():
                _append_error(errors, f"{track}: missing plot metrics CSV {csv_path}")
            else:
                df = pd.read_csv(csv_path)
                if len(df) != len(pairs):
                    _append_error(
                        errors,
                        f"{track}: plot metrics CSV row count mismatch in {csv_path} (expected {len(pairs)}, got {len(df)})",
                    )
                else:
                    print(f"  [OK] {track}: plot metrics CSV has {len(df)} rows")

            missing_plots = []
            for stem in config["plot_stems"]:
                for ext in ("pdf", "png"):
                    path = plot_dir / f"{stem}.{ext}"
                    if not path.exists() or path.stat().st_size == 0:
                        missing_plots.append(path)
            if missing_plots:
                for path in missing_plots:
                    _append_error(errors, f"{track}: missing or empty plot artifact {path}")
            else:
                print(f"  [OK] {track}: plot artifacts are present")


def main() -> int:
    args = parse_args()
    root = repo_root_from_here()
    os.chdir(root)

    tracks = ["synthetic", "real"] if args.track == "both" else [args.track]
    errors: list[str] = []

    for track in tracks:
        _validate_track(track, root, errors, check_plots=not args.skip_plots)

    if errors:
        print()
        print("Validation failed:")
        for error in errors[:MAX_ERRORS]:
            print(f"- {error}")
        return 1

    print()
    print("All delay-analysis reports, plot artifacts, and dedup checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())