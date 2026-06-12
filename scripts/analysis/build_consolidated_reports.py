#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import analyze_oversampler_vs_bare_overhead as synthetic_overhead
import analyze_oversampler_vs_bare_overhead_real as real_overhead
import analyze_reevaluation_gmean_metrics as synthetic_reeval
import analyze_reevaluation_gmean_metrics_real as real_reeval

from plotting_utils import (
    attach_replay_stats,
    compute_metrics_for_pairs,
    discover_real_pairs,
    discover_synthetic_pairs,
    load_real_replay_stats,
    load_synthetic_replay_stats,
    real_delay_label,
    repo_root_from_here,
    section_pareto_overhead_vs_refined_gmean,
    synthetic_delay_label,
)


TRACKS = {
    "synthetic": {
        "reeval_module": synthetic_reeval,
        "overhead_module": synthetic_overhead,
        "parquet_dir": "experiments/results/label_delay_study/results_all_rhos_parquet",
        "replay_dir": "experiments/results/label_delay_study/results_replay_stats_synthetic",
        "output_file": "synthetic_consolidated_report.txt",
        "pareto_delay_labeler": lambda value: f"rho={value:g}",
        "delay_labeler": synthetic_delay_label,
        "track_title": "SYNTHETIC",
        "reeval_title": "Synthetic re-evaluation report",
        "overhead_title": "Synthetic oversampler-vs-bare report",
        "pareto_title": "Synthetic Pareto-optimality flags",
        "pareto_subtitle": "Mean n_replayed and refined G-mean across synthetic streams; Y marks Pareto-optimal cells per delay.",
    },
    "real": {
        "reeval_module": real_reeval,
        "overhead_module": real_overhead,
        "parquet_dir": "experiments/results/label_delay_study/results_real_all_datasets_parquet",
        "replay_dir": "experiments/results/label_delay_study/results_replay_stats_real",
        "output_file": "real_consolidated_report.txt",
        "pareto_delay_labeler": lambda value: f"delta={value:g}%",
        "delay_labeler": real_delay_label,
        "track_title": "REAL",
        "reeval_title": "Real re-evaluation report",
        "overhead_title": "Real oversampler-vs-bare report",
        "pareto_title": "Real Pareto-optimality flags",
        "pareto_subtitle": "Mean n_replayed and refined G-mean across datasets; Y marks Pareto-optimal cells per delay.",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build consolidated delay-analysis reports for the synthetic and real tracks."
    )
    parser.add_argument(
        "--track",
        choices=("synthetic", "real", "both"),
        default="both",
        help="Which track report(s) to build.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for consolidated reports (default: experiments/label_delay_analysis/outputs/consolidated).",
    )
    return parser.parse_args()


def _load_revaluation_report(track: str, root: Path) -> tuple[str, Path]:
    config = TRACKS[track]
    module = config["reeval_module"]
    parquet_dir = root / config["parquet_dir"]

    pairs = module.discover_pairs(parquet_dir)

    valid_pairs = []
    results = []
    for pair in pairs:
        arrival, merged = module.load_and_dedupe(pair["arrival_path"], pair["refined_path"])
        valid_pairs.append(pair)
        results.append(module.cell_metrics(merged, n_total_arrival=len(arrival)))

    report = module.build_report(parquet_dir, valid_pairs, results)
    return report, parquet_dir


def _load_overhead_report(track: str, root: Path) -> tuple[str, Path, Path]:
    config = TRACKS[track]
    module = config["overhead_module"]
    parquet_dir = root / config["parquet_dir"]
    replay_dir = root / config["replay_dir"]
    report = module.build_report(parquet_dir, replay_dir)
    return report, parquet_dir, replay_dir


def _build_pareto_section(track: str, root: Path) -> str:
    config = TRACKS[track]
    parquet_dir = root / config["parquet_dir"]
    replay_dir = root / config["replay_dir"]

    if track == "synthetic":
        pairs = discover_synthetic_pairs(parquet_dir)
        metrics = compute_metrics_for_pairs(pairs)
        replay = load_synthetic_replay_stats(replay_dir)
    else:
        pairs = discover_real_pairs(parquet_dir)
        metrics = compute_metrics_for_pairs(pairs, restrict_refined_to_arrival_support=True)
        replay = load_real_replay_stats(replay_dir)

    metrics = attach_replay_stats(metrics, replay)
    return section_pareto_overhead_vs_refined_gmean(
        metrics,
        title=config["pareto_title"],
        subtitle=config["pareto_subtitle"],
        delay_labeler=config["pareto_delay_labeler"],
    )


def build_consolidated_report(track: str, root: Path) -> str:
    config = TRACKS[track]
    reeval_report, parquet_dir = _load_revaluation_report(track, root)
    overhead_report, _, _ = _load_overhead_report(track, root)
    pareto_section = _build_pareto_section(track, root)

    lines = [
        "=" * 100,
        f"CONSOLIDATED DELAY-ANALYSIS REPORT — {config['track_title']}",
        "=" * 100,
        f"Re-evaluation source: {parquet_dir}",
        f"Oversampler-overhead source: {root / config['parquet_dir']} and {root / config['replay_dir']}",
        "This report bundles coverage, per-cell metrics, Q1, Q2 DiD, oversampler-vs-bare-with-overhead,",
        "and Pareto-optimality flags for the track.",
        "=" * 100,
        "",
        "[Re-evaluation]",
        reeval_report.strip(),
        "",
        "[Oversampler-vs-bare-with-overhead]",
        overhead_report.strip(),
        "",
        "[Pareto-optimality flags]",
        pareto_section.strip(),
        "",
    ]
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    args = parse_args()
    root = repo_root_from_here()
    output_dir = Path(args.output_dir) if args.output_dir else root / "experiments/label_delay_analysis/outputs/consolidated"
    output_dir.mkdir(parents=True, exist_ok=True)

    tracks = ["synthetic", "real"] if args.track == "both" else [args.track]
    for track in tracks:
        report = build_consolidated_report(track, root)
        output_path = output_dir / TRACKS[track]["output_file"]
        output_path.write_text(report, encoding="utf-8")
        print(f"Wrote consolidated report: {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())