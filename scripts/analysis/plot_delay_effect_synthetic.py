from __future__ import annotations

from plotting_utils import (
    compute_metrics_for_pairs,
    attach_replay_stats,
    discover_synthetic_pairs,
    load_synthetic_replay_stats,
    plot_arrival_vs_refined_gmean,
    plot_delay_effect_line,
    plot_heatmap_refined_gmean,
    plot_pareto_overhead_vs_refined_gmean,
    print_grid_sanity,
    repo_root_from_here,
    setup_plot_style,
    synthetic_delay_label,
    write_metrics_csv,
)


EXPECTED_STREAMS = [
    "sea_1,9",
    "sea_2,8",
    "sea_3,7",
    "seaG_1,9",
    "seaG_2,8",
    "seaG_3,7",
]
EXPECTED_DELAYS = [0.25, 1.0, 2.0]


def main() -> None:
    setup_plot_style()
    root = repo_root_from_here()
    parquet_dir = root / "experiments/results/label_delay_study/results_all_rhos_parquet"
    replay_dir = root / "experiments/results/label_delay_study/results_replay_stats_synthetic"
    out_dir = root / "experiments/label_delay_analysis/outputs/plots/synthetic"

    pairs = discover_synthetic_pairs(parquet_dir)
    print_grid_sanity(
        pairs,
        track_name="Synthetic",
        entity_label="stream",
        expected_entities=EXPECTED_STREAMS,
        expected_delays=EXPECTED_DELAYS,
        expected_count=270,
    )

    print("Computing synthetic metrics from Parquet files...")
    metrics = compute_metrics_for_pairs(pairs)
    replay = load_synthetic_replay_stats(replay_dir)
    metrics = attach_replay_stats(metrics, replay)
    write_metrics_csv(metrics, out_dir / "synthetic_plot_metrics_by_cell.csv")

    subtitle = "Mean across 6 synthetic streams; metrics computed on the refinable subset."

    plot_delay_effect_line(
        metrics,
        metric="Gmean",
        y_label="Mean refined G-mean",
        title="Synthetic Delay Effect: Refined G-mean",
        subtitle=subtitle,
        out_dir=out_dir,
        stem="synthetic_delay_effect_refined_gmean",
        delay_labeler=synthetic_delay_label,
    )
    plot_arrival_vs_refined_gmean(
        metrics,
        title="Synthetic Arrival vs Refined G-mean",
        subtitle=subtitle,
        out_dir=out_dir,
        stem="synthetic_arrival_vs_refined_gmean",
        delay_labeler=synthetic_delay_label,
    )
    plot_delay_effect_line(
        metrics,
        metric="R0",
        y_label="Mean refined R0",
        title="Synthetic Delay Effect: Refined R0",
        subtitle=subtitle,
        out_dir=out_dir,
        stem="synthetic_delay_effect_refined_R0",
        delay_labeler=synthetic_delay_label,
    )
    plot_delay_effect_line(
        metrics,
        metric="R1",
        y_label="Mean refined R1",
        title="Synthetic Delay Effect: Refined R1",
        subtitle=subtitle,
        out_dir=out_dir,
        stem="synthetic_delay_effect_refined_R1",
        delay_labeler=synthetic_delay_label,
    )
    plot_heatmap_refined_gmean(
        metrics,
        title="Synthetic Refined G-mean Heatmap",
        subtitle=subtitle,
        out_dir=out_dir,
        stem="synthetic_heatmap_refined_gmean",
        delay_labeler=synthetic_delay_label,
    )
    plot_pareto_overhead_vs_refined_gmean(
        metrics,
        title="Synthetic Replay Overhead vs Refined G-mean",
        subtitle="One panel per delay; points are learner means across synthetic streams.",
        out_dir=out_dir,
        stem="synthetic_pareto_overhead_vs_refined_gmean",
        delay_labeler=synthetic_delay_label,
    )

    print(f"Synthetic plotting complete. Outputs are under {out_dir}")


if __name__ == "__main__":
    main()
