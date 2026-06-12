from __future__ import annotations

from plotting_utils import (
    compute_metrics_for_pairs,
    attach_replay_stats,
    LEARNERS,
    discover_real_pairs,
    load_real_replay_stats,
    plot_arrival_vs_refined_gmean,
    plot_delay_effect_line,
    plot_heatmap_refined_gmean,
    plot_pareto_overhead_vs_refined_gmean,
    print_grid_sanity,
    real_delay_label,
    repo_root_from_here,
    setup_plot_style,
    write_metrics_csv,
)

REAL_DATASETS = ["Elec", "KDDCup", "PAKDD", "Covertype", "CreditCard", "Insects"]
EXPECTED_DELAYS = [0.1, 0.5, 1.0]
OUTPUT_PREFIX = "real"


def main() -> None:
    setup_plot_style()
    root = repo_root_from_here()
    parquet_dir = root / "experiments/results/label_delay_study/results_real_all_datasets_parquet"
    replay_dir = root / "experiments/results/label_delay_study/results_replay_stats_real"
    out_dir = root / "experiments/label_delay_analysis/outputs/plots/real"

    pairs = discover_real_pairs(parquet_dir)

    print_grid_sanity(
        pairs,
        track_name="Real",
        entity_label="dataset",
        expected_entities=REAL_DATASETS,
        expected_delays=EXPECTED_DELAYS,
        expected_count=len(REAL_DATASETS) * len(EXPECTED_DELAYS) * len(LEARNERS),
    )

    print("Computing real metrics from Parquet files...")
    metrics = compute_metrics_for_pairs(pairs, restrict_refined_to_arrival_support=True)
    replay = load_real_replay_stats(replay_dir)
    metrics = attach_replay_stats(metrics, replay)
    write_metrics_csv(metrics, out_dir / "real_plot_metrics_by_cell.csv")

    subtitle = "Metrics computed on the full real dataset collection."

    plot_delay_effect_line(
        metrics,
        metric="Gmean",
        y_label="Mean refined G-mean",
        title="Real Delay Effect: Refined G-mean",
        subtitle=subtitle,
        out_dir=out_dir,
        stem=f"{OUTPUT_PREFIX}_delay_effect_refined_gmean",
        delay_labeler=real_delay_label,
    )
    plot_arrival_vs_refined_gmean(
        metrics,
        title="Real Arrival vs Refined G-mean",
        subtitle=subtitle,
        out_dir=out_dir,
        stem=f"{OUTPUT_PREFIX}_arrival_vs_refined_gmean",
        delay_labeler=real_delay_label,
    )
    plot_delay_effect_line(
        metrics,
        metric="R0",
        y_label="Mean refined R0",
        title="Real Delay Effect: Refined R0",
        subtitle=subtitle,
        out_dir=out_dir,
        stem=f"{OUTPUT_PREFIX}_delay_effect_refined_R0",
        delay_labeler=real_delay_label,
    )
    plot_delay_effect_line(
        metrics,
        metric="R1",
        y_label="Mean refined R1",
        title="Real Delay Effect: Refined R1",
        subtitle=subtitle,
        out_dir=out_dir,
        stem=f"{OUTPUT_PREFIX}_delay_effect_refined_R1",
        delay_labeler=real_delay_label,
    )
    plot_heatmap_refined_gmean(
        metrics,
        title="Real Refined G-mean Heatmap",
        subtitle=subtitle,
        out_dir=out_dir,
        stem=f"{OUTPUT_PREFIX}_heatmap_refined_gmean",
        delay_labeler=real_delay_label,
    )
    plot_pareto_overhead_vs_refined_gmean(
        metrics,
        title="Real Replay Overhead vs Refined G-mean",
        subtitle="One panel per delay; points are learner means across Elec, KDDCup, PAKDD, Covertype, CreditCard, and Insects.",
        out_dir=out_dir,
        stem=f"{OUTPUT_PREFIX}_pareto_overhead_vs_refined_gmean",
        delay_labeler=real_delay_label,
    )

    print(f"Real plotting complete. Outputs are under {out_dir}")


if __name__ == "__main__":
    main()
