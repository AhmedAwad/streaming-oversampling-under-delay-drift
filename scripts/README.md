# Analysis Scripts — Streaming Oversampling Under Delay & Drift

Python analysis pipeline for the VFC-SMOTE delayed-label study.
Scripts consume CSV, Parquet, and text-report files produced by the Java runners
and output tables, plots, and statistical-test reports.

## Setup

```
pip install -r requirements.txt
```

Scripts in `analysis/` import each other by bare module name, so run them from
that subdirectory:

```
cd scripts/analysis
python build_consolidated_reports.py
```

Scripts in `synthetic/`, `real/`, `extraction/`, and `transformation/` are
self-contained and can be run from their own directory.

---

## `analysis/` — shared libraries and pipeline drivers

| File | Purpose |
|------|---------|
| `plotting_utils.py` | Shared utility library. Regex patterns for filename parsing, metric computation from Parquet arrival/refined pairs, replay-stats loading, G-mean helpers, heatmap/line/Pareto plotting functions, and learner colour/marker definitions. Imported by every plotting and validation script. |
| `analyze_oversampler_vs_bare_overhead.py` | **Synthetic track.** Compares each oversampler's G-mean against bare learners on synthetic streams and reports replay overhead (`n_replayed`). Reads Parquet arrival/refined pairs + replayStats CSVs; outputs a text report. |
| `analyze_oversampler_vs_bare_overhead_real.py` | **Real-dataset track.** Same overhead vs. G-mean comparison using percentage-based delay (delta) instead of rho. Reads real Parquet pairs and replay CSVs; outputs a per-dataset text report. |
| `analyze_reevaluation_gmean_metrics.py` | **Synthetic track.** Pooled Wilcoxon signed-rank analysis (Q1: per-method G-mean improvement; Q2: difference-in-differences to isolate the oversampling effect). Reads Parquet pairs; outputs a comprehensive statistical report. |
| `analyze_reevaluation_gmean_metrics_real.py` | **Real-dataset track.** Mirrors `analyze_reevaluation_gmean_metrics.py` but uses delta% naming and per-dataset comparisons. |
| `plot_delay_effect_synthetic.py` | Generates six publication plots for the synthetic track (delay effect, arrival vs. refined G-mean, R0, R1, heatmap, Pareto). Uses `plotting_utils` helpers. |
| `plot_delay_effect_real.py` | Same six plots for the real-dataset track. |
| `delay_effect_per_stream_v2.py` | Produces one PNG per (stream × metric) showing learner trajectories across delay values, plus a long-format CSV containing all metrics. Handles both synthetic (rho) and real (delta) naming. |
| `per_dataset_pareto.py` | Computes Pareto fronts (cost = `n_replayed`, benefit = refined G-mean) per dataset. Reads Parquet pairs and replay stats; outputs a text report and CSV. |
| `build_consolidated_reports.py` | Pipeline orchestrator. Assembles re-evaluation, overhead, and Pareto sections from both tracks into single consolidated text reports. Imports the four analysis modules above. |
| `validate_delay_analysis_outputs.py` | End-to-end validation driver. Checks report existence/contents, Parquet pair counts, plot artifacts, and dedup invariants for both tracks. |
| `sync_arrival_files.py` | Utility. Copies missing arrival CSV files into the refined folder based on the presence of `__refined.csv` counterparts. Supports dry-run mode. |

> ⚠️ **`delay_effect_per_stream_v2.py` clears its output folder on every run.**
> `main()` calls `shutil.rmtree(OUTPUT_DIR)` before writing, and `OUTPUT_DIR`
> depends only on `TRACK` (`results/figures/<track>/delay_effect/`) — **not** on
> `METRIC_SOURCE`. So running it for `METRIC_SOURCE = "arrival"` and then `"delta"`
> (or `"refined"`) under the same `TRACK` deletes the previous run's figures and CSV,
> even though their filenames differ by source. To keep several sources side by side,
> give each its own folder — e.g. `OUTPUT_DIR = RESULTS / "figures" / TRACK /
> "delay_effect" / METRIC_SOURCE` — or move the outputs out between runs. Different
> `TRACK` values are safe (they already write to separate subfolders).

---

## `synthetic/` — standalone synthetic-stream analysis

| File | Purpose |
|------|---------|
| `analyze_validation_v4.py` | Validates synthetic results against the paper baseline. Reads raw label-release events from `results_validation_v2/*.csv`, applies a sliding window (W = 50 000) to compute per-snapshot R0/R1/F1/G-mean, and compares rho = 0 results with Tables 2–4 from the paper. Outputs per-drift tables, paper comparison CSVs, Spearman rank correlation, and degradation plots. |
| `analyze_reevaluation_recovery_ground_truth_parquet.py` | Recovery analysis on Parquet data. Classifies each instance as recovery / regression / persistent error / stable correct, then runs per-stream Wilcoxon tests (Q1: per-learner improvement; Q2: DiD isolation). |
| `analyze_reevaluation_recovery.py` | Early one-off recovery analysis for a single synthetic stream (`sea_1,9`, rho = 1.0). Compares ARF vs. VFCSMOTE_ARF on prediction changes, temporal stability, and refinement distributions. Generates three PNG plots. |

---

## `real/` — standalone real-dataset analysis

| File | Purpose |
|------|---------|
| `analyze_validation_v5.py` | Real-dataset counterpart of `synthetic/analyze_validation_v4.py`. Reads raw label-release events from `results_real_v2/*.csv`, applies the same sliding-window protocol, and validates learner rankings on Elec, KDDCup, and PAKDD. Includes a vectorised O(n) cumsum implementation for the window loop. |
| `analyze_real.py` | Label-delay effect analysis for real datasets using fixed-count delay (rho-style). Computes R0, R1, F1, G-mean per learner/delay and outputs degradation tables and heatmap plots. |
| `analyze_real_cpt.py` | Variant of `analyze_real.py` using percentage-based delay (0.1 %, 0.5 %, 1.0 % of stream length). Replicates the full metric pipeline with updated delta parsing. |
| `analyze_real_pct_detailed_plots.py` | Focused on percentage-delay real datasets; generates detailed per-dataset, per-metric figures. |
| `analyze_rq3_real_datasets.py` | Runs pooled Wilcoxon signed-rank tests on DiD values extracted from the real re-evaluation report (`rq3_cells.csv`). Groups by (oversampler, base learner) pair and tests whether the median DiD differs from zero; outputs CSV and printed results. |
| `analyze_reevaluation_recovery_ground_truth.py` | CSV-based recovery analysis (predecessor to the Parquet version in `synthetic/`). Loads arrival/refined CSV pairs, classifies instances, and runs Wilcoxon + DiD tests. |

---

## `extraction/` — report-to-CSV data extraction

| File | Purpose |
|------|---------|
| `extract_rq3_real_datasets.py` | Parses the Q2 (DiD) section of the real re-evaluation text report using regex. Extracts per-cell (oversampler, base learner, dataset, delta) DiD values with eligibility flags and writes `rq3_cells.csv` for downstream statistical testing. |
| `extract_rq4_real_datasets.py` | Builds per-cell Pareto input by joining G-mean from the re-evaluation report with `n_replayed` from the overhead report. Outputs `rq4_cells.csv` with refined G-mean and overhead for all (dataset, learner, delta) cells. |

---

## `transformation/` — format conversion utilities

| File | Purpose |
|------|---------|
| `csv_to_parquet.py` | Batch CSV → Parquet converter. Supports zstd/snappy/gzip compression, integer downcasting, row-group sizing, and optional deletion of source files. Scans a root directory recursively. |
| `csv_to_arff.py` | Converts Covertype, Insects, and Credit Card datasets from CSV to MOA-ready ARFF format. Applies dataset-specific binarisation rules. |

---

## `revision/` — analysis for the revised paper

These scripts produce every table and figure of the revision (`results/tables/revision/`,
`results/figures/revision/`). They replace the V1 folders above for the revised results; the V1 scripts are kept
unchanged.

### From runner output to results: three steps

1. **Run the experiments** with the MOA tasks in `src/main/java/moa/tasks/` (see the main `README.md`, section 5).
   Each runner writes, per run, one result CSV plus `__costStats.csv` (and `__replayStats.csv` for delay runs) and a
   `checkpoint.log` per output folder.
2. **Transform**: convert each output folder to Parquet with the verified converter.
   ```
   python scripts/revision/convert/convert_results.py <folder> [--delete-verified]
   ```
   It converts the result CSVs only, checks the row count of every Parquet file against its CSV, and leaves the
   `costStats` / `replayStats` files and `checkpoint.log` as they are. A run counts as complete in the analysis only
   if its `costStats` file exists, so the partial files of a failed run are ignored automatically.
3. **Analyse** with the scripts below.

### Where the scripts look for the data

The data root is the environment variable `REVISION_ROOT`; if it is not set, the folder `revision_results/` in the
repository root (ignored by git). Folder names expected under the root:

| Folder | Content | Produced by |
|---|---|---|
| `real_delay/` | real streams, delay runs (Parquet) | `RunnerRealDelay` |
| `real_reeval/` | real streams, re-evaluation runs (`__refined` Parquet) | `RunnerRealReeval` |
| `syn_delay/`, `syn_reeval/` | synthetic streams (Parquet) | `RunnerSyntheticDelay`, `RunnerSyntheticReeval` |
| `syn_delay_hat/`, `syn_reeval_hat/` | matched-base runs on synthetic streams, read as CSV (do not delete the CSVs) | same runners, learner `CSMOTE_HAT` |
| `analysis/mem_budget_real*.csv` | memory-probe readings | `RunnerMemoryProbe` |
| `latency_creditcard/` | per-instance step times | `RunnerLatencyProbe` |
| `real_error_drift/` | error-drift probe (`drift_summary.csv`, `drift_events.csv`) | `RunnerRealDriftDetectionHTADWIN` |
| `real_prior_drift/` | label-stream change probe (`prior_drift_*.csv`) | `RunnerRealPriorDriftADWIN` |
| `real_candidates/profiles/` | the same two probes for the six added data sets, and `combined_profile.csv` | the two probes, then `plot_candidate_profiles.py` |
| `analysis/` | caches written by the scripts | — |

`real_final.py` also reads the additional folder names under which our own runs were split over several machines
(listed at the top of the script as `DELAY_DIRS` / `REEVAL_DIRS`); if all runs are in `real_delay/` and
`real_reeval/` nothing has to be changed. File names must keep the runner's pattern
`<dataset>__<learner>__delta<X>pct__seed<N>[__refined]`.

### Run order and outputs

| # | Script | Needs | Writes |
|---|---|---|---|
| 1 | `analyze_reeval_revision.py --track synthetic` | `syn_delay`, `syn_reeval` | `analysis/reeval_synthetic_cell_metrics.parquet` |
| 2 | `synthetic_final.py` | step 1, `syn_*` folders | `synthetic_*` tables and figures |
| 3 | `real_final.py [--rebuild]` | `real_delay*`, `real_reeval*` | `real_levels*`, `real_rq1_tests`, `real_rq2_tests`, `real_gain_*`, `real_did`, `real_cost_*`, `real_pareto_counts`, `real_coverage_*` |
| 4 | `real_framework.py` | step 3, drift profiles | `real_framework_{axes,spearman,rule}` |
| 5 | `real_framework_prefix.py [--rebuild]` | step 3 inputs | `real_framework_prefix_{spearman,rules}` |
| 6 | `real_pilot_length.py [--rebuild]` | step 3 inputs | `real_pilot_{lengths,per_dataset,validity_*}` |
| 7 | `real_pilot_reeval_check.py` | step 6 | `real_pilot_reeval_check` |
| 8 | `real_delay_vs_drift.py` | steps 3 and 5 | `real_delay_vs_drift` |
| 9 | `memory_analysis.py [files...]` | memory-probe CSVs | `real_memory_*` tables, `real_memory_growth` figure |
| 10 | `real_drift_memory.py` | steps 3 and 9, prior-drift summaries | `real_drift_memory_*` |
| 11 | `latency_analysis.py [folder]` | `latency_creditcard/` | `real_latency_creditcard*` tables and figure |
| 12 | `plot_decision_flow.py` | nothing | `real_decision_flow` figure |

Steps 3, 5 and 6 read every result file once and keep a cache under `analysis/`; without `--rebuild` they start from
the cache. `io_revision.py` holds the shared file-name parsing and loading. The profile figures
(`plot_stream_profiles.py`, `plot_drift_density.py`, `plot_candidate_profiles.py`) are independent of the steps above.

`exploratory/` holds earlier scripts that are not behind any number in the paper (see its own README).

### Environment

Python 3.11 or later with `scripts/requirements.txt`. All scripts are run from the repository root or from
`scripts/revision/`; none takes machine-specific paths.
