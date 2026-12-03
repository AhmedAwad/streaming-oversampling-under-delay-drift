# Supplementary material

Supplement to *"When Does Oversampling Help? Imbalanced Data Streams Under Label Delay and Concept Drift"*.
The paper refers to the items below as **S1–S10**. Every table is given as CSV and, where a typeset version exists,
as LaTeX (`.tex`, same name). All files are produced by the scripts in [`scripts/revision/`](scripts/revision/)
(see [`scripts/README.md`](scripts/README.md) for how to regenerate them).

Tables are in [`results/tables/revision/`](results/tables/revision/), figures in
[`results/figures/revision/`](results/figures/revision/).

Learner names in the files: `NV` = naive Bayes (NB in the paper), `VFCSMOTE_X` = VFC-SMOTE on base learner X,
`CSMOTE` = C-SMOTE on its default base (ARF), `CSMOTE_HAT` = C-SMOTE on HAT, `RB` / `RB_HAT` = RebalanceStream
(inactive, excluded from the comparisons in the paper).

## S1. Stream profiles (paper: Section 4.1, Table 1)

| File | Content |
|---|---|
| `figures/revision/stream_profiles/stream_profile_all.pdf` | Minority arrival, error drifts and label-stream changes along each of the twelve real streams |
| `figures/revision/stream_profiles/stream_profile_<dataset>.pdf` | The same, one figure per stream |
| `figures/revision/drift_density.png`, `figures/revision/real_candidates_profile.png` | Drift density of the six original and the six added streams |
| `tables/revision/real_framework_axes.csv` | Per stream: instances, error drifts and label-stream changes per 1,000 instances, minority share, learnability, best learner |

## S2. Synthetic streams (paper: Section 5.1, Table 2, Figures 1–3)

| File | Content |
|---|---|
| `synthetic_levels` | G-mean at arrival and after re-evaluation, and their difference, per learner and delay-to-drift ratio |
| `synthetic_rq1_tests` | Loss from no delay to the largest delay per learner (Wilcoxon, Holm) |
| `synthetic_rq2_tests` | Re-evaluation gain per learner and delay (Wilcoxon, Holm) |
| `rq2_per_learner.csv` | Re-evaluation gain tested once per learner on its mean over the delays, synthetic and real tracks (the test quoted in the paper) |
| `synthetic_loss_by_drift_profile.csv` | Loss under delay on abrupt against gradual streams at the same delay, over the six matched pairs |
| `gain_at_arrival_by_delay.csv` | Gain of each oversampler over its base on the predictions issued at arrival, per delay, synthetic and real tracks |
| `synthetic_did` | Gain lost at arrival for each oversampler against its base: its gain after re-evaluation minus its gain at arrival, also called the difference-in-differences (27 cells, with intervals) |
| `synthetic_level_gain` | Gain of each oversampler over its base after re-evaluation, time ratio to the base, replay ratio |
| `synthetic_pareto` | Re-evaluated G-mean, replay ratio, mean time per instance and Pareto status per learner and delay |

## S3. Real streams: delay loss and re-evaluation (paper: Section 5.2, Table 3)

| File | Content |
|---|---|
| `real_levels_common` | G-mean at arrival and after re-evaluation per learner and delay, mean over the eleven streams that every learner completed (Table 3 of the paper) |
| `real_levels_amazonemployee.csv` | The same levels on AmazonEmployee, the stream left out of that mean |
| `figures/revision/real_levels_by_dataset.pdf` | G-mean at arrival against the delay, one panel per stream |
| `real_levels`, `real_levels_by_dataset` | G-mean at arrival and after re-evaluation per learner and delay; per dataset |
| `real_rq1_tests` | Loss from no delay to 1% per learner; `p_holm_active` is the correction over the 15 active learners used in the paper |
| `real_rq2_tests`, `real_dG_by_dataset` | Re-evaluation gain per learner and delay (45 active cells); per dataset. The per-learner test is in `rq2_per_learner.csv` (S2) |
| `real_coverage_delay`, `real_coverage_reeval` | Number of completed runs per dataset and learner |

## S4. Real streams: oversampler against its base (paper: Section 5.2, Table 4)

| File | Content |
|---|---|
| `real_gain_arrival`, `real_gain_arrival_by_dataset` | Each oversampler against its base at arrival, on all streams both completed: gain, datasets won and lost, tests, effect size, wins/ties/losses per dataset-by-delay cell; per dataset |
| `real_gain_refined`, `real_gain_refined_by_dataset` | The same after re-evaluation |
| `real_level_gain_common.csv` | Gain after re-evaluation and time ratio on the eleven streams that every learner completed (gain and time columns of Table 3) |
| `real_did` | Gain lost at arrival (difference-in-differences) per pair and delay (27 cells) |
| `real_did_intervals.csv` | The same with 95% intervals, as drawn in the paper's figure of the gain lost at arrival (`figures/revision/gain_lost_synthetic.pdf`, `figures/revision/gain_lost_real.pdf`) |
| `real_reeval_base_vs_oversampler` | Re-evaluated base learner against the oversampler at arrival |
| `gain_at_arrival_by_delay.csv` | Gain at arrival per delay (also listed under S2) |

## S5. Real streams: mean cost (paper: Section 5.3, Table 4)

| File | Content |
|---|---|
| `real_cost_ratio`, `real_cost_ratio_by_dataset` | Mean CPU time per instance relative to the base learner; per dataset |
| `real_cost_ms_per_instance` | Mean CPU time per instance per learner and dataset |
| `real_pareto_counts` | Number of datasets on which each learner is Pareto-optimal in time and G-mean |
| `real_pareto_common.csv` | Re-evaluated G-mean, replay ratio and relative time per learner over the eleven common streams (the accuracy-against-cost figure) |

## S6. Memory (paper: Section 5.3, Table 5, Figure 4)

| File | Content |
|---|---|
| `real_memory_peak` | Peak model size for all 15 learners on the 12 streams, instances reached, peak buffer, budget status |
| `real_memory_long.csv` | Every size reading along every stream |
| `real_drift_memory_csmote.csv`, `real_drift_memory_trees.csv`, `real_drift_memory_spearman.csv` | C-SMOTE's buffer against the longest change-free stretch; growth of tree-based models against drift density |

## S7. Per-instance latency on CreditCard (paper: Section 5.3, Figure 5)

| File | Content |
|---|---|
| `real_latency_creditcard` | Median, percentiles, mean and longest step per learner; steps above one second and their share of the total time |
| `real_latency_creditcard_runs.csv` | The same per learner and delay, with the positions of the long steps |

## S8. What predicts the benefit of oversampling (paper: Section 5.4)

| File | Content |
|---|---|
| `real_framework_spearman` | Gain of each oversampler against drift density, minority share and learnability |
| `real_framework_prefix_spearman.csv` | Learnability on a 10% or 20% pilot against the gain on the rest of the stream, for three proxies and two outcome definitions |
| `real_pilot_lengths.csv`, `real_pilot_per_dataset.csv` | Pilot length in share of the stream, instances per class, instances and drift intervals |
| `real_pilot_recall_vs_gain.csv` | Minority-class recall of OzaBag on a pilot of 200 instances per class and the gain of OOB on the rest of the stream, per dataset |
| `real_pilot_reeval_check.csv` | Pilot scored with re-evaluated predictions against predictions made at arrival, per dataset and delay |
| `real_pilot_validity_minority100.csv`, `real_pilot_validity_share10.csv` | How long a choice made on the pilot stays valid along the stream |
| `real_delay_vs_drift.csv` | Delay loss, choice of base learner and oversampling gain against drift density |

## S9. Decision rules (paper: Section 5.4, last paragraph)

| File | Content |
|---|---|
| `real_framework_rule.csv` | The three-branch rule of the previous version with fixed thresholds |
| `real_framework_prefix_rules.csv` | Regret of single defaults, pilot-based selection and the two- and three-branch rules; leave-one-dataset-out and original-six to added-six |

## S10. Variability over seeds (paper: Section 5.2)

| File | Content |
|---|---|
| `real_seed_variability.csv`, `synthetic_seed_variability.csv` | Mean and standard deviation over seeds of the G-mean at arrival and after re-evaluation, per stream, learner and delay, with the number of seeds |
| `real_seed_variability_summary.csv`, `synthetic_seed_variability_summary.csv` | Per learner: median and largest standard deviation over seeds |
| `real_gain_seed_variability.csv` | Gain of each oversampler over its base learner per dataset: mean and standard deviation over seeds and delays |
