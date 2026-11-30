# Streaming Oversampling under Label Delay and Concept Drift

Research code accompanying our paper on streaming binary classification of imbalanced
data streams under the joint pressure of **label delay** and **concept drift**. The
Java side is a fork of [MOA](https://moa.cms.waikato.ac.nz/) (the VFC‑SMOTE oversampler
and related imbalanced‑learning classes), driven by a set of experiment "runners";
the Python side parses the per‑instance prediction tables into per‑cell metrics,
figures, and statistical tests.

## 1. Project scope

This paper benchmarks 15 streaming binary classifiers — 6 bare learners (ARF, HAT, KNN,
NV, SWT, OzaBag) and 9 oversamplers (CSMOTE, RB, OOB, UOB, plus VFCSMOTE paired with each
bare except OzaBag) — under the joint pressure of label delay, class imbalance, and
concept drift. The empirical scope covers 6 synthetic streams (SEA abrupt and gradual at
three imbalance ratios) at three delay‑to‑drift ratios ρ ∈ {0.25, 1.0, 2.0}, and 6 real
datasets (Covertype, CreditCard, Elec, Insects‑Abrupt‑imbalanced, KDDCup, PAKDD) at three
delay levels δ ∈ {0.1%, 0.5%, 1.0%}. For every (stream, learner, delay) cell, G‑mean is
measured both at arrival time and after a K = 100 re‑evaluation window, and the two are
analysed along four research questions: whether delay degrades arrival G‑mean (**RQ1**),
whether re‑evaluation recovers the loss (**RQ2**), whether oversampling adds a marginal
contribution beyond re‑evaluation via Difference‑in‑Differences (**RQ3**, with two‑sided
Wilcoxon signed‑rank tests), and which complete configurations are Pareto‑optimal in
refined G‑mean against replay overhead (**RQ4**).

The analytical lens is a two‑channel decomposition: a *recovery channel* (re‑evaluation,
available to any learner at zero replay cost) and a *minority‑coverage channel*
(oversampling, paid for in replayed instances). The framework predicts when oversampling
adds value over re‑evaluation as a function of drift density, minority‑class learnability
(the joint of imbalance ratio and feature‑conditional separability), and delay relative
to K. Experiments are implemented in Java on MOA/CapyMOA; analysis and plotting in Python
over Parquet/CSV outputs on Windows. The repository ships the experimental runners, raw
per‑instance prediction tables, the extraction scripts that parse run reports into per‑cell
CSVs, the analysis scripts that run the Wilcoxon and Pareto computations, and the plotting
script that emits both per‑(dataset, metric) figures and a long‑format CSV of
apples‑to‑apples Δ values computed on the refinable subset.

## 2. Methods & datasets at a glance

### Classifiers (15)

As wired in the experiment runners (`src/main/java/moa/tasks/`):

| Group | Learners |
|---|---|
| **Bare (6)** | `ARF` (AdaptiveRandomForest), `HAT` (HoeffdingAdaptiveTree), `KNN` (kNN), `NV` (NaiveBayes), `OzaBag`, `SWT` (TemporallyAugmentedClassifier over ARF) |
| **Oversamplers (9)** | `CSMOTE`, `RB` (RebalanceStream), `OOB` (Online Over‑Bagging), `UOB` (Online Under‑Bagging), and `VFCSMOTE_{ARF, HAT, KNN, NV, SWT}` (VFC‑SMOTE paired with each bare learner except OzaBag) |

The imbalanced‑learning classifiers are implemented **in this repo** under
`src/main/java/moa/classifiers/`: `VFCSMOTE`, `CSMOTE`, `RebalanceStream`, `OOB`, `UOB`
(plus `ImprovedOOB`/`ImprovedUOB`, histogram‑based Hoeffding trees, and supporting
observers). The bare learners (`ARF`, `HAT`, `kNN`, `NaiveBayes`, `OzaBag`,
`TemporallyAugmentedClassifier`) come from the MOA dependency. Under delay, `SWT` enables
`TemporallyAugmentedClassifier.labelDelayOption`, so it falls back to predicted labels
when the true label has not yet arrived (instead of using a label it cannot have).

Per‑learner oversampling cost is read back through
`getCumulativeSyntheticsGenerated()` (VFC‑SMOTE / CSMOTE / RebalanceStream) and
`getCumulativeResampledInstances()` (OOB / UOB); ARF and the bare learners report 0.

### Synthetic streams

SEA streams in ARFF, 100,000 instances each, drift centred at step 50,000:

| Property | Value |
|---|---|
| Families | `sea_*` (abrupt) and `seaG_*` (gradual) |
| Imbalance ratios | 1:9, 2:8, 3:7 (filenames `sea_1,9.arff`, `sea_2,8.arff`, `sea_3,7.arff`, …) |
| Drift protocol | abrupt: reset metrics at t = 50,000; gradual: suppress metrics t ∈ [45,000, 55,000), reset at t = 55,000 |
| Drift width W | 10,000 (used by the ρ delay policy: Δ = round(ρ·W)) |
| Delay ratios ρ | 0.25, 1.0, 2.0 (plus ρ = 0 synchronous baseline in the delay runner) |

> The stream/folder arrays in the runners also contain the `sine_*` family, a 4:6 ratio,
> and three drift‑type folders (`P.y. cd`, `P.x_y. cd`, `P.y_x. cd`); the canonical runs
> use the SEA subset above. Re‑enable the others by uncommenting entries in the runner's
> `STREAMS` / `DRIFT_FOLDERS` arrays.

### Real datasets

ARFF files, sizes as declared in the runner registries:

| Name | File | Instances |
|---|---|---|
| Elec | `Elec.arff` | 45,312 |
| KDDCup | `KDDCup.arff` | 494,021 |
| PAKDD | `PAKDD.arff` | 50,000 |
| Covertype | `ForestCoverType.arff` | 581,012 |
| Insects | `INSECTS-abrupt_imbalanced.arff` | 355,275 |
| CreditCard | `creditcard.arff` | 284,807 |
| GMSC | `GMSC.arff` | 150,000 |
| AmazonEmployee | `amazon-employee.arff` | 32,769 |
| Census | `census.arff` | 299,284 |
| Poker | `poker-lsn-1-2vsAll.arff` | 359,999 |
| Spam | `SPAM.arff` | 9,324 |
| Twitter | `twitter.arff` | 9,090 |

The last six were added in the revision; their source and download link are listed in
`data/real/readme..txt`.

Delays are a percentage of stream size for fair cross‑dataset comparison:
δ ∈ {0.1%, 0.5%, 1.0%} (plus 0% baseline in the delay runner). The canonical
delay/re‑eval runners are wired to Covertype / Insects / CreditCard; the drift‑probe
covers all six; the archived `legacy/RunnerReal*` cover Elec / KDDCup / PAKDD.

> **The datasets are not shipped in this repository.** The runners read them from external
> absolute paths (see §5).

## 3. Repo layout

```
.
├── pom.xml                     Maven build (Java 11 target, MOA 2020.07.1, shade plugin)
├── LICENSE
├── src/main/java/moa/          MOA fork sources
│   ├── classifiers/            VFCSMOTE, CSMOTE, RebalanceStream, OOB/UOB (+ Improved),
│   │                           histogram Hoeffding trees & observers, EnsembleBaseLearner
│   └── tasks/                  Experiment entry points
│       ├── EvaluatePrequentialDelayedVFCSMOTE.java   MOA Task (CLI-runnable)
│       ├── Runner{Synthetic,Real}{Delay,Reeval}.java parameterised batch MOA tasks
│       ├── RunnerRealDriftDetectionHTADWIN.java      drift characterisation
│       ├── VFCSMOTE*Policy.java                      pluggable label-delay policies
│       └── legacy/             superseded runners, kept for provenance (not maintained)
└── scripts/                    Python analysis (see scripts/README.md, requirements.txt)
    ├── analysis/               delay-effect plots, Pareto, overhead, G-mean metrics, utils
    ├── extraction/             extract_rq3_real_datasets.py, extract_rq4_real_datasets.py
    ├── real/                   analyze_real*, analyze_rq3_real_datasets, recovery analyses
    ├── synthetic/              recovery & validation analyses
    └── transformation/         csv_to_arff.py, csv_to_parquet.py
```

The `moa.tasks.legacy` package holds earlier versions of the runners (e.g. `RunnerAll`,
`RunnerValidation`, `RunnerReal`) that were superseded by the canonical set in §6. They
still compile but are not part of the current experimental pipeline.

## 4. Setup & build

**Prerequisites**

- **JDK 11** or newer (the project compiles to the Java 11 release target).
- **Maven 3.6+**.

Maven resolves **MOA 2020.07.1** (`nz.ac.waikato.cms.moa:moa`) and its transitive
dependencies automatically — there is nothing to install by hand.

**Build the shaded jar**

```bash
mvn clean package
```

This produces a self‑contained ("fat") jar at **`target/echo-1.0.0.jar`** (manifest main
class `moa.DoTask`), with MOA and all dependencies shaded in. The `original-echo-1.0.0.jar`
alongside it is the thin pre‑shade jar and can be ignored.

> Build warnings about "overlapping classes/resources" come from MOA's large dependency
> tree and are expected; a successful build ends in `BUILD SUCCESS`.

**Python analysis** (optional, for processing the outputs):

```bash
pip install -r scripts/requirements.txt
```

## 5. Run & test

### Quick smoke test — the MOA Task (no code edits needed)

`EvaluatePrequentialDelayedVFCSMOTE` is the only CLI‑invokable task. It runs a single
prequential (test‑then‑train) evaluation with a pluggable label‑delay policy, configured
entirely from the command line via MOA's `DoTask`:

```bash
java -jar target/echo-1.0.0.jar \
  "EvaluatePrequentialDelayedVFCSMOTE \
     -l moa.classifiers.meta.imbalanced.VFCSMOTE \
     -s (ArffFileStream -f /path/to/sea_1,9.arff) \
     -p VFCSMOTENoDelayPolicy \
     -i 100000 -f 1000 -o out.csv"
```

To run under delay, swap the policy, e.g. `-p (VFCSMOTERhoDelayPolicy -r 1.0 -w 10000)`
(gradual streams) or `-p (VFCSMOTEFixedDelayPolicy -d 5000)` (abrupt streams).

**What a correct run looks like:** `out.csv` fills with one row every `-f` instances; the
columns `learning evaluation instances processed`, `delay delta (steps)`,
`pending queue size`, `metrics active`, followed by the evaluator's metric columns, all
populate with numbers. With a non‑zero delay policy, `pending queue size` tracks the
configured Δ; the evaluator scores each instance using the prediction made at arrival time.

### Full experiments — the batch runners

The `Runner*` classes are MOA tasks too (they `extend ClassificationMainTask`), so they take
all configuration from the command line — datasets, output directory, learner set, streams,
delays, and thread count are options; nothing is hardcoded. Invoke them through the jar just
like the task above. One invocation runs the whole (streams × learners × delays) matrix in
parallel, with checkpoint/resume:

```bash
java -jar target/echo-1.0.0.jar \
  "RunnerSyntheticDelay -d <dataRoot> -o <outputDir> -l ARF;VFCSMOTE_ARF -r 0.0;1.0"
```

Common options (omit them to use the paper-scope defaults):

| Option | Meaning |
|---|---|
| `-d` / `-o` | data root / output directory |
| `-l` | learner keys, `;`-separated (e.g. `ARF;VFCSMOTE_ARF`) |
| `-s` | streams (synthetic) or datasets (real), `;`-separated |
| `-r` | delays — `rhos` (synthetic) or `deltaPercents` (real), `;`-separated |
| `-t` | worker threads |
| `-k` | re-evaluation interval K (re-eval tasks only) |

List options are **semicolon**-separated, because SEA/SINE ARFF filenames embed a comma in
the imbalance ratio (`sea_1,9.arff`). Each runner also keeps a `static main()`, so it can
still be launched from an IDE (`java -cp target/echo-1.0.0.jar moa.tasks.RunnerSyntheticDelay`)
using the same defaults.

**The datasets are not bundled.** The option defaults point at the original author paths
(`C:/Work/BUiD/VFC-SMOTE/...`); pass `-d`/`-o` to point at your local ARFF files and a
writable output directory.

**What a correct run looks like:** the runner prints a per‑cell progress line
(`[ n/total ] LEARNER | dataset | ρ/δ …`) and writes one CSV per (stream, learner, delay)
cell. For the oversamplers, the **`n_replayed` column in the `__replayStats.csv`** output
is non‑zero — i.e. the synthesized‑instance count populates — confirming oversampling was
actually exercised (it stays 0 for ARF and the bare learners).

## 6. Experiments reference (canonical tasks)

| Task (`moa.tasks.*`) | What it runs | RQ | Synthetic / Real | Outputs |
|---|---|---|---|---|
| `EvaluatePrequentialDelayedVFCSMOTE` | One configurable prequential run with a pluggable delay policy; CLI via `DoTask`. The reusable evaluation harness behind the batch runners. | RQ1 | either (any ARFF) | one metrics CSV (`-o`) |
| `RunnerSyntheticDelay` | Synthetic delay sweep over SEA streams × 15 learners × ρ; logs per‑release events (`t_arrival, t_release, true_class, pred_class`) and cumulative synthetic/resample counts. | RQ1 (feeds RQ3) | Synthetic | `…__rho{ρ}.csv` + `…__replayStats.csv` |
| `RunnerSyntheticReeval` | Adds the K = 100 re‑evaluation window on synthetic streams: re‑predicts pending instances as the model updates during the delay. Skips ρ = 0. | RQ2 (feeds RQ3) | Synthetic | `…__refined.csv` (`instance_id, t_arrival, t_refinement, arrival_pred, refined_pred, delta_t`) |
| `RunnerRealDelay` | Real‑dataset delay sweep (δ% of stream size) × 15 learners; per‑release events + replay counts. Robust, set‑based resume checkpoint. | RQ1, RQ3 | Real | `…__delta{δ}pct.csv` + `…__replayStats.csv` |
| `RunnerRealReeval` | K = 100 re‑evaluation on real datasets; refined predictions only (arrival/replay data come from `RunnerRealDelay`). Skips δ = 0. | RQ2, RQ3 | Real | `…__refined.csv` |
| `RunnerRealDriftDetectionHTADWIN` | Drift characterisation: a plain Hoeffding Tree probe with ADWIN on its 0/1‑loss stream counts change points and tracks windowed accuracy. No delay, no oversampling. | supports RQ3/RQ4 | Real | `drift_summary.csv`, `drift_events.csv`, `accuracy_trace.csv` |

The arrival‑time predictions (`RunnerSyntheticDelay` / `RunnerRealDelay`) and the refined
predictions (`RunnerSyntheticReeval` / `RunnerRealReeval`) are the two halves the Python
extraction/analysis scripts compare to answer RQ1–RQ4. Earlier runner variants live in
`moa.tasks.legacy` and are retained only for provenance.
