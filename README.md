# Streaming Oversampling under Label Delay and Concept Drift

Research code accompanying our paper on streaming binary classification of imbalanced
data streams under the joint pressure of **label delay** and **concept drift**. The
Java side is a fork of [MOA](https://moa.cms.waikato.ac.nz/) (the VFC‑SMOTE oversampler
and related imbalanced‑learning classes), driven by a set of experiment "runners";
the Python side parses the per‑instance prediction tables into per‑cell metrics,
figures, and statistical tests.

## 1. Project scope

The study asks when oversampling helps on imbalanced data streams whose labels arrive late and whose
concept drifts. It compares 15 stream learners: 6 plain learners (ARF, HAT, KNN, NB, SWT, OzaBag) and
9 oversamplers (VFC-SMOTE on five base learners, C-SMOTE on ARF and on HAT, OOB, UOB), each oversampler
against its own base learner. RebalanceStream was also run but stayed inactive and is left out of the
comparisons.

The streams are 12 synthetic ones (SEA and SINE, abrupt and gradual, three drifts each, class ratios
1:9, 2:8 and 3:7) at delay-to-drift ratios ρ ∈ {0.25, 1.0, 2.0}, and 12 real ones at delays
δ ∈ {0.1%, 0.5%, 1.0%} of the stream length, each with a no-delay run. Randomised learners are repeated
with ten seeds. For every (stream, learner, delay, seed) cell the whole-stream G-mean is computed twice:
on the prediction issued when the instance arrives, and on the prediction made again when its label is
released (re-evaluation).

Five research questions organise the analysis:

| | Question | Where in the paper |
|---|---|---|
| **RQ1** | How does label delay affect accuracy, and does the effect depend on the delay relative to the duration of a drift? | 5.1, 5.2 |
| **RQ2** | Does re-evaluation recover the accuracy lost to delay? | 5.1, 5.2 |
| **RQ3** | Does oversampling improve on its base learner, and is the improvement the same at arrival as after re-evaluation? | 5.1, 5.2 |
| **RQ4** | What does oversampling cost in processing time, memory and per-instance latency? | 5.1, 5.3 |
| **RQ5** | Can the benefit of oversampling be predicted from properties of a stream that can be measured in advance, without running an oversampler? | 5.4 |

The Java side is built on MOA and holds the experiment runners and probes; the Python side
(`scripts/revision/`) turns their outputs into every table and figure of the paper. The supplementary
material the paper refers to as S1–S10 is indexed in [`SUPPLEMENT.md`](SUPPLEMENT.md).

## 2. Methods & datasets at a glance

### Classifiers (15)

As wired in the experiment runners (`src/main/java/moa/tasks/`):

| Group | Learners |
|---|---|
| **Plain (6)** | `ARF` (AdaptiveRandomForest), `HAT` (HoeffdingAdaptiveTree), `KNN` (kNN), `NV` (NaiveBayes, NB in the paper), `OzaBag`, `SWT` (TemporallyAugmentedClassifier over ARF) |
| **Oversamplers (9)** | `VFCSMOTE_{ARF, HAT, KNN, NV, SWT}` (VFC‑SMOTE on each plain learner except OzaBag), `CSMOTE` (C‑SMOTE on its default base, ARF), `CSMOTE_HAT` (C‑SMOTE on HAT), `OOB` (Online Over‑Bagging), `UOB` (Online Under‑Bagging) |
| **Inactive** | `RB`, `RB_HAT` (RebalanceStream): run, but generated no instances; excluded from the comparisons |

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

Twelve multi-drift streams in ARFF, 100,000 instances each, written by `GenerateMultiDriftStream`
(`data/synthetic_multidrift/`):

| Property | Value |
|---|---|
| Generators | SEA and SINE |
| Drift profile | abrupt (`sea_*`, `sine_*`) and gradual (`seaG_*`, `sineG_*`), three drifts per stream |
| Class ratios | 1:9, 2:8, 3:7 (filenames `sea_1,9.arff`, `sineG_3,7.arff`, …), fixed along the stream |
| Delay | ρ ∈ {0.25, 1.0, 2.0} times the drift width W = 10,000, plus the no-delay run ρ = 0 |

The single-drift SEA streams of the first version are still in `data/synthetic/`; the paper does not
use them.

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

Delays are a percentage of the stream length, so that streams of different length are comparable:
δ ∈ {0.1%, 0.5%, 1.0%}, plus the no-delay run. All runners and probes cover the twelve streams.

> **Most stream files are not shipped in this repository** (size). `Elec.arff`, `PAKDD.arff` and the
> single-drift SEA files are; the others are obtained from the sources in `data/real/readme..txt`, and the
> multi-drift synthetic streams are regenerated with `GenerateMultiDriftStream`. Pass their location to
> the runners with `-d` (see §5).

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
│       ├── GenerateMultiDriftStream.java             writes the multi-drift synthetic streams
│       ├── RunnerMemoryProbe.java                    model size and buffer along a stream (RQ4)
│       ├── RunnerLatencyProbe.java                   time of every single instance (RQ4)
│       ├── RunnerRealDriftDetectionHTADWIN.java      drift characterisation (error drifts)
│       ├── RunnerRealPriorDriftADWIN.java            changes in the label stream (class prior)
│       ├── VFCSMOTE*Policy.java                      pluggable label-delay policies
│       └── legacy/             superseded runners, kept for provenance (not maintained)
├── SUPPLEMENT.md               index of the supplementary material S1–S10
├── results/tables/revision/    every table of the paper and the supplement (CSV, LaTeX)
├── results/figures/revision/   every figure of the paper and the supplement
└── scripts/                    Python analysis (see scripts/README.md, requirements.txt)
    ├── revision/               analysis of the paper: tables, tests and figures for RQ1–RQ5
    ├── analysis/               delay-effect plots, Pareto, overhead, G-mean metrics, utils
    ├── extraction/             extract_rq3_real_datasets.py, extract_rq4_real_datasets.py
    ├── real/                   analyze_real*, analyze_rq3_real_datasets, recovery analyses
    ├── synthetic/              recovery & validation analyses
    └── transformation/         csv_to_arff.py, csv_to_parquet.py
```

`scripts/revision/` is the pipeline behind the paper; the other script folders belong to the first
version and are kept for provenance.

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
| `-S` | random seeds, `;`-separated (the paper uses `1;2;3;4;5;6;7;8;9;10`); learners without randomness are run once |
| `-t` | worker threads |
| `-k` | ignored; kept for compatibility. Re-evaluation happens once per instance, when its label is released |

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

| Task (`moa.tasks.*`) | What it runs | RQ | Track | Outputs |
|---|---|---|---|---|
| `GenerateMultiDriftStream` | Writes a SEA or SINE stream with several abrupt or gradual drifts and a fixed class ratio. | setup | Synthetic | one ARFF file |
| `EvaluatePrequentialDelayedVFCSMOTE` | One configurable prequential run with a pluggable delay policy; CLI via `DoTask`. | RQ1 | either | one metrics CSV (`-o`) |
| `RunnerSyntheticDelay`, `RunnerRealDelay` | Delay sweep over streams × learners × delays × seeds. Records, for every instance, the prediction issued at arrival, and the CPU time of the run. | RQ1, RQ3, RQ4 (time) | Synthetic, Real | one CSV per cell + `…__replayStats.csv`, `…__costStats.csv` |
| `RunnerSyntheticReeval`, `RunnerRealReeval` | The same sweep with re-evaluation: each instance is predicted again when its label is released. | RQ2, RQ3, RQ5 | Synthetic, Real | `…__refined.csv` per cell |
| `RunnerMemoryProbe` | Model size and number of buffered instances along each real stream, under a 1 GB budget. | RQ4 (memory) | Real | size readings per learner and stream |
| `RunnerLatencyProbe` | Time of every single instance under the delay protocol; one learner and one delay per JVM. | RQ4 (latency) | Real | windowed and per-step latency CSVs |
| `RunnerRealDriftDetectionHTADWIN` | A Hoeffding tree with ADWIN on its error stream counts change points. No delay, no oversampling. | RQ5 (drift density) | Real | `drift_summary.csv`, `drift_events.csv`, `accuracy_trace.csv` |
| `RunnerRealPriorDriftADWIN` | ADWIN on the label stream, as C-SMOTE uses it, and the buffer that follows from it. No learner. | RQ4, RQ5 | Real | `prior_drift_*.csv` |

From these outputs the scripts in `scripts/revision/` compute the tables, tests and figures
(`scripts/README.md` gives the order). RQ5 needs no run of its own: the pilot recall of a plain learner
and the later gain of an oversampler are both read from the re-evaluation outputs. Earlier runner
variants live in `moa.tasks.legacy` and are retained only for provenance.
