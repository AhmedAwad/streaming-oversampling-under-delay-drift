package moa.tasks.legacy;

import moa.tasks.VFCSMOTELabelDelayPolicy;
import moa.tasks.VFCSMOTENoDelayPolicy;
import moa.tasks.VFCSMOTERhoDelayPolicy;
import moa.classifiers.Classifier;
import moa.classifiers.bayes.NaiveBayes;
import moa.classifiers.lazy.kNN;
import moa.classifiers.meta.AdaptiveRandomForest;
import moa.classifiers.meta.imbalanced.others.CSMOTE;
import moa.classifiers.meta.imbalanced.onlinebagging.OOB;
import moa.classifiers.meta.imbalanced.others.RebalanceStream;
import moa.classifiers.meta.imbalanced.onlinebagging.UOB;
import moa.classifiers.meta.imbalanced.VFCSMOTE;
import moa.classifiers.trees.HoeffdingAdaptiveTree;
import moa.core.InstanceExample;
import moa.core.Measurement;
import moa.evaluation.BasicClassificationPerformanceEvaluator;
import moa.streams.ArffFileStream;

import java.io.FileOutputStream;
import java.io.PrintStream;
import java.util.ArrayList;
import java.util.LinkedList;
import java.util.List;
import java.util.Queue;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * RunnerAll
 *
 * Parallel experiment runner for the VFC-SMOTE delayed label study.
 * Runs all combinations of:
 *   3 drift folders × 16 streams × 9 learners × 4 rho values = 1,728 runs
 *
 * Each run is an independent task — its own stream reader, classifier, evaluator,
 * and output file — so the thread pool has zero shared mutable state between tasks.
 *
 * Learners:
 *   ARF            — AdaptiveRandomForest baseline (no oversampling)
 *   OOB            — Online Over-Bagging
 *   UOB            — Online Under-Bagging
 *   CSMOTE         — Chunk-based SMOTE
 *   RB             — RebalanceStream
 *   VFCSMOTE_ARF   — VFC-SMOTE + AdaptiveRandomForest  ← replicates paper at rho=0
 *   VFCSMOTE_HAT   — VFC-SMOTE + HoeffdingAdaptiveTree
 *   VFCSMOTE_NV    — VFC-SMOTE + NaiveBayes
 *   VFCSMOTE_KNN   — VFC-SMOTE + kNN
 *
 * Delay policy:
 *   rho = 0.0  → VFCSMOTENoDelayPolicy  (synchronous — replicates paper exactly)
 *   rho > 0.0  → VFCSMOTERhoDelayPolicy (delta = round(rho × W))
 *
 * Memory note: each thread holds one fully instantiated classifier + stream.
 * ARF in particular can be large. If you run out of heap, either reduce N_THREADS
 * or launch with -Xmx<N>g (e.g. -Xmx16g in IntelliJ Run Configuration).
 *
 * To run: right-click → Run 'RunnerAll.main()'
 */
public class RunnerAll {

    // ── Paths ─────────────────────────────────────────────────────────────────

    static final String DATA_ROOT   =
            "C:/Work/BUiD/VFC-SMOTE/data/dataverse_files/Artificial Datasets/";
    static final String OUTPUT_ROOT =
            "C:/Work/BUiD/VFC-SMOTE/results/";

    // ── Experiment parameters ─────────────────────────────────────────────────

    static final int    INSTANCE_LIMIT   = 100_000;
    static final int    SAMPLE_FREQ      = 1_000;
    static final int    DRIFT_SUDDEN     = 50_000;  // reset point for sudden drift
    static final int    DRIFT_GRAD_START = 45_000;  // suppress metrics from here
    static final int    DRIFT_GRAD_END   = 55_000;  // reset + resume from here
    static final int    DRIFT_WIDTH_W    = 10_000;  // W for RhoDelayPolicy

    // VFC-SMOTE paper parameters (Section 4)
    static final int    MIN_SIZE_ALLOWED = 100;
    static final double PERC_CORR_CLASS  = 1.0;

    // ── Parallelism ───────────────────────────────────────────────────────────

    // Use all available cores. Reduce to e.g. availableProcessors()/2 if heap
    // pressure is an issue when many ARF instances run simultaneously.
    static final int N_THREADS = Runtime.getRuntime().availableProcessors();

    // ── Dataset matrix ────────────────────────────────────────────────────────

    static final String[] DRIFT_FOLDERS = {
            "P.y. cd",
            "P.x_y. cd",
            "P.y_x. cd",
    };

    // {filename, isSuddenDrift}
    static final Object[][] STREAMS = {
            {"sea_1,9.arff",   true},
            {"sea_2,8.arff",   true},
            {"sea_3,7.arff",   true},
            {"sea_4,6.arff",   true},
            {"seaG_1,9.arff",  false},
            {"seaG_2,8.arff",  false},
            {"seaG_3,7.arff",  false},
            {"seaG_4,6.arff",  false},
            {"sine_1,9.arff",  true},
            {"sine_2,8.arff",  true},
            {"sine_3,7.arff",  true},
            {"sine_4,6.arff",  true},
            {"sineG_1,9.arff", false},
            {"sineG_2,8.arff", false},
            {"sineG_3,7.arff", false},
            {"sineG_4,6.arff", false},
    };

    static final double[] RHO_VALUES = {0.0, 0.25, 1.0, 2.0};

    // ── Learner factory interface ─────────────────────────────────────────────

    @FunctionalInterface
    interface LearnerFactory {
        Classifier create();
    }

    // ── Learner registry: {name, factory} ─────────────────────────────────────
    //
    // VFCSMOTE_ARF with rho=0 is the paper-replication condition.
    // All other entries are either baselines or ablations under delay.

    static final Object[][] LEARNERS = {
            {"ARF",          (LearnerFactory) RunnerAll::makeARF         },
            {"OOB",          (LearnerFactory) RunnerAll::makeOOB         },
            {"UOB",          (LearnerFactory) RunnerAll::makeUOB         },
            {"CSMOTE",       (LearnerFactory) RunnerAll::makeCSmote      },
            {"RB",           (LearnerFactory) RunnerAll::makeRB          },
            {"VFCSMOTE_ARF", (LearnerFactory) RunnerAll::makeVFCSMOTE_ARF},
            {"VFCSMOTE_HAT", (LearnerFactory) RunnerAll::makeVFCSMOTE_HAT},
            {"VFCSMOTE_NV",  (LearnerFactory) RunnerAll::makeVFCSMOTE_NV },
            {"VFCSMOTE_KNN", (LearnerFactory) RunnerAll::makeVFCSMOTE_KNN},
    };

    // ── Learner factories ─────────────────────────────────────────────────────

    static Classifier makeARF() {
        return new AdaptiveRandomForest();
    }

    static Classifier makeOOB() {
        return new OOB();
    }

    static Classifier makeUOB() {
        return new UOB();
    }

    static Classifier makeCSmote() {
        return new CSMOTE();
    }

    static Classifier makeRB() {
        return new RebalanceStream();
    }

    /** Shared VFCSMOTE builder — base=null means leave default (ARF). */
    static VFCSMOTE makeVFCSMOTE(Classifier base) {
        VFCSMOTE v = new VFCSMOTE();
        v.minSizeAllowedOption.setValue(MIN_SIZE_ALLOWED);
        v.percentageCorrectlyClassifiedOption.setValue(PERC_CORR_CLASS);
        // thresholdOption           → 0.5     (paper default, keep as-is)
        // driftDetectionMethodOption → ADWIN -a 1e-5 (paper default, keep as-is)
        if (base != null) {
            v.baseLearnerOption.setCurrentObject(base);
        }
        return v;
    }

    // VFCSMOTE_ARF: default base learner is already ARF — leave untouched so it
    // exactly replicates the paper configuration at rho=0.
    static Classifier makeVFCSMOTE_ARF() { return makeVFCSMOTE(null);                      }
    static Classifier makeVFCSMOTE_HAT() { return makeVFCSMOTE(new HoeffdingAdaptiveTree()); }
    static Classifier makeVFCSMOTE_NV()  { return makeVFCSMOTE(new NaiveBayes());            }
    static Classifier makeVFCSMOTE_KNN() { return makeVFCSMOTE(new kNN());                   }

    // ── Main ──────────────────────────────────────────────────────────────────

    public static void main(String[] args) throws Exception {

        new java.io.File(OUTPUT_ROOT).mkdirs();

        int totalRuns = DRIFT_FOLDERS.length
                      * STREAMS.length
                      * LEARNERS.length
                      * RHO_VALUES.length;           // 3 × 16 × 9 × 4 = 1,728

        AtomicInteger completed = new AtomicInteger(0);
        long wallStart = System.currentTimeMillis();

        System.out.printf("=== RunnerAll ===%n");
        System.out.printf("  Total runs : %d%n", totalRuns);
        System.out.printf("  Threads    : %d%n", N_THREADS);
        System.out.printf("  Output     : %s%n%n", OUTPUT_ROOT);

        ExecutorService pool = Executors.newFixedThreadPool(N_THREADS);
        List<Future<?>> futures = new ArrayList<>(totalRuns);

        for (String driftFolder : DRIFT_FOLDERS) {
            for (Object[] streamEntry : STREAMS) {
                final String  filename = (String)  streamEntry[0];
                final boolean isSudden = (boolean) streamEntry[1];
                final String  filePath = DATA_ROOT + driftFolder + "/" + filename;

                for (Object[] learnerDef : LEARNERS) {
                    final String         learnerName = (String)        learnerDef[0];
                    final LearnerFactory factory     = (LearnerFactory) learnerDef[1];

                    for (double rho : RHO_VALUES) {
                        final double _rho        = rho;
                        final String _folder     = driftFolder;
                        final String _file       = filename;
                        final boolean _sudden    = isSudden;
                        final String  _path      = filePath;
                        final String  _lname     = learnerName;

                        futures.add(pool.submit(() -> {

                            // ── Each task owns all its objects exclusively ──
                            Classifier learner = factory.create();

                            VFCSMOTELabelDelayPolicy policy;
                            if (_rho == 0.0) {
                                policy = new VFCSMOTENoDelayPolicy();
                            } else {
                                VFCSMOTERhoDelayPolicy rhoP = new VFCSMOTERhoDelayPolicy();
                                rhoP.rhoOption.setValue(_rho);
                                rhoP.driftWidthOption.setValue(DRIFT_WIDTH_W);
                                policy = rhoP;
                            }

                            // Output file encodes all three axes: folder, stream, learner, rho
                            String outFile = OUTPUT_ROOT
                                    + _folder.replace(".", "_").replace(" ", "_") + "__"
                                    + _file.replace(".arff", "")                 + "__"
                                    + _lname                                     + "__"
                                    + ("rho" + _rho).replace(".", "p")
                                    + ".csv";

                            int done = completed.incrementAndGet();
                            synchronized (System.out) {
                                System.out.printf("[%4d/%d] %-12s | %-20s | %-15s | rho=%.2f%n",
                                        done, totalRuns, _lname,
                                        _folder, _file.replace(".arff", ""), _rho);
                            }

                            try {
                                runExperiment(_path, _sudden, _lname, learner, policy, outFile);
                            } catch (Exception e) {
                                synchronized (System.err) {
                                    System.err.printf("[ERROR] %s | %s | %s | rho=%.2f%n  %s%n",
                                            _folder, _file, _lname, _rho, e.getMessage());
                                    e.printStackTrace();
                                }
                            }
                        }));
                    }
                }
            }
        }

        pool.shutdown();
        pool.awaitTermination(Long.MAX_VALUE, TimeUnit.HOURS);

        long elapsed = (System.currentTimeMillis() - wallStart) / 1000;
        System.out.printf("%n=== All %d runs complete in %ds. Results: %s ===%n",
                totalRuns, elapsed, OUTPUT_ROOT);
    }

    // ── Single experiment run ─────────────────────────────────────────────────

    /**
     * Runs one prequential evaluation with the given learner and delay policy.
     *
     * The pending queue is the only mechanism that introduces delay:
     *   - prediction happens at arrival time t (before label is seen)
     *   - trainOnInstance is called only when releaseAt <= t
     *
     * This is identical to Runner.java except the learner is a generic Classifier,
     * enabling all nine algorithms to share the same evaluation harness.
     */
    static void runExperiment(String arffPath,
                              boolean isSudden,
                              String learnerName,
                              Classifier learner,
                              VFCSMOTELabelDelayPolicy delayPolicy,
                              String outputPath) throws Exception {

        ArffFileStream stream = new ArffFileStream(arffPath, -1);
        stream.prepareForUse();

        BasicClassificationPerformanceEvaluator evaluator =
                new BasicClassificationPerformanceEvaluator();

        learner.setModelContext(stream.getHeader());
        learner.prepareForUse();

        int driftReset      = isSudden ? DRIFT_SUDDEN     : -1;
        int driftResetStart = isSudden ? -1               : DRIFT_GRAD_START;
        int driftResetEnd   = isSudden ? -1               : DRIFT_GRAD_END;

        Queue<PendingEntry> pending     = new LinkedList<>();
        boolean metricsActive           = true;
        boolean headerWritten           = false;
        long    t                       = 0;
        long    resultsAfterReset       = 0;

        PrintStream out =
                new PrintStream(new FileOutputStream(outputPath, false));

        // ── Main stream loop ──────────────────────────────────────────────────
        while (stream.hasMoreInstances() && t < INSTANCE_LIMIT) {

            InstanceExample example = (InstanceExample) stream.nextInstance();
            t++;

            // Drift protocol — matches paper Section 4 exactly
            if (driftReset >= 0 && t == driftReset) {
                evaluator.reset();
                metricsActive = true;
                resultsAfterReset = 0;
            }
            if (driftResetStart >= 0 && t == driftResetStart) {
                metricsActive = false;
            }
            if (driftResetEnd >= 0 && t == driftResetEnd) {
                evaluator.reset();
                metricsActive = true;
                resultsAfterReset = 0;
            }

            // Predict at arrival time (no label visible yet)
            double[] votes = learner.getVotesForInstance(example.getData());
            pending.add(new PendingEntry(example, votes,
                    t + delayPolicy.getDelay(t)));

            // Release all labels due at or before this timestep
            while (!pending.isEmpty() && pending.peek().releaseAt <= t) {
                PendingEntry due = pending.poll();
                if (metricsActive) {
                    evaluator.addResult(due.example, due.votesAtArrival);
                    resultsAfterReset++;
                }
                learner.trainOnInstance(due.example);
            }

            // Periodic snapshot
            if (t % SAMPLE_FREQ == 0 && metricsActive
                    && resultsAfterReset >= SAMPLE_FREQ) {
                headerWritten = writeRow(out, headerWritten, t,
                        learnerName, delayPolicy, pending.size(), evaluator);
            }
        }

        // ── Flush remaining pending entries ───────────────────────────────────
        while (!pending.isEmpty()) {
            PendingEntry due = pending.poll();
            t++;
            if (metricsActive) {
                evaluator.addResult(due.example, due.votesAtArrival);
                resultsAfterReset++;
            }
            learner.trainOnInstance(due.example);

            if (t % SAMPLE_FREQ == 0 && metricsActive
                    && resultsAfterReset >= SAMPLE_FREQ) {
                headerWritten = writeRow(out, headerWritten, t,
                        learnerName, delayPolicy, pending.size(), evaluator);
            }
        }

        // Final snapshot with whatever remains in the evaluator
        if (metricsActive && resultsAfterReset >= SAMPLE_FREQ) {
            writeRow(out, headerWritten, t,
                    learnerName, delayPolicy, 0, evaluator);
        }

        out.close();
    }

    // ── CSV helper ────────────────────────────────────────────────────────────

    /**
     * Writes one CSV row (and the header on first call).
     * Adding `learner` as a column makes each CSV self-describing,
     * which simplifies concatenation and analysis in pandas / R.
     *
     * Returns true so callers can do: headerWritten = writeRow(...).
     */
    static boolean writeRow(PrintStream out,
                            boolean headerWritten,
                            long t,
                            String learnerName,
                            VFCSMOTELabelDelayPolicy delayPolicy,
                            int pendingSize,
                            BasicClassificationPerformanceEvaluator evaluator) {

        Measurement[] ms = evaluator.getPerformanceMeasurements();

        if (!headerWritten) {
            StringBuilder header = new StringBuilder("t,learner,rho,delta,pending_size");
            for (Measurement m : ms) header.append(",").append(m.getName());
            out.println(header);
        }

        double rhoVal = (delayPolicy instanceof VFCSMOTERhoDelayPolicy)
                ? ((VFCSMOTERhoDelayPolicy) delayPolicy).getRho() : 0.0;

        StringBuilder row = new StringBuilder();
        row.append(t).append(",")
           .append(learnerName).append(",")
           .append(rhoVal).append(",")
           .append(delayPolicy.getDelay(t)).append(",")
           .append(pendingSize);

        for (Measurement m : ms) {
            double val = m.getValue();
            row.append(",").append(
                    (!Double.isNaN(val) && !Double.isInfinite(val))
                            ? String.format("%.6f", val) : "");
        }
        out.println(row);
        return true;
    }

    // ── Pending entry ─────────────────────────────────────────────────────────

    static class PendingEntry {
        final InstanceExample example;
        final double[]        votesAtArrival;
        final long            releaseAt;

        PendingEntry(InstanceExample e, double[] v, long r) {
            this.example        = e;
            this.votesAtArrival = v;
            this.releaseAt      = r;
        }
    }
}
