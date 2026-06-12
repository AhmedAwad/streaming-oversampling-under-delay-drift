package moa.tasks.legacy;

import moa.tasks.VFCSMOTELabelDelayPolicy;
import moa.tasks.VFCSMOTENoDelayPolicy;
import moa.tasks.VFCSMOTERhoDelayPolicy;
import moa.classifiers.Classifier;
import moa.classifiers.bayes.NaiveBayes;
import moa.classifiers.lazy.kNN;
import moa.classifiers.meta.AdaptiveRandomForest;
import moa.classifiers.meta.TemporallyAugmentedClassifier;
import moa.classifiers.meta.imbalanced.others.CSMOTE;
import moa.classifiers.meta.imbalanced.onlinebagging.OOB;
import moa.classifiers.meta.imbalanced.others.RebalanceStream;
import moa.classifiers.meta.imbalanced.onlinebagging.UOB;
import moa.classifiers.meta.imbalanced.VFCSMOTE;
import moa.classifiers.trees.HoeffdingAdaptiveTree;
import moa.core.InstanceExample;
//import moa.core.InstancesHeader;
import moa.streams.ArffFileStream;
import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.Instances;
import com.yahoo.labs.samoa.instances.InstancesHeader;

import java.io.FileOutputStream;
import java.io.PrintStream;
import java.util.ArrayList;
import java.util.LinkedList;
import java.util.List;
import java.util.Queue;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * RunnerValidation
 *
 * Full parallel experiment runner with paper-correct metrics.
 *
 * Metrics computed directly from the confusion matrix — matching the VFC-SMOTE
 * paper (He & Garcia 2009 protocol) exactly:
 *
 *   R[1]  = TP / (TP + FN)          minority recall   (sensitivity)
 *   R[0]  = TN / (TN + FP)          majority recall   (specificity)
 *   F1[1] = 2TP / (2TP + FP + FN)   minority F1
 *   F1[0] = 2TN / (2TN + FN + FP)   majority F1
 *   GM    = sqrt(R[0] * R[1])        G-mean            ← primary paper metric
 *
 * Supplementary (paper excluded these but we log them for completeness):
 *   P[1]  = TP / (TP + FP)          minority precision
 *   P[0]  = TN / (TN + FN)          majority precision
 *
 * Raw counts (TP, TN, FP, FN) are also written to CSV so the analysis script
 * can aggregate correctly across streams without losing distributional info.
 *
 * All metrics are expressed as percentages (×100) matching paper Tables 2–4.
 *
 * Assumes binary classification: class 1 = minority (positive),
 *                                 class 0 = majority (negative).
 * This matches the SEA/SINE stream convention used in the paper.
 *
 * Evaluation protocol (Section 4 of VFC-SMOTE paper):
 *   Sudden drift  → reset CM at t = 50,000
 *   Gradual drift → suppress metrics t ∈ [45,000, 55,000), reset CM at t = 55,000
 *   Reported metrics are post-drift only (t > 50,000 sudden / t > 55,000 gradual)
 *
 * SWT note: TemporallyAugmentedClassifier has a built-in labelDelayOption flag.
 *   rho = 0 → flag OFF  → uses true labels in window (paper-exact replication)
 *   rho > 0 → flag ON   → falls back to predicted labels (honest delayed setting)
 * This is the scientifically correct choice: without the flag, SWT would use
 * labels it cannot possibly have yet, giving it an unfair advantage.
 *
 * Learners (10): ARF, OOB, UOB, CSMOTE, RB,
 *                VFCSMOTE_ARF, VFCSMOTE_HAT, VFCSMOTE_NV, VFCSMOTE_KNN, VFCSMOTE_SWT
 * Total runs: 3 folders × 16 streams × 10 learners × 4 rho = 1,920
 *
 * To run: right-click → Run 'RunnerValidation.main()'
 */
public class RunnerValidation {

    // ── Paths ─────────────────────────────────────────────────────────────────

    static final String DATA_ROOT   =
            "C:/Work/BUiD/VFC-SMOTE/data/dataverse_files/Artificial Datasets/";
    static final String OUTPUT_ROOT =
            "C:/Work/BUiD/VFC-SMOTE/results_validation/";

    // ── Experiment parameters ─────────────────────────────────────────────────

    static final int    INSTANCE_LIMIT   = 100_000;
    static final int    SAMPLE_FREQ      = 1_000;
    static final int    DRIFT_SUDDEN     = 50_000;
    static final int    DRIFT_GRAD_START = 45_000;
    static final int    DRIFT_GRAD_END   = 55_000;
    static final int    DRIFT_WIDTH_W    = 10_000;

    // VFC-SMOTE paper parameters (Section 4)
    static final int    MIN_SIZE_ALLOWED = 100;
    static final double PERC_CORR_CLASS  = 1.0;

    // ── Parallelism ───────────────────────────────────────────────────────────

    static final int N_THREADS = Runtime.getRuntime().availableProcessors();

    // ── Dataset matrix ────────────────────────────────────────────────────────

    static final String[] DRIFT_FOLDERS = {
            "P.y. cd",
            "P.x_y. cd",
            "P.y_x. cd",
    };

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

    // ── Learner factory ───────────────────────────────────────────────────────
    //
    // The `delayed` flag is passed through to every factory.
    // For all learners except VFCSMOTE_SWT it is ignored.
    // For VFCSMOTE_SWT it enables TemporallyAugmentedClassifier.labelDelayOption
    // so the classifier uses predicted labels instead of true labels when
    // the label has not yet arrived — the honest behaviour under delay.

    @FunctionalInterface
    interface LearnerFactory {
        Classifier create(boolean delayed);
    }

    // ── Learner registry ──────────────────────────────────────────────────────

    static final Object[][] LEARNERS = {
            {"ARF",          (LearnerFactory) (d) -> makeARF()           },
            {"OOB",          (LearnerFactory) (d) -> makeOOB()           },
            {"UOB",          (LearnerFactory) (d) -> makeUOB()           },
            {"CSMOTE",       (LearnerFactory) (d) -> makeCSmote()        },
            {"RB",           (LearnerFactory) (d) -> makeRB()            },
            {"VFCSMOTE_ARF", (LearnerFactory) (d) -> makeVFCSMOTE_ARF()  },
            {"VFCSMOTE_HAT", (LearnerFactory) (d) -> makeVFCSMOTE_HAT()  },
            {"VFCSMOTE_NV",  (LearnerFactory) (d) -> makeVFCSMOTE_NV()   },
            {"VFCSMOTE_KNN", (LearnerFactory) (d) -> makeVFCSMOTE_KNN()  },
            {"VFCSMOTE_SWT", (LearnerFactory)       RunnerValidation::makeVFCSMOTE_SWT},
    };

    // ── Learner factories ─────────────────────────────────────────────────────

    static Classifier makeARF()    { return new AdaptiveRandomForest(); }
    static Classifier makeOOB()    { return new OOB();                  }
    static Classifier makeUOB()    { return new UOB();                  }
    static Classifier makeCSmote() { return new CSMOTE();               }
    static Classifier makeRB()     { return new RebalanceStream();       }

    static VFCSMOTE makeVFCSMOTE(Classifier base) {
        VFCSMOTE v = new VFCSMOTE();
        v.minSizeAllowedOption.setValue(MIN_SIZE_ALLOWED);
        v.percentageCorrectlyClassifiedOption.setValue(PERC_CORR_CLASS);
        // thresholdOption            → 0.5       (paper default)
        // driftDetectionMethodOption → ADWIN 1e-5 (paper default)
        if (base != null) {
            v.baseLearnerOption.setCurrentObject(base);
        }
        return v;
    }

    // VFCSMOTE_ARF: leave base=null so the VFCSMOTE default (ARF) is used
    // unchanged — this is the paper-exact replication condition at rho=0.
    static Classifier makeVFCSMOTE_ARF() { return makeVFCSMOTE(null);                       }
    static Classifier makeVFCSMOTE_HAT() { return makeVFCSMOTE(new HoeffdingAdaptiveTree()); }
    static Classifier makeVFCSMOTE_NV()  { return makeVFCSMOTE(new NaiveBayes());            }
    static Classifier makeVFCSMOTE_KNN() { return makeVFCSMOTE(new kNN());                   }

    static Classifier makeVFCSMOTE_SWT(boolean delayed) {
        TemporallyAugmentedClassifier swt = new TemporallyAugmentedClassifier();
        // n=1 (default) — neither paper specifies a different window size
        // Use ARF as the SWT base learner to match the VFC-SMOTE paper setup
        swt.baseLearnerOption.setCurrentObject(new AdaptiveRandomForest());
        if (delayed) {
            // Enable graceful degradation: use predicted labels instead of
            // true labels when label has not yet arrived.
            // Without this, SWT would cheat by using labels it cannot have.
            swt.labelDelayOption.set();
        }
        return makeVFCSMOTE(swt);
    }

    // ── Main ──────────────────────────────────────────────────────────────────

    public static void main(String[] args) throws Exception {

        new java.io.File(OUTPUT_ROOT).mkdirs();

        int totalRuns = DRIFT_FOLDERS.length
                      * STREAMS.length
                      * LEARNERS.length
                      * RHO_VALUES.length;   // 3 × 16 × 10 × 4 = 1,920

        AtomicInteger completed = new AtomicInteger(0);
        long wallStart = System.currentTimeMillis();

        System.out.printf("=== RunnerValidation ===%n");
        System.out.printf("  Total runs : %d%n", totalRuns);
        System.out.printf("  Threads    : %d%n", N_THREADS);
        System.out.printf("  Metrics    : R[1], R[0], F1[1], F1[0], GM (paper) + P[1], P[0] (supplementary)%n");
        System.out.printf("  Output     : %s%n%n", OUTPUT_ROOT);

        ExecutorService pool = Executors.newFixedThreadPool(N_THREADS);
        List<Future<?>> futures = new ArrayList<>(totalRuns);

        for (String driftFolder : DRIFT_FOLDERS) {
            for (Object[] streamEntry : STREAMS) {
                final String  filename = (String)  streamEntry[0];
                final boolean isSudden = (boolean) streamEntry[1];
                final String  filePath = DATA_ROOT + driftFolder + "/" + filename;

                // ── Pre-load stream once — all tasks for this file share the
                // same read-only list, eliminating Weka I/O contention entirely.
                final PreloadedStream ps = loadStream(filePath);
                System.out.printf("  Loaded: %s (%d instances)%n",
                        filePath, ps.instances.size());

                for (Object[] learnerDef : LEARNERS) {
                    final String         learnerName = (String)        learnerDef[0];
                    final LearnerFactory factory     = (LearnerFactory) learnerDef[1];

                    for (double rho : RHO_VALUES) {
                        final double  _rho    = rho;
                        final String  _folder = driftFolder;
                        final String  _file   = filename;
                        final boolean _sudden = isSudden;
                        final String  _lname  = learnerName;

                        futures.add(pool.submit(() -> {

                            boolean delayed = _rho > 0.0;
                            Classifier learner = factory.create(delayed);

                            VFCSMOTELabelDelayPolicy policy;
                            if (_rho == 0.0) {
                                policy = new VFCSMOTENoDelayPolicy();
                            } else {
                                VFCSMOTERhoDelayPolicy rhoP = new VFCSMOTERhoDelayPolicy();
                                rhoP.rhoOption.setValue(_rho);
                                rhoP.driftWidthOption.setValue(DRIFT_WIDTH_W);
                                policy = rhoP;
                            }

                            String outFile = OUTPUT_ROOT
                                    + _folder.replace(".", "_").replace(" ", "_") + "__"
                                    + _file.replace(".arff", "")                  + "__"
                                    + _lname                                      + "__"
                                    + ("rho" + _rho).replace(".", "p")
                                    + ".csv";

                            int done = completed.incrementAndGet();
                            synchronized (System.out) {
                                System.out.printf("[%4d/%d] %-14s | %-12s | %-15s | rho=%.2f%n",
                                        done, totalRuns, _lname,
                                        _folder, _file.replace(".arff", ""), _rho);
                            }

                            try {
                                runExperiment(ps, _sudden, _lname, learner, policy, outFile);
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

    // ── Confusion matrix ──────────────────────────────────────────────────────

    /**
     * Mutable confusion matrix for one run.
     *
     * Class convention (matches SEA/SINE stream ARFF files):
     *   class 1 = minority (positive)
     *   class 0 = majority (negative)
     *
     * All metric methods return values in [0, 1].
     * writeRow() multiplies by 100 before writing to match paper percentage format.
     */
    static class ConfusionMatrix {

        long TP = 0, TN = 0, FP = 0, FN = 0;
        long evaluated = 0;

        void reset() {
            TP = TN = FP = FN = evaluated = 0;
        }

        void update(int trueClass, int predictedClass) {
            evaluated++;
            if      (trueClass == 1 && predictedClass == 1) TP++;
            else if (trueClass == 0 && predictedClass == 0) TN++;
            else if (trueClass == 0 && predictedClass == 1) FP++;
            else if (trueClass == 1 && predictedClass == 0) FN++;
        }

        // ── Paper metrics (He & Garcia 2009) ──────────────────────────────────

        /** R[1] — minority recall = sensitivity */
        double R1() {
            return (TP + FN) == 0 ? Double.NaN : (double) TP / (TP + FN);
        }

        /** R[0] — majority recall = specificity */
        double R0() {
            return (TN + FP) == 0 ? Double.NaN : (double) TN / (TN + FP);
        }

        /** F1[1] — minority F1 = 2TP / (2TP + FP + FN) */
        double F1_1() {
            long denom = 2 * TP + FP + FN;
            return denom == 0 ? Double.NaN : (double)(2 * TP) / denom;
        }

        /** F1[0] — majority F1 = 2TN / (2TN + FN + FP) */
        double F1_0() {
            long denom = 2 * TN + FN + FP;
            return denom == 0 ? Double.NaN : (double)(2 * TN) / denom;
        }

        /** GM — G-mean = sqrt(R[0] × R[1]) */
        double GM() {
            double r0 = R0(), r1 = R1();
            return (Double.isNaN(r0) || Double.isNaN(r1))
                    ? Double.NaN : Math.sqrt(r0 * r1);
        }

        // ── Supplementary metrics (logged but not primary) ────────────────────

        /** P[1] — minority precision */
        double P1() {
            return (TP + FP) == 0 ? Double.NaN : (double) TP / (TP + FP);
        }

        /** P[0] — majority precision */
        double P0() {
            return (TN + FN) == 0 ? Double.NaN : (double) TN / (TN + FN);
        }
    }

    // ── Pre-loaded stream ─────────────────────────────────────────────────────

    /**
     * Holds a fully pre-loaded stream — instances + header — loaded once from
     * disk before the thread pool starts. All tasks for the same file share
     * this object read-only, so no thread ever touches the Weka ARFF reader
     * during parallel execution.
     */
    static class PreloadedStream {
        final ArrayList<InstanceExample> instances;  // ArrayList for O(1) index access
        final InstancesHeader            header;

        PreloadedStream(ArrayList<InstanceExample> instances, InstancesHeader header) {
            this.instances = instances;
            this.header    = header;
        }
    }

    static PreloadedStream loadStream(String arffPath) throws Exception {
        ArffFileStream stream = new ArffFileStream(arffPath, -1);
        stream.prepareForUse();
        ArrayList<InstanceExample> instances = new ArrayList<>(INSTANCE_LIMIT);
        int count = 0;
        while (stream.hasMoreInstances() && count < INSTANCE_LIMIT) {
            instances.add((InstanceExample) stream.nextInstance());
            count++;
        }
        return new PreloadedStream(instances, stream.getHeader());
    }

    // ── Single experiment run ─────────────────────────────────────────────────

    static void runExperiment(PreloadedStream ps,
                              boolean isSudden,
                              String learnerName,
                              Classifier learner,
                              VFCSMOTELabelDelayPolicy delayPolicy,
                              String outputPath) throws Exception {

        // ── Per-task private header ───────────────────────────────────────────
        // Each task gets its own empty Instances copy of the shared header.
        // This prevents any classifier from mutating shared attribute metadata
        // (class index, attribute values) and corrupting other concurrent tasks.
        Instances taskDataset = new Instances(ps.header, 0);
        taskDataset.setClassIndex(ps.header.classIndex());
        InstancesHeader taskHeader = new InstancesHeader(taskDataset);

        learner.setModelContext(taskHeader);
        learner.prepareForUse();

        int driftReset      = isSudden ? DRIFT_SUDDEN     : -1;
        int driftResetStart = isSudden ? -1               : DRIFT_GRAD_START;
        int driftResetEnd   = isSudden ? -1               : DRIFT_GRAD_END;

        ConfusionMatrix     cm      = new ConfusionMatrix();
        Queue<PendingEntry> pending = new LinkedList<>();
        boolean metricsActive = true;
        boolean headerWritten = false;
        long    t             = 0;
        long    lastWrittenT  = -1;   // tracks last t written — prevents duplicate final row

        PrintStream out =
                new PrintStream(new FileOutputStream(outputPath, false));

        // ── Main stream loop ──────────────────────────────────────────────────
        // Index-based access (no shared iterator cursor) + defensive copy of
        // each Instance (no shared mutable instance data between tasks).
        for (int i = 0; i < ps.instances.size(); i++) {
            // Defensive copy — each task works on its own Instance so
            // trainOnInstance() cannot mutate shared data in the preloaded list.
            // setDataset() points the copy at this task's private header.
            Instance raw = ps.instances.get(i).getData().copy();
            raw.setDataset(taskDataset);
            InstanceExample example = new InstanceExample(raw);
            t++;

            // Drift protocol — paper Section 4
            if (driftReset >= 0 && t == driftReset) {
                cm.reset();
                metricsActive = true;
            }
            if (driftResetStart >= 0 && t == driftResetStart) {
                metricsActive = false;          // suppress during gradual transition
            }
            if (driftResetEnd >= 0 && t == driftResetEnd) {
                cm.reset();
                metricsActive = true;
            }

            // Predict at arrival time — label not yet visible
            double[] votes         = learner.getVotesForInstance(example.getData());
            int      predictedClass = argmax(votes);
            pending.add(new PendingEntry(example, predictedClass,
                    t + delayPolicy.getDelay(t)));

            // Release all labels due at or before this timestep
            while (!pending.isEmpty() && pending.peek().releaseAt <= t) {
                PendingEntry due = pending.poll();
                if (metricsActive) {
                    int trueClass = (int) due.example.getData().classValue();
                    cm.update(trueClass, due.predictedClass);
                }
                learner.trainOnInstance(due.example);
            }

            // Periodic snapshot — only when metrics are active and we have
            // enough post-reset evaluations to be meaningful
            if (t % SAMPLE_FREQ == 0
                    && metricsActive
                    && cm.evaluated >= SAMPLE_FREQ) {
                headerWritten = writeRow(out, headerWritten, t,
                        learnerName, delayPolicy, pending.size(), cm);
                lastWrittenT = t;
            }
        }   // end pre-loaded instance loop

        // ── Flush remaining pending entries ───────────────────────────────────
        while (!pending.isEmpty()) {
            PendingEntry due = pending.poll();
            t++;
            if (metricsActive) {
                int trueClass = (int) due.example.getData().classValue();
                cm.update(trueClass, due.predictedClass);
            }
            learner.trainOnInstance(due.example);

            if (t % SAMPLE_FREQ == 0
                    && metricsActive
                    && cm.evaluated >= SAMPLE_FREQ) {
                headerWritten = writeRow(out, headerWritten, t,
                        learnerName, delayPolicy, pending.size(), cm);
                lastWrittenT = t;
            }
        }

        // Final snapshot — always written as long as we have at least one
        // post-drift evaluation, regardless of cm.evaluated threshold.
        // The lastWrittenT guard prevents a duplicate if the flush loop
        // already wrote a row at this exact t.
        if (metricsActive && cm.evaluated > 0 && t != lastWrittenT) {
            writeRow(out, headerWritten, t,
                    learnerName, delayPolicy, 0, cm);
        }

        out.close();
    }

    // ── Helpers ───────────────────────────────────────────────────────────────

    /** Returns index of maximum value in votes array. Defaults to 0. */
    static int argmax(double[] votes) {
        if (votes == null || votes.length == 0) return 0;
        int best = 0;
        for (int i = 1; i < votes.length; i++) {
            if (votes[i] > votes[best]) best = i;
        }
        return best;
    }

    static String fmt(double v) {
        return (Double.isNaN(v) || Double.isInfinite(v))
                ? "" : String.format("%.6f", v);
    }

    /**
     * Writes one CSV row (and the header on first call).
     *
     * Column layout:
     *   t, learner, rho, delta, pending_size      — run metadata
     *   TP, TN, FP, FN, evaluated                 — raw counts for offline aggregation
     *   R1, R0, F1_1, F1_0, GM                    — paper metrics (×100, percentages)
     *   P1, P0                                    — supplementary metrics (×100)
     *
     * Raw counts are included so the analysis script can compute correct
     * aggregate metrics by summing counts first, then computing ratios —
     * rather than averaging ratios which can be misleading under class imbalance.
     */
    static boolean writeRow(PrintStream out,
                            boolean headerWritten,
                            long t,
                            String learnerName,
                            VFCSMOTELabelDelayPolicy delayPolicy,
                            int pendingSize,
                            ConfusionMatrix cm) {

        if (!headerWritten) {
            out.println("t,learner,rho,delta,pending_size," +
                        "TP,TN,FP,FN,evaluated," +
                        "R1,R0,F1_1,F1_0,GM,P1,P0");
        }

        double rhoVal = (delayPolicy instanceof VFCSMOTERhoDelayPolicy)
                ? ((VFCSMOTERhoDelayPolicy) delayPolicy).getRho() : 0.0;

        out.printf("%d,%s,%.2f,%d,%d," +
                   "%d,%d,%d,%d,%d," +
                   "%s,%s,%s,%s,%s,%s,%s%n",
                t, learnerName, rhoVal, delayPolicy.getDelay(t), pendingSize,
                cm.TP, cm.TN, cm.FP, cm.FN, cm.evaluated,
                fmt(cm.R1()  * 100), fmt(cm.R0()  * 100),
                fmt(cm.F1_1()* 100), fmt(cm.F1_0()* 100),
                fmt(cm.GM()  * 100),
                fmt(cm.P1()  * 100), fmt(cm.P0()  * 100));

        return true;
    }

    // ── Pending entry ─────────────────────────────────────────────────────────

    static class PendingEntry {
        final InstanceExample example;
        final int             predictedClass;   // argmax at prediction time
        final long            releaseAt;

        PendingEntry(InstanceExample e, int predictedClass, long releaseAt) {
            this.example        = e;
            this.predictedClass = predictedClass;
            this.releaseAt      = releaseAt;
        }
    }
}
