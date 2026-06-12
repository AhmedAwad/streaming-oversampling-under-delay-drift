package moa.tasks;

import moa.classifiers.core.driftdetection.ADWIN;
import moa.classifiers.trees.HoeffdingTree;
import moa.core.InstanceExample;
import moa.streams.ArffFileStream;
import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.Instances;
import com.yahoo.labs.samoa.instances.InstancesHeader;

import java.io.*;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.*;

/**
 * RunnerRealDriftDetectionHTADWIN
 *
 * Drift characterisation runner for real datasets.
 * Uses a plain Hoeffding Tree as a probe learner; ADWIN watches its
 * 0/1 loss stream and counts change points. No label delay, no
 * oversampling.
 *
 * Diagnostic instrumentation:
 *   HT's prequential accuracy is tracked in two ways —
 *     1) overall cumulative accuracy (reported in drift_summary.csv);
 *     2) windowed accuracy over a sliding window of WINDOW_SIZE
 *        instances, snapshotted to accuracy_trace.csv every
 *        SNAPSHOT_INTERVAL instances.
 *   This lets us distinguish "ADWIN found no drift because the loss
 *   never moved" (high, flat accuracy) from "ADWIN missed drift"
 *   (accuracy actually fluctuates but the detector was too conservative).
 *
 * Output:
 *   drift_summary.csv   — per dataset: n_instances, n_drifts, drifts_per_1k,
 *                         mean_inter_drift, mean_accuracy, min_window_acc,
 *                         max_window_acc, acc_range
 *   drift_events.csv    — per change point: dataset, t,
 *                         adwin_estimation, adwin_width
 *   accuracy_trace.csv  — per snapshot: dataset, t, window_accuracy
 */
public class RunnerRealDriftDetectionHTADWIN {

    // ── Paths ─────────────────────────────────────────────────────────────────

    static final String DATA_ROOT   =
            "F:/Work/BUiD/VFC-SMOTE/data/dataverse_files/Real Datasets/";
    static final String OUTPUT_ROOT =
            "F:/Work/BUiD/VFC-SMOTE/results_real_drift_detection/";

    // ── Dataset registry ──────────────────────────────────────────────────────

    static final Object[][] DATASETS = {
            {"Elec.arff",                       "Elec",       45_312},
            {"KDDCup.arff",                     "KDDCup",     494_021},
            {"PAKDD.arff",                      "PAKDD",      50_000},
            {"ForestCoverType.arff",            "Covertype",  581_012},
            {"INSECTS-abrupt_imbalanced.arff",  "Insects",    355_275},
            {"creditcard.arff",                 "CreditCard", 284_807},
    };

    // ── Accuracy tracking parameters ──────────────────────────────────────────
    // Sliding window of WINDOW_SIZE instances; a snapshot is emitted every
    // SNAPSHOT_INTERVAL instances. Keep INTERVAL ≤ WINDOW_SIZE for continuity.
    static final int WINDOW_SIZE       = 1000;
    static final int SNAPSHOT_INTERVAL = 1000;

    // ── Parallelism ───────────────────────────────────────────────────────────
    static final int N_THREADS = Math.min(
            Runtime.getRuntime().availableProcessors(), DATASETS.length);

    // Synchronise appends to shared output files
    static final Object EVENTS_LOCK   = new Object();
    static final Object ACCURACY_LOCK = new Object();

    // ── Main ──────────────────────────────────────────────────────────────────

    public static void main(String[] args) throws Exception {

        new File(OUTPUT_ROOT).mkdirs();

        final String eventsPath   = OUTPUT_ROOT + "drift_events.csv";
        final String accuracyPath = OUTPUT_ROOT + "accuracy_trace.csv";

        // Truncate and write headers
        try (PrintWriter pw = new PrintWriter(new FileWriter(eventsPath, false))) {
            pw.println("dataset,t,adwin_estimation,adwin_width");
        }
        try (PrintWriter pw = new PrintWriter(new FileWriter(accuracyPath, false))) {
            pw.println("dataset,t,window_accuracy");
        }

        System.out.printf("=== RunnerRealDriftDetectionHTADWIN ===%n");
        System.out.printf("  Datasets        : %d%n", DATASETS.length);
        System.out.printf("  Probe           : HoeffdingTree (no internal drift adaptation)%n");
        System.out.printf("  Detector        : ADWIN on 0/1 loss stream%n");
        System.out.printf("  Delay δ         : 0%n");
        System.out.printf("  Window size     : %d%n", WINDOW_SIZE);
        System.out.printf("  Snapshot every  : %d instances%n", SNAPSHOT_INTERVAL);
        System.out.printf("  Threads         : %d%n", N_THREADS);
        System.out.printf("  Output          : %s%n%n", OUTPUT_ROOT);

        long wallStart = System.currentTimeMillis();

        ExecutorService pool = Executors.newFixedThreadPool(N_THREADS);
        List<Future<DriftResult>> futures = new ArrayList<>();

        for (Object[] ds : DATASETS) {
            final String filename    = (String) ds[0];
            final String datasetName = (String) ds[1];
            final int    streamSize  = (int)    ds[2];
            final String filePath    = DATA_ROOT + filename;

            futures.add(pool.submit(() -> {
                synchronized (System.out) {
                    System.out.printf("STARTED  %-12s | size=%d%n", datasetName, streamSize);
                }
                try {
                    DriftResult r = runDriftDetection(
                            filePath, datasetName, eventsPath, accuracyPath);
                    synchronized (System.out) {
                        System.out.printf(
                                "FINISHED %-12s | drifts=%d  per_1k=%.3f  acc=%.3f  acc_range=[%.3f, %.3f]%n",
                                datasetName, r.nDrifts, r.driftsPer1k,
                                r.meanAccuracy, r.minWindowAcc, r.maxWindowAcc);
                    }
                    return r;
                } catch (Exception e) {
                    synchronized (System.err) {
                        System.err.printf("[ERROR] %s: %s%n", datasetName, e.getMessage());
                        e.printStackTrace();
                    }
                    return new DriftResult(datasetName, 0L, 0, 0.0, 0.0,
                            0.0, 0.0, 0.0);
                }
            }));
        }

        pool.shutdown();
        pool.awaitTermination(Long.MAX_VALUE, TimeUnit.HOURS);

        List<DriftResult> results = new ArrayList<>();
        for (Future<DriftResult> fut : futures) {
            try { results.add(fut.get()); }
            catch (Exception e) { System.err.println("[ERROR] " + e.getMessage()); }
        }

        // Per-dataset summary
        String summaryPath = OUTPUT_ROOT + "drift_summary.csv";
        try (PrintWriter pw = new PrintWriter(new FileWriter(summaryPath, false))) {
            pw.println("dataset,n_instances,n_drifts,drifts_per_1k,mean_inter_drift,"
                    + "mean_accuracy,min_window_acc,max_window_acc,acc_range");
            for (DriftResult r : results) {
                pw.printf("%s,%d,%d,%.4f,%.2f,%.4f,%.4f,%.4f,%.4f%n",
                        r.dataset, r.nInstances, r.nDrifts,
                        r.driftsPer1k, r.meanInterDrift,
                        r.meanAccuracy, r.minWindowAcc, r.maxWindowAcc,
                        r.maxWindowAcc - r.minWindowAcc);
            }
        }

        long elapsed = (System.currentTimeMillis() - wallStart) / 1000;
        System.out.printf("%n=== DONE in %ds. Summary: %s | Events: %s | Accuracy: %s ===%n",
                elapsed, summaryPath, eventsPath, accuracyPath);
    }

    // ── Per-dataset drift detection + accuracy tracking ───────────────────────

    static DriftResult runDriftDetection(String arffPath,
                                         String datasetName,
                                         String eventsPath,
                                         String accuracyPath) throws Exception {

        ArffFileStream stream = new ArffFileStream(arffPath, -1);
        stream.prepareForUse();
        InstancesHeader header = stream.getHeader();

        Instances taskDataset = new Instances(header, 0);
        taskDataset.setClassIndex(header.classIndex());
        InstancesHeader taskHeader = new InstancesHeader(taskDataset);

        HoeffdingTree probe = new HoeffdingTree();
        probe.setModelContext(taskHeader);
        probe.prepareForUse();

        ADWIN adwin = new ADWIN();

        long t              = 0;
        long nInstances     = 0;
        int  nDrifts        = 0;
        long lastDriftT     = 0;
        long sumInterDrift  = 0;

        // Cumulative-correct counter for overall accuracy
        long nCorrectTotal  = 0;

        // Sliding window of 0/1 correctness (1 = correct). Fixed-size
        // circular buffer with O(1) update.
        int[] window        = new int[WINDOW_SIZE];
        int   windowIdx     = 0;
        int   windowFilled  = 0;
        int   windowSum     = 0;

        // Track windowed accuracy range across snapshots
        double minWindowAcc =  Double.POSITIVE_INFINITY;
        double maxWindowAcc =  Double.NEGATIVE_INFINITY;

        List<String> eventLines    = new ArrayList<>();
        List<String> accuracyLines = new ArrayList<>();

        while (stream.hasMoreInstances()) {
            InstanceExample ex = (InstanceExample) stream.nextInstance();
            Instance inst = ex.getData().copy();
            inst.setDataset(taskDataset);
            t++;
            nInstances++;

            if (nInstances % 50_000 == 0) {
                synchronized (System.out) {
                    System.out.printf("  [%s] %d processed, drifts=%d, cum_acc=%.3f%n",
                            datasetName, nInstances, nDrifts,
                            nCorrectTotal / (double) nInstances);
                }
            }

            // 1) Predict
            double[] votes = probe.getVotesForInstance(inst);
            int predClass  = argmax(votes);
            int trueClass  = (int) inst.classValue();
            int correct    = (predClass == trueClass) ? 1 : 0;
            double loss    = 1.0 - correct;

            nCorrectTotal += correct;

            // 2) Sliding-window update (O(1))
            windowSum -= window[windowIdx];   // remove oldest
            window[windowIdx] = correct;       // insert newest
            windowSum += correct;
            windowIdx = (windowIdx + 1) % WINDOW_SIZE;
            if (windowFilled < WINDOW_SIZE) windowFilled++;

            // 3) Accuracy snapshot (only once the window is full)
            if (windowFilled == WINDOW_SIZE && (nInstances % SNAPSHOT_INTERVAL == 0)) {
                double windowAcc = windowSum / (double) WINDOW_SIZE;
                if (windowAcc < minWindowAcc) minWindowAcc = windowAcc;
                if (windowAcc > maxWindowAcc) maxWindowAcc = windowAcc;
                accuracyLines.add(String.format("%s,%d,%.6f",
                        datasetName, t, windowAcc));
            }

            // 4) ADWIN — feed loss; auto-shrinks on detection
            boolean change = adwin.setInput(loss);
            if (change) {
                nDrifts++;
                if (lastDriftT > 0) sumInterDrift += (t - lastDriftT);
                lastDriftT = t;
                eventLines.add(String.format("%s,%d,%.6f,%d",
                        datasetName, t, adwin.getEstimation(), adwin.getWidth()));
            }

            // 5) Train
            probe.trainOnInstance(new InstanceExample(inst));
        }

        // Flush buffered events and accuracy snapshots
        if (!eventLines.isEmpty()) {
            synchronized (EVENTS_LOCK) {
                try (PrintWriter pw = new PrintWriter(new FileWriter(eventsPath, true))) {
                    for (String line : eventLines) pw.println(line);
                }
            }
        }
        if (!accuracyLines.isEmpty()) {
            synchronized (ACCURACY_LOCK) {
                try (PrintWriter pw = new PrintWriter(new FileWriter(accuracyPath, true))) {
                    for (String line : accuracyLines) pw.println(line);
                }
            }
        }

        double driftsPer1k    = nInstances == 0
                ? 0.0 : (nDrifts * 1000.0) / nInstances;
        double meanInterDrift = nDrifts <= 1
                ? 0.0 : (double) sumInterDrift / (nDrifts - 1);
        double meanAccuracy   = nInstances == 0
                ? 0.0 : nCorrectTotal / (double) nInstances;

        // If the stream was shorter than WINDOW_SIZE, no snapshots were emitted;
        // fall back to mean accuracy so the summary stays well-defined.
        if (Double.isInfinite(minWindowAcc)) minWindowAcc = meanAccuracy;
        if (Double.isInfinite(maxWindowAcc)) maxWindowAcc = meanAccuracy;

        return new DriftResult(datasetName, nInstances, nDrifts,
                driftsPer1k, meanInterDrift,
                meanAccuracy, minWindowAcc, maxWindowAcc);
    }

    // ── Helpers ───────────────────────────────────────────────────────────────

    static int argmax(double[] votes) {
        if (votes == null || votes.length == 0) return 0;
        int best = 0;
        for (int i = 1; i < votes.length; i++) {
            if (votes[i] > votes[best]) best = i;
        }
        return best;
    }

    // ── Result container ──────────────────────────────────────────────────────

    static class DriftResult {
        final String dataset;
        final long   nInstances;
        final int    nDrifts;
        final double driftsPer1k;
        final double meanInterDrift;
        final double meanAccuracy;
        final double minWindowAcc;
        final double maxWindowAcc;

        DriftResult(String dataset, long nInstances, int nDrifts,
                    double driftsPer1k, double meanInterDrift,
                    double meanAccuracy, double minWindowAcc, double maxWindowAcc) {
            this.dataset        = dataset;
            this.nInstances     = nInstances;
            this.nDrifts        = nDrifts;
            this.driftsPer1k    = driftsPer1k;
            this.meanInterDrift = meanInterDrift;
            this.meanAccuracy   = meanAccuracy;
            this.minWindowAcc   = minWindowAcc;
            this.maxWindowAcc   = maxWindowAcc;
        }
    }
}