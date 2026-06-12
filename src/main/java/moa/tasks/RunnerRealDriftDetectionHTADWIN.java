package moa.tasks;

import moa.classifiers.core.driftdetection.ADWIN;
import moa.classifiers.trees.HoeffdingTree;
import moa.core.InstanceExample;
import moa.core.ObjectRepository;
import moa.streams.ArffFileStream;
import com.github.javacliparser.FileOption;
import com.github.javacliparser.IntOption;
import com.github.javacliparser.StringOption;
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
 * Parameterised MOA task: drift characterisation for real datasets. A plain Hoeffding
 * Tree probe learns prequentially while ADWIN watches its 0/1-loss stream and counts
 * change points. No label delay, no oversampling — this quantifies how much drift each
 * real dataset actually contains (supporting context for RQ3/RQ4).
 *
 * Invoke via the shaded jar, e.g.:
 *   java -jar target/echo-1.0.0.jar "RunnerRealDriftDetectionHTADWIN
 *        -d <dataRoot> -o <outputDir>"
 *
 * Datasets are SEMICOLON-separated, each 'file.arff' or 'file.arff:DisplayName'.
 *
 * Output:
 *   drift_summary.csv   — per dataset: n_instances, n_drifts, drifts_per_1k,
 *                         mean_inter_drift, mean_accuracy, min/max_window_acc, acc_range
 *   drift_events.csv    — per change point: dataset, t, adwin_estimation, adwin_width
 *   accuracy_trace.csv  — per snapshot: dataset, t, window_accuracy
 */
public class RunnerRealDriftDetectionHTADWIN extends ClassificationMainTask {

    private static final long serialVersionUID = 1L;

    @Override
    public String getPurposeString() {
        return "Drift characterisation for real datasets: a Hoeffding Tree probe with ADWIN on "
             + "its 0/1-loss stream counts change points and tracks windowed accuracy.";
    }

    // ── Options ────────────────────────────────────────────────────────────────

    public FileOption dataRootOption = new FileOption(
            "dataRoot", 'd',
            "Directory containing the real-dataset ARFF files.",
            "C:/Work/BUiD/VFC-SMOTE/data/dataverse_files/Real Datasets/", null, true);

    public FileOption outputDirOption = new FileOption(
            "outputDir", 'o',
            "Directory for drift_summary.csv, drift_events.csv and accuracy_trace.csv.",
            "C:/Work/BUiD/VFC-SMOTE/results_real_drift_detection/", null, true);

    public StringOption datasetsOption = new StringOption(
            "datasets", 's',
            "Semicolon-separated datasets, each 'file.arff' or 'file.arff:DisplayName'.",
            "Elec.arff:Elec;KDDCup.arff:KDDCup;PAKDD.arff:PAKDD;"
            + "ForestCoverType.arff:Covertype;"
            + "INSECTS-abrupt_imbalanced.arff:Insects;"
            + "creditcard.arff:CreditCard");

    public IntOption windowSizeOption = new IntOption(
            "windowSize", 'w',
            "Sliding window size (instances) for windowed accuracy.",
            1000, 1, Integer.MAX_VALUE);

    public IntOption snapshotIntervalOption = new IntOption(
            "snapshotInterval", 'n',
            "Emit an accuracy snapshot every this many instances (keep <= windowSize).",
            1000, 1, Integer.MAX_VALUE);

    public IntOption threadsOption = new IntOption(
            "threads", 't',
            "Maximum worker threads (capped at the number of datasets).",
            Runtime.getRuntime().availableProcessors(), 1, Integer.MAX_VALUE);

    // ── Runtime configuration (set from options at task start) ──────────────────

    static int WINDOW_SIZE       = 1000;
    static int SNAPSHOT_INTERVAL = 1000;

    // Synchronise appends to shared output files
    static final Object EVENTS_LOCK   = new Object();
    static final Object ACCURACY_LOCK = new Object();

    // ── Option parsing helpers ──────────────────────────────────────────────────

    static List<String> splitList(String s) {
        List<String> out = new ArrayList<>();
        if (s == null) return out;
        for (String p : s.split(";")) {
            String t = p.trim();
            if (!t.isEmpty()) out.add(t);
        }
        return out;
    }

    static String withTrailingSlash(String p) {
        if (p == null || p.isEmpty()) return p;
        return (p.endsWith("/") || p.endsWith("\\")) ? p : p + "/";
    }

    static class DatasetSpec {
        final String file;
        final String display;
        DatasetSpec(String file, String display) { this.file = file; this.display = display; }
    }

    static List<DatasetSpec> parseDatasets(String s) {
        List<DatasetSpec> out = new ArrayList<>();
        for (String e : splitList(s)) {
            int c = e.indexOf(':');
            if (c < 0) {
                String disp = e.endsWith(".arff") ? e.substring(0, e.length() - 5) : e;
                out.add(new DatasetSpec(e, disp));
            } else {
                out.add(new DatasetSpec(e.substring(0, c).trim(), e.substring(c + 1).trim()));
            }
        }
        return out;
    }

    // ── Convenience entry point for direct (IDE / -cp) execution ────────────────

    public static void main(String[] args) throws Exception {
        RunnerRealDriftDetectionHTADWIN task = new RunnerRealDriftDetectionHTADWIN();
        if (args.length > 0) {
            task.getOptions().setViaCLIString(String.join(" ", args));
        }
        task.prepareForUse();
        System.out.println(task.doMainTask(new NullMonitor(), null));
    }

    // ── Task body ───────────────────────────────────────────────────────────────

    @Override
    public Object doMainTask(TaskMonitor monitor, ObjectRepository repository) {
        try {
            return runProbe(monitor);
        } catch (Exception e) {
            throw new RuntimeException("RunnerRealDriftDetectionHTADWIN failed: "
                    + e.getMessage(), e);
        }
    }

    String runProbe(TaskMonitor monitor) throws Exception {

        final String DATA_ROOT   = withTrailingSlash(dataRootOption.getValue());
        final String OUTPUT_ROOT = withTrailingSlash(outputDirOption.getValue());
        WINDOW_SIZE       = windowSizeOption.getValue();
        SNAPSHOT_INTERVAL = snapshotIntervalOption.getValue();

        List<DatasetSpec> specs = parseDatasets(datasetsOption.getValue());
        int nThreads = Math.min(threadsOption.getValue(), Math.max(1, specs.size()));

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

        monitor.setCurrentActivity("RunnerRealDriftDetectionHTADWIN: " + specs.size()
                + " datasets", -1.0);
        System.out.printf("=== RunnerRealDriftDetectionHTADWIN ===%n");
        System.out.printf("  Datasets        : %d%n", specs.size());
        System.out.printf("  Probe           : HoeffdingTree (no internal drift adaptation)%n");
        System.out.printf("  Detector        : ADWIN on 0/1 loss stream%n");
        System.out.printf("  Window size     : %d%n", WINDOW_SIZE);
        System.out.printf("  Snapshot every  : %d instances%n", SNAPSHOT_INTERVAL);
        System.out.printf("  Threads         : %d%n", nThreads);
        System.out.printf("  Output          : %s%n%n", OUTPUT_ROOT);

        long wallStart = System.currentTimeMillis();

        ExecutorService pool = Executors.newFixedThreadPool(nThreads);
        List<Future<DriftResult>> futures = new ArrayList<>();

        for (DatasetSpec sp : specs) {
            final String datasetName = sp.display;
            final String filePath    = DATA_ROOT + sp.file;

            futures.add(pool.submit(() -> {
                synchronized (System.out) {
                    System.out.printf("STARTED  %-12s | %s%n", datasetName, sp.file);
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
        String summary = String.format("DONE in %ds. Summary: %s | Events: %s | Accuracy: %s",
                elapsed, summaryPath, eventsPath, accuracyPath);
        System.out.printf("%n=== %s ===%n", summary);
        return summary;
    }

    @Override
    public Class<?> getTaskResultType() {
        return String.class;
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
