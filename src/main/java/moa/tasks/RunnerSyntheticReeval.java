package moa.tasks;

import moa.classifiers.Classifier;
import moa.classifiers.bayes.NaiveBayes;
import moa.classifiers.lazy.kNN;
import moa.classifiers.meta.AdaptiveRandomForest;
import moa.classifiers.meta.OzaBag;
import moa.classifiers.meta.TemporallyAugmentedClassifier;
import moa.classifiers.meta.imbalanced.others.CSMOTE;
import moa.classifiers.meta.imbalanced.onlinebagging.OOB;
import moa.classifiers.meta.imbalanced.others.RebalanceStream;
import moa.classifiers.meta.imbalanced.onlinebagging.UOB;
import moa.classifiers.meta.imbalanced.VFCSMOTE;
import moa.classifiers.trees.HoeffdingAdaptiveTree;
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
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedList;
import java.util.List;
import java.util.Queue;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * RunnerSyntheticReeval
 *
 * Parameterised MOA task: synthetic re-evaluation runner implementing the
 * Grzenda et al. (2019) protocol with K-sampling. After each label release the model
 * re-predicts the still-pending instances, capturing how arrival predictions are
 * refined during the delay window (RQ2). rho = 0 is skipped (no refinement data).
 *
 * Invoke via the shaded jar, e.g.:
 *   java -jar target/echo-1.0.0.jar "RunnerSyntheticReeval
 *        -d <dataRoot> -o <outputDir> -l VFCSMOTE_ARF -r 0.25;1.0"
 *
 * List-valued options are SEMICOLON-separated (SEA/SINE ARFF names embed a comma in
 * the imbalance ratio, e.g. "sea_1,9.arff"). Gradual drift is inferred from a 'G' on
 * the stream family (seaG_*, sineG_*).
 *
 * Output: {driftFolder}__{stream}__{learner}__rho{X}p{Y}__refined.csv
 *   columns: instance_id,t_arrival,t_refinement,arrival_pred,refined_pred,delta_t
 */
public class RunnerSyntheticReeval extends ClassificationMainTask {

    private static final long serialVersionUID = 1L;

    @Override
    public String getPurposeString() {
        return "Synthetic re-evaluation sweep (Grzenda 2019, K-sampled): re-predicts pending "
             + "instances during the delay window to measure recovery (RQ2).";
    }

    // ── Options ────────────────────────────────────────────────────────────────

    public FileOption dataRootOption = new FileOption(
            "dataRoot", 'd',
            "Root directory containing the drift-type subfolders of ARFF streams.",
            "C:/Work/BUiD/VFC-SMOTE/data/dataverse_files/Artificial Datasets/", null, true);

    public FileOption outputDirOption = new FileOption(
            "outputDir", 'o',
            "Directory for per-cell refined CSV outputs and checkpoint.log.",
            "C:/Work/BUiD/VFC-SMOTE/results_reevaluation_rho_0_25/", null, true);

    public StringOption driftFoldersOption = new StringOption(
            "driftFolders", 'f',
            "Semicolon-separated drift-type subfolders under dataRoot.",
            "P.y_x. cd");

    public StringOption streamsOption = new StringOption(
            "streams", 's',
            "Semicolon-separated ARFF filenames. Gradual drift is inferred from a 'G' on "
            + "the stream family (seaG_*, sineG_*); anything else is treated as sudden drift.",
            "sea_1,9.arff;sea_2,8.arff;sea_3,7.arff;"
            + "seaG_1,9.arff;seaG_2,8.arff;seaG_3,7.arff");

    public StringOption learnersOption = new StringOption(
            "learners", 'l',
            "Semicolon-separated learner keys to sweep. Known keys: ARF, HAT, KNN, NV, SWT, "
            + "OzaBag, CSMOTE, RB, OOB, UOB, VFCSMOTE_ARF, VFCSMOTE_HAT, VFCSMOTE_KNN, "
            + "VFCSMOTE_NV, VFCSMOTE_SWT.",
            "ARF;HAT;KNN;NV;SWT;OzaBag;CSMOTE;RB;OOB;UOB;"
            + "VFCSMOTE_ARF;VFCSMOTE_HAT;VFCSMOTE_KNN;VFCSMOTE_NV;VFCSMOTE_SWT");

    public StringOption rhosOption = new StringOption(
            "rhos", 'r',
            "Semicolon-separated delay ratios rho = delta/W. rho=0 yields no refinement data "
            + "and is normally omitted here.",
            "0.25;1.0;2.0");

    public IntOption reevalIntervalOption = new IntOption(
            "reevalInterval", 'k',
            "Re-evaluate the pending queue every K label releases (K-sampling).",
            100, 1, Integer.MAX_VALUE);

    public IntOption threadsOption = new IntOption(
            "threads", 't',
            "Number of worker threads for the parallel sweep.",
            Runtime.getRuntime().availableProcessors(), 1, Integer.MAX_VALUE);

    public IntOption instanceLimitOption = new IntOption(
            "instanceLimit", 'i',
            "Maximum instances read per stream.",
            100_000, 1, Integer.MAX_VALUE);

    public IntOption driftWidthOption = new IntOption(
            "driftWidth", 'w',
            "Drift window width W in steps (delta = round(rho * W)).",
            10_000, 1, Integer.MAX_VALUE);

    // ── Runtime configuration (set from options at task start) ──────────────────

    static String DATA_ROOT;
    static String OUTPUT_ROOT;
    static String CHECKPOINT_FILE;
    static int    INSTANCE_LIMIT        = 100_000;
    static int    DRIFT_WIDTH_W         = 10_000;
    static int    REEVALUATION_INTERVAL = 100;

    // VFC-SMOTE paper parameters (Section 4) — fixed
    static final int    MIN_SIZE_ALLOWED = 100;
    static final double PERC_CORR_CLASS  = 1.0;

    // ── Synchronization locks ─────────────────────────────────────────────────

    static final Object CHECKPOINT_LOCK = new Object();

    // ── Learner factory ───────────────────────────────────────────────────────

    @FunctionalInterface
    interface LearnerFactory {
        Classifier create(boolean delayed);
    }

    /** Full learner registry; the -l option selects an ordered subset of these keys. */
    static LinkedHashMap<String, LearnerFactory> buildRegistry() {
        LinkedHashMap<String, LearnerFactory> m = new LinkedHashMap<>();
        m.put("ARF",          (d) -> makeARF());
        m.put("HAT",          (d) -> makeHAT());
        m.put("KNN",          (d) -> makeKNN());
        m.put("NV",           (d) -> makeNV());
        m.put("SWT",          RunnerSyntheticReeval::makeSWT);
        m.put("OzaBag",       (d) -> makeOzaBag());
        m.put("CSMOTE",       (d) -> makeCSmote());
        m.put("RB",           (d) -> makeRB());
        m.put("OOB",          (d) -> makeOOB());
        m.put("UOB",          (d) -> makeUOB());
        m.put("VFCSMOTE_ARF", (d) -> makeVFCSMOTE_ARF());
        m.put("VFCSMOTE_HAT", (d) -> makeVFCSMOTE_HAT());
        m.put("VFCSMOTE_KNN", (d) -> makeVFCSMOTE_KNN());
        m.put("VFCSMOTE_NV",  (d) -> makeVFCSMOTE_NV());
        m.put("VFCSMOTE_SWT", RunnerSyntheticReeval::makeVFCSMOTE_SWT);
        return m;
    }

    // ── Factories ─────────────────────────────────────────────────────────────

    static Classifier makeARF()    { return new AdaptiveRandomForest();  }
    static Classifier makeOOB()    { return new OOB();                   }
    static Classifier makeUOB()    { return new UOB();                   }
    static Classifier makeCSmote() { return new CSMOTE();                }
    static Classifier makeRB()     { return new RebalanceStream();       }
    static Classifier makeHAT()    { return new HoeffdingAdaptiveTree(); }
    static Classifier makeOzaBag() { return new OzaBag();                }
    static Classifier makeKNN()    { return new kNN();                   }
    static Classifier makeNV()     { return new NaiveBayes();            }
    static Classifier makeSWT(boolean delayed) {
        TemporallyAugmentedClassifier swt = new TemporallyAugmentedClassifier();
        swt.baseLearnerOption.setCurrentObject(new AdaptiveRandomForest());
        if (delayed) swt.labelDelayOption.set();
        return swt;
    }

    static VFCSMOTE makeVFCSMOTE(Classifier base) {
        VFCSMOTE v = new VFCSMOTE();
        v.minSizeAllowedOption.setValue(MIN_SIZE_ALLOWED);
        v.percentageCorrectlyClassifiedOption.setValue(PERC_CORR_CLASS);
        if (base != null) v.baseLearnerOption.setCurrentObject(base);
        return v;
    }

    static Classifier makeVFCSMOTE_ARF() { return makeVFCSMOTE(null);                        }
    static Classifier makeVFCSMOTE_HAT() { return makeVFCSMOTE(new HoeffdingAdaptiveTree());  }
    static Classifier makeVFCSMOTE_NV()  { return makeVFCSMOTE(new NaiveBayes());             }
    static Classifier makeVFCSMOTE_KNN() { return makeVFCSMOTE(new kNN());                    }

    static Classifier makeVFCSMOTE_SWT(boolean delayed) {
        TemporallyAugmentedClassifier swt = new TemporallyAugmentedClassifier();
        swt.baseLearnerOption.setCurrentObject(new AdaptiveRandomForest());
        if (delayed) swt.labelDelayOption.set();
        return makeVFCSMOTE(swt);
    }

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

    static double[] parseDoubles(String s) {
        List<String> parts = splitList(s);
        double[] d = new double[parts.size()];
        for (int i = 0; i < parts.size(); i++) d[i] = Double.parseDouble(parts.get(i));
        return d;
    }

    static boolean isGradual(String filename) {
        int us = filename.indexOf('_');
        String family = us > 0 ? filename.substring(0, us) : filename;
        return family.endsWith("G");
    }

    static String withTrailingSlash(String p) {
        if (p == null || p.isEmpty()) return p;
        return (p.endsWith("/") || p.endsWith("\\")) ? p : p + "/";
    }

    // ── Checkpoint ────────────────────────────────────────────────────────────

    static class Checkpoint {
        int lastCompleted;
        boolean success;

        Checkpoint(int lastCompleted, boolean success) {
            this.lastCompleted = lastCompleted;
            this.success = success;
        }
    }

    static Checkpoint readCheckpoint() {
        File f = new File(CHECKPOINT_FILE);
        if (!f.exists()) return new Checkpoint(-1, false);

        try {
            List<String> lines = Files.readAllLines(Paths.get(CHECKPOINT_FILE));
            if (lines.isEmpty()) return new Checkpoint(-1, false);

            String last = lines.get(lines.size() - 1);
            if (last.contains("SUCCESS")) {
                return new Checkpoint(-1, true);
            }

            if (last.contains("RUN") && last.contains("COMPLETE")) {
                String[] parts = last.split("\\s+");
                int runNum = Integer.parseInt(parts[1]);
                return new Checkpoint(runNum, false);
            }

            return new Checkpoint(-1, false);
        } catch (Exception e) {
            System.err.println("Error reading checkpoint: " + e.getMessage());
            return new Checkpoint(-1, false);
        }
    }

    static void logCheckpoint(int runNumber, int totalRuns) throws IOException {
        synchronized (CHECKPOINT_LOCK) {
            try (PrintWriter pw = new PrintWriter(new FileWriter(CHECKPOINT_FILE, true))) {
                pw.println("RUN " + runNumber + " COMPLETE");
                if (runNumber == totalRuns - 1) {
                    pw.println("SUCCESS - ALL " + totalRuns + " RUNS COMPLETED");
                }
                pw.flush();
            }
        }
    }

    // ── Convenience entry point for direct (IDE / -cp) execution ────────────────

    public static void main(String[] args) throws Exception {
        RunnerSyntheticReeval task = new RunnerSyntheticReeval();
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
            return runSweep(monitor);
        } catch (Exception e) {
            throw new RuntimeException("RunnerSyntheticReeval failed: " + e.getMessage(), e);
        }
    }

    String runSweep(TaskMonitor monitor) throws Exception {

        DATA_ROOT             = withTrailingSlash(dataRootOption.getValue());
        OUTPUT_ROOT           = withTrailingSlash(outputDirOption.getValue());
        CHECKPOINT_FILE       = OUTPUT_ROOT + "checkpoint.log";
        INSTANCE_LIMIT        = instanceLimitOption.getValue();
        DRIFT_WIDTH_W         = driftWidthOption.getValue();
        REEVALUATION_INTERVAL = reevalIntervalOption.getValue();
        int nThreads          = threadsOption.getValue();

        List<String> driftFolders = splitList(driftFoldersOption.getValue());
        List<String> streamFiles  = splitList(streamsOption.getValue());
        List<String> learnerNames = splitList(learnersOption.getValue());
        double[]     rhoValues    = parseDoubles(rhosOption.getValue());

        LinkedHashMap<String, LearnerFactory> registry = buildRegistry();
        for (String name : learnerNames) {
            if (!registry.containsKey(name)) {
                throw new IllegalArgumentException(
                        "Unknown learner key '" + name + "'. Known keys: " + registry.keySet());
            }
        }

        new File(OUTPUT_ROOT).mkdirs();

        int totalRuns = driftFolders.size()
                * streamFiles.size()
                * learnerNames.size()
                * rhoValues.length;

        Checkpoint cp = readCheckpoint();

        if (cp.success) {
            System.out.println("=== Previous run completed successfully ===");
            System.out.print("Restart from beginning? (y/n): ");
            BufferedReader reader = new BufferedReader(new InputStreamReader(System.in));
            String response = reader.readLine().trim().toLowerCase();
            if (!response.equals("y")) {
                System.out.println("Exiting. Delete checkpoint.log to force restart.");
                return "Skipped: previous run already complete (" + OUTPUT_ROOT + ").";
            }
            new File(CHECKPOINT_FILE).delete();
            cp = new Checkpoint(-1, false);
        }

        int startFrom = cp.lastCompleted + 1;
        monitor.setCurrentActivity("RunnerSyntheticReeval: " + totalRuns + " runs", -1.0);
        System.out.printf("=== RunnerSyntheticReeval ===%n");
        System.out.printf("  Total runs : %d%n", totalRuns);
        System.out.printf("  Resuming from run: %d%n", startFrom);
        System.out.printf("  Threads    : %d%n", nThreads);
        System.out.printf("  K (reeval) : %d%n", REEVALUATION_INTERVAL);
        System.out.printf("  Learners   : %s%n", learnerNames);
        System.out.printf("  Output     : %s%n%n", OUTPUT_ROOT);

        AtomicInteger completed = new AtomicInteger(startFrom);
        long wallStart = System.currentTimeMillis();

        ExecutorService pool = Executors.newFixedThreadPool(nThreads);
        List<Future<?>> futures = new ArrayList<>();

        // Build run list and pre-load streams
        List<RunConfig> runs = new ArrayList<>();
        int runIndex = 0;

        for (String driftFolder : driftFolders) {
            for (String filename : streamFiles) {
                final boolean isSudden = !isGradual(filename);
                final String  filePath = DATA_ROOT + driftFolder + "/" + filename;

                final PreloadedStream ps = loadStream(filePath);
                System.out.printf("  Loaded: %s/%s (%d instances)%n",
                        driftFolder, filename, ps.instances.size());

                for (String learnerName : learnerNames) {
                    final LearnerFactory factory = registry.get(learnerName);

                    for (double rho : rhoValues) {
                        runs.add(new RunConfig(
                                runIndex++, driftFolder, filename, isSudden,
                                ps, learnerName, factory, rho));
                    }
                }
            }
        }

        System.out.println();

        // Execute runs
        for (int i = startFrom; i < runs.size(); i++) {
            final int globalRunIndex = i;
            final RunConfig rc = runs.get(i);

            futures.add(pool.submit(() -> {
                VFCSMOTELabelDelayPolicy policy;
                if (rc.rho == 0.0) {
                    policy = new VFCSMOTENoDelayPolicy();
                } else {
                    VFCSMOTERhoDelayPolicy rhoP = new VFCSMOTERhoDelayPolicy();
                    rhoP.rhoOption.setValue(rc.rho);
                    rhoP.driftWidthOption.setValue(DRIFT_WIDTH_W);
                    policy = rhoP;
                }

                boolean delayed = (rc.rho > 0.0);
                Classifier learner = rc.factory.create(delayed);

                String baseFilename = OUTPUT_ROOT
                        + rc.driftFolder.replace(".", "_").replace(" ", "_") + "__"
                        + rc.filename.replace(".arff", "")                   + "__"
                        + rc.learnerName                                     + "__"
                        + ("rho" + rc.rho).replace(".", "p");

                String refinedFile = baseFilename + "__refined.csv";

                int done = completed.incrementAndGet();
                synchronized (System.out) {
                    System.out.printf("[%4d/%d] %-12s | %-12s | %-15s | rho=%.2f%n",
                            done, totalRuns, rc.learnerName,
                            rc.driftFolder, rc.filename.replace(".arff", ""), rc.rho);
                }

                try {
                    runExperiment(rc.ps, rc.isSudden, learner, policy, refinedFile);
                    logCheckpoint(globalRunIndex, totalRuns);
                } catch (Exception e) {
                    synchronized (System.err) {
                        System.err.printf("[ERROR] %s | %s | %s | rho=%.2f%n  %s%n",
                                rc.driftFolder, rc.filename, rc.learnerName, rc.rho, e.getMessage());
                        e.printStackTrace();
                    }
                }
            }));
        }

        pool.shutdown();
        pool.awaitTermination(Long.MAX_VALUE, TimeUnit.HOURS);

        long elapsed = (System.currentTimeMillis() - wallStart) / 1000;
        String summary = String.format("All %d runs complete in %ds. Results: %s",
                totalRuns, elapsed, OUTPUT_ROOT);
        System.out.printf("%n=== %s ===%n", summary);
        return summary;
    }

    @Override
    public Class<?> getTaskResultType() {
        return String.class;
    }

    // ── Run configuration ─────────────────────────────────────────────────────

    static class RunConfig {
        final int runIndex;
        final String driftFolder;
        final String filename;
        final boolean isSudden;
        final PreloadedStream ps;
        final String learnerName;
        final LearnerFactory factory;
        final double rho;

        RunConfig(int runIndex, String driftFolder, String filename, boolean isSudden,
                  PreloadedStream ps, String learnerName, LearnerFactory factory,
                  double rho) {
            this.runIndex = runIndex;
            this.driftFolder = driftFolder;
            this.filename = filename;
            this.isSudden = isSudden;
            this.ps = ps;
            this.learnerName = learnerName;
            this.factory = factory;
            this.rho = rho;
        }
    }

    // ── Pre-loaded stream ─────────────────────────────────────────────────────

    static class PreloadedStream {
        final ArrayList<InstanceExample> instances;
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

    // ── Single experiment run with re-evaluation ──────────────────────────────

    static void runExperiment(PreloadedStream ps,
                              boolean isSudden,
                              Classifier learner,
                              VFCSMOTELabelDelayPolicy delayPolicy,
                              String refinedPath) throws Exception {

        // Per-task private header
        Instances taskDataset = new Instances(ps.header, 0);
        taskDataset.setClassIndex(ps.header.classIndex());
        InstancesHeader taskHeader = new InstancesHeader(taskDataset);

        learner.setModelContext(taskHeader);
        learner.prepareForUse();

        Queue<PendingEntry> pending = new LinkedList<>();
        boolean refinedHeaderWritten = false;
        long t = 0;
        int instanceId = 0;
        int labelsSinceLastReevaluation = 0;  // Counter for sampling

        PrintStream refinedOut = new PrintStream(new FileOutputStream(refinedPath, false), true);

        // ── Main stream loop ──────────────────────────────────────────────────
        for (int i = 0; i < ps.instances.size(); i++) {

            // Progress indicator every 1k instances
            if (i % 1000 == 0 && i > 0) {
                System.out.printf("\r  Learner %s progress: %d/%d (%.1f%%) | Pending: %d\n",
                        learner.getClass().getSimpleName(),
                        i, ps.instances.size(),
                        (i * 100.0) / ps.instances.size(),
                        pending.size());
            }

            Instance raw = ps.instances.get(i).getData().copy();
            raw.setDataset(taskDataset);
            InstanceExample example = new InstanceExample(raw);
            t++;
            instanceId++;

            // Predict at arrival time
            double[] votes = learner.getVotesForInstance(example.getData());
            int predClass = argmax(votes);

            pending.add(new PendingEntry(
                    instanceId, example, predClass, t,
                    t + delayPolicy.getDelay(t)));

            // Release all labels due at or before this timestep
            while (!pending.isEmpty() && pending.peek().releaseAt <= t) {
                PendingEntry due = pending.poll();

                // Train on this instance
                learner.trainOnInstance(due.example);

                labelsSinceLastReevaluation++;

                // RE-EVALUATE pending instances every K labels (not every label)
                if (labelsSinceLastReevaluation >= REEVALUATION_INTERVAL) {
                    labelsSinceLastReevaluation = 0;

                    if (!refinedHeaderWritten) {
                        refinedOut.println("instance_id,t_arrival,t_refinement,arrival_pred,refined_pred,delta_t");
                        refinedHeaderWritten = true;
                    }

                    for (PendingEntry stillPending : pending) {
                        double[] refinedVotes = learner.getVotesForInstance(
                                stillPending.example.getData());
                        int refinedPred = argmax(refinedVotes);

                        refinedOut.printf("%d,%d,%d,%d,%d,%d%n",
                                stillPending.instanceId,
                                stillPending.tArrival,
                                t,  // time of refinement
                                stillPending.predClass,  // original arrival prediction
                                refinedPred,  // refined prediction
                                t - stillPending.tArrival);  // time since arrival
                    }
                    refinedOut.flush();
                }
            }
        }

        // ── Flush remaining pending entries ───────────────────────────────────
        while (!pending.isEmpty()) {
            PendingEntry due = pending.poll();
            t++;

            learner.trainOnInstance(due.example);

            labelsSinceLastReevaluation++;

            // Re-evaluate with sampling during flush as well
            if (labelsSinceLastReevaluation >= REEVALUATION_INTERVAL && !pending.isEmpty()) {
                labelsSinceLastReevaluation = 0;

                if (!refinedHeaderWritten) {
                    refinedOut.println("instance_id,t_arrival,t_refinement,arrival_pred,refined_pred,delta_t");
                    refinedHeaderWritten = true;
                }

                for (PendingEntry stillPending : pending) {
                    double[] refinedVotes = learner.getVotesForInstance(
                            stillPending.example.getData());
                    int refinedPred = argmax(refinedVotes);

                    refinedOut.printf("%d,%d,%d,%d,%d,%d%n",
                            stillPending.instanceId,
                            stillPending.tArrival,
                            t,
                            stillPending.predClass,
                            refinedPred,
                            t - stillPending.tArrival);
                }
            }
        }

        refinedOut.close();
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

    // ── Pending entry ─────────────────────────────────────────────────────────

    static class PendingEntry {
        final int instanceId;
        final InstanceExample example;
        final int predClass;
        final long tArrival;
        final long releaseAt;

        PendingEntry(int instanceId, InstanceExample e, int predClass,
                     long tArrival, long releaseAt) {
            this.instanceId = instanceId;
            this.example = e;
            this.predClass = predClass;
            this.tArrival = tArrival;
            this.releaseAt = releaseAt;
        }
    }
}
