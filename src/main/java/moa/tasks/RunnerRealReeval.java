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
 * RunnerRealReeval
 *
 * Parameterised MOA task: real-dataset counterpart of RunnerSyntheticReeval.
 * Implements the Grzenda et al. (2019) re-evaluation protocol with K-sampling (RQ2).
 *
 * Differences from the synthetic version:
 *   - Delay is a PERCENTAGE of stream size (Δ = round(δ% · size)); there is no drift
 *     width W on real data, so the ρ = Δ/W concept does not apply.
 *   - Delay is constant across the stream (real datasets have unknown/multiple drifts).
 *   - δ = 0% yields no refinement data and is normally omitted.
 *
 * Invoke via the shaded jar, e.g.:
 *   java -jar target/echo-1.0.0.jar "RunnerRealReeval
 *        -d <dataRoot> -o <outputDir> -l VFCSMOTE_ARF -r 0.005"
 *
 * List-valued options are SEMICOLON-separated. Each dataset entry is "file.arff" or
 * "file.arff:DisplayName"; stream size is read from the loaded file.
 *
 * Output: {dataset}__{learner}__delta{X}p{Y}pct__refined.csv
 *   columns: instance_id,t_arrival,t_refinement,arrival_pred,refined_pred,delta_t
 *
 * Checkpoint: set-based; SUCCESS only after the pool drains AND every run index is
 * present AND no worker threw. Resume re-runs only the missing indices.
 */
public class RunnerRealReeval extends ClassificationMainTask {

    private static final long serialVersionUID = 1L;

    @Override
    public String getPurposeString() {
        return "Real-dataset re-evaluation sweep (Grzenda 2019, K-sampled): re-predicts pending "
             + "instances during the delay window to measure recovery (RQ2).";
    }

    // ── Options ────────────────────────────────────────────────────────────────

    public FileOption dataRootOption = new FileOption(
            "dataRoot", 'd',
            "Directory containing the real-dataset ARFF files.",
            "C:/Work/BUiD/VFC-SMOTE/data/dataverse_files/Real Datasets/", null, true);

    public FileOption outputDirOption = new FileOption(
            "outputDir", 'o',
            "Directory for per-cell refined CSV outputs and checkpoint.log.",
            "C:/Work/BUiD/VFC-SMOTE/results_real_reevaluation_new_dataset/", null, true);

    public StringOption datasetsOption = new StringOption(
            "datasets", 's',
            "Semicolon-separated datasets, each 'file.arff' or 'file.arff:DisplayName'. "
            + "DisplayName (default = filename stem) is used in output names.",
            "ForestCoverType.arff:Covertype;"
            + "INSECTS-abrupt_imbalanced.arff:Insects;"
            + "creditcard.arff:CreditCard");

    public StringOption learnersOption = new StringOption(
            "learners", 'l',
            "Semicolon-separated learner keys. Known keys: ARF, HAT, KNN, NV, SWT, OzaBag, "
            + "CSMOTE, RB, OOB, UOB, VFCSMOTE_ARF, VFCSMOTE_HAT, VFCSMOTE_KNN, VFCSMOTE_NV, "
            + "VFCSMOTE_SWT.",
            "ARF;HAT;KNN;NV;SWT;OzaBag;CSMOTE;RB;OOB;UOB;"
            + "VFCSMOTE_ARF;VFCSMOTE_HAT;VFCSMOTE_KNN;VFCSMOTE_NV;VFCSMOTE_SWT");

    public StringOption deltaPercentsOption = new StringOption(
            "deltaPercents", 'r',
            "Semicolon-separated delays as a fraction of stream size (0.001 = 0.1%). "
            + "0.0 yields no refinement data and is normally omitted.",
            "0.001;0.005;0.01");

    public IntOption reevalIntervalOption = new IntOption(
            "reevalInterval", 'k',
            "Re-evaluate the pending queue every K label releases (K-sampling).",
            100, 1, Integer.MAX_VALUE);

    public IntOption threadsOption = new IntOption(
            "threads", 't',
            "Number of worker threads for the parallel sweep.",
            Runtime.getRuntime().availableProcessors(), 1, Integer.MAX_VALUE);

    // ── Runtime configuration (set from options at task start) ──────────────────

    static String DATA_ROOT;
    static String OUTPUT_ROOT;
    static String CHECKPOINT_FILE;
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
        m.put("SWT",          RunnerRealReeval::makeSWT);
        m.put("OzaBag",       (d) -> makeOzaBag());
        m.put("CSMOTE",       (d) -> makeCSmote());
        m.put("RB",           (d) -> makeRB());
        m.put("OOB",          (d) -> makeOOB());
        m.put("UOB",          (d) -> makeUOB());
        m.put("VFCSMOTE_ARF", (d) -> makeVFCSMOTE_ARF());
        m.put("VFCSMOTE_HAT", (d) -> makeVFCSMOTE_HAT());
        m.put("VFCSMOTE_KNN", (d) -> makeVFCSMOTE_KNN());
        m.put("VFCSMOTE_NV",  (d) -> makeVFCSMOTE_NV());
        m.put("VFCSMOTE_SWT", RunnerRealReeval::makeVFCSMOTE_SWT);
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

    static Classifier makeVFCSMOTE_ARF() { return makeVFCSMOTE(null);                          }
    static Classifier makeVFCSMOTE_HAT() { return makeVFCSMOTE(new HoeffdingAdaptiveTree());   }
    static Classifier makeVFCSMOTE_NV()  { return makeVFCSMOTE(new NaiveBayes());              }
    static Classifier makeVFCSMOTE_KNN() { return makeVFCSMOTE(new kNN());                     }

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

    // ── Checkpoint management ─────────────────────────────────────────────────

    static class Checkpoint {
        final java.util.Set<Integer> completedRuns;
        final boolean success;

        Checkpoint(java.util.Set<Integer> completedRuns, boolean success) {
            this.completedRuns = completedRuns;
            this.success = success;
        }
    }

    static Checkpoint readCheckpoint() {
        File f = new File(CHECKPOINT_FILE);
        java.util.Set<Integer> completed = new java.util.HashSet<>();
        if (!f.exists()) return new Checkpoint(completed, false);

        try {
            List<String> lines = Files.readAllLines(Paths.get(CHECKPOINT_FILE));
            boolean success = false;

            for (String line : lines) {
                if (line.contains("SUCCESS")) {
                    success = true;
                    continue;
                }
                if (line.contains("RUN") && line.contains("COMPLETE")) {
                    String[] parts = line.trim().split("\\s+");
                    try {
                        completed.add(Integer.parseInt(parts[1]));
                    } catch (NumberFormatException ignored) {
                        // malformed line — skip
                    }
                }
            }
            return new Checkpoint(completed, success);
        } catch (Exception e) {
            System.err.println("Error reading checkpoint: " + e.getMessage());
            return new Checkpoint(completed, false);
        }
    }

    /** Record that ONE run finished. Appends only that run's line. */
    static void logCheckpoint(int runNumber) throws IOException {
        synchronized (CHECKPOINT_LOCK) {
            try (PrintWriter pw = new PrintWriter(new FileWriter(CHECKPOINT_FILE, true))) {
                pw.println("RUN " + runNumber + " COMPLETE");
                pw.flush();
            }
        }
    }

    /** Append the SUCCESS marker. Called once, after all runs finish. */
    static void logSuccess(int totalRuns) throws IOException {
        synchronized (CHECKPOINT_LOCK) {
            try (PrintWriter pw = new PrintWriter(new FileWriter(CHECKPOINT_FILE, true))) {
                pw.println("SUCCESS - ALL " + totalRuns + " RUNS COMPLETED");
                pw.flush();
            }
        }
    }

    // ── Convenience entry point for direct (IDE / -cp) execution ────────────────

    public static void main(String[] args) throws Exception {
        RunnerRealReeval task = new RunnerRealReeval();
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
            throw new RuntimeException("RunnerRealReeval failed: " + e.getMessage(), e);
        }
    }

    String runSweep(TaskMonitor monitor) throws Exception {

        DATA_ROOT             = withTrailingSlash(dataRootOption.getValue());
        OUTPUT_ROOT           = withTrailingSlash(outputDirOption.getValue());
        CHECKPOINT_FILE       = OUTPUT_ROOT + "checkpoint.log";
        REEVALUATION_INTERVAL = reevalIntervalOption.getValue();
        int nThreads          = threadsOption.getValue();

        List<DatasetSpec> specs        = parseDatasets(datasetsOption.getValue());
        List<String>      learnerNames = splitList(learnersOption.getValue());
        double[]          deltaPcts    = parseDoubles(deltaPercentsOption.getValue());

        LinkedHashMap<String, LearnerFactory> registry = buildRegistry();
        for (String name : learnerNames) {
            if (!registry.containsKey(name)) {
                throw new IllegalArgumentException(
                        "Unknown learner key '" + name + "'. Known keys: " + registry.keySet());
            }
        }

        new File(OUTPUT_ROOT).mkdirs();

        int totalRuns = specs.size() * learnerNames.size() * deltaPcts.length;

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
            cp = new Checkpoint(new java.util.HashSet<>(), false);
        }

        final java.util.Set<Integer> alreadyDone = cp.completedRuns;
        monitor.setCurrentActivity("RunnerRealReeval: " + totalRuns + " runs", -1.0);
        System.out.printf("=== RunnerRealReeval ===%n");
        System.out.printf("  Total runs : %d%n", totalRuns);
        System.out.printf("  Already completed: %d%n", alreadyDone.size());
        System.out.printf("  Remaining  : %d%n", totalRuns - alreadyDone.size());
        System.out.printf("  Threads    : %d%n", nThreads);
        System.out.printf("  K (reeval) : %d%n", REEVALUATION_INTERVAL);
        System.out.printf("  Learners   : %s%n", learnerNames);
        System.out.printf("  Output     : %s%n%n", OUTPUT_ROOT);

        // Pre-load all streams (size read from the file, not hardcoded)
        System.out.println("Pre-loading streams...");
        List<PreloadedStream> preloaded = new ArrayList<>();
        List<Integer>         sizes     = new ArrayList<>();
        for (DatasetSpec sp : specs) {
            PreloadedStream ps = loadStream(DATA_ROOT + sp.file);
            preloaded.add(ps);
            sizes.add(ps.instances.size());
            System.out.printf("  %-12s (%s): %d instances%n",
                    sp.display, sp.file, ps.instances.size());
        }
        System.out.println();

        AtomicInteger completed = new AtomicInteger(alreadyDone.size());
        long wallStart = System.currentTimeMillis();

        ExecutorService pool = Executors.newFixedThreadPool(nThreads);
        List<Future<?>> futures = new ArrayList<>();

        // Build run list (delta computed from the loaded stream size)
        List<RunConfig> runs = new ArrayList<>();
        for (int s = 0; s < specs.size(); s++) {
            final DatasetSpec     sp   = specs.get(s);
            final PreloadedStream ps   = preloaded.get(s);
            final int             size = sizes.get(s);

            for (String learnerName : learnerNames) {
                final LearnerFactory factory = registry.get(learnerName);

                for (double delayPct : deltaPcts) {
                    int delta = (int) Math.round(delayPct * size);
                    runs.add(new RunConfig(sp.display, ps, learnerName, factory, delta, delayPct));
                }
            }
        }

        // Tracks whether every submitted run finished without throwing.
        final java.util.concurrent.atomic.AtomicBoolean allRunsOk =
                new java.util.concurrent.atomic.AtomicBoolean(true);

        // Execute runs — skip any already recorded complete in the checkpoint.
        for (int i = 0; i < runs.size(); i++) {
            if (alreadyDone.contains(i)) {
                continue;  // finished in a previous session — do not re-run
            }
            final int runIndex = i;
            final RunConfig rc = runs.get(i);

            futures.add(pool.submit(() -> {
                String deltaTag = ("delta" + (rc.delayPct * 100.0) + "pct").replace(".", "p");

                String refinedFile = OUTPUT_ROOT
                        + rc.datasetName + "__"
                        + rc.learnerName + "__"
                        + deltaTag
                        + "__refined.csv";

                int done = completed.incrementAndGet();
                synchronized (System.out) {
                    System.out.printf("[%4d/%d] STARTED  %-15s | %-12s | δ=%.3f%% (Δ=%d)%n",
                            done, totalRuns, rc.learnerName,
                            rc.datasetName, rc.delayPct * 100.0, rc.delta);
                }

                try {
                    Classifier learner = rc.factory.create(rc.delta > 0);

                    runExperiment(rc.ps, learner, rc.delta, refinedFile);

                    // Logged ONLY after runExperiment returns — run genuinely finished.
                    logCheckpoint(runIndex);
                    synchronized (System.out) {
                        System.out.printf("         FINISHED %-15s | %-12s | δ=%.3f%%%n",
                                rc.learnerName, rc.datasetName, rc.delayPct * 100.0);
                    }
                } catch (Exception e) {
                    allRunsOk.set(false);  // a failure means we must NOT claim SUCCESS
                    synchronized (System.err) {
                        System.err.printf("[ERROR] %s | %s | δ=%.3f%%%n  %s%n",
                                rc.datasetName, rc.learnerName, rc.delayPct * 100.0,
                                e.getMessage());
                        e.printStackTrace();
                    }
                }
            }));
        }

        pool.shutdown();
        pool.awaitTermination(Long.MAX_VALUE, TimeUnit.HOURS);

        // ── Barrier reached: every worker thread has terminated ───────────────
        for (Future<?> fut : futures) {
            try {
                fut.get();
            } catch (Exception e) {
                allRunsOk.set(false);
                System.err.println("[ERROR] Run failed: " + e.getMessage());
            }
        }

        // Re-read the checkpoint and confirm EVERY run index is present.
        Checkpoint finalCp = readCheckpoint();
        boolean everyRunDone = finalCp.completedRuns.size() == totalRuns;

        long elapsed = (System.currentTimeMillis() - wallStart) / 1000;

        String summary;
        if (allRunsOk.get() && everyRunDone) {
            logSuccess(totalRuns);
            summary = String.format("SUCCESS: all %d runs complete in %ds. Results: %s",
                    totalRuns, elapsed, OUTPUT_ROOT);
        } else {
            int missing = totalRuns - finalCp.completedRuns.size();
            summary = String.format("INCOMPLETE: %d/%d runs done (%d missing/failed) in %ds. "
                            + "Re-run to resume. Results: %s",
                    finalCp.completedRuns.size(), totalRuns, missing, elapsed, OUTPUT_ROOT);
        }
        System.out.printf("%n=== %s ===%n", summary);
        return summary;
    }

    @Override
    public Class<?> getTaskResultType() {
        return String.class;
    }

    // ── Run configuration ─────────────────────────────────────────────────────

    static class RunConfig {
        final String datasetName;
        final PreloadedStream ps;
        final String learnerName;
        final LearnerFactory factory;
        final int delta;
        final double delayPct;

        RunConfig(String datasetName, PreloadedStream ps, String learnerName,
                  LearnerFactory factory, int delta, double delayPct) {
            this.datasetName = datasetName;
            this.ps = ps;
            this.learnerName = learnerName;
            this.factory = factory;
            this.delta = delta;
            this.delayPct = delayPct;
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
        ArrayList<InstanceExample> instances = new ArrayList<>(500_000);
        while (stream.hasMoreInstances()) {
            instances.add((InstanceExample) stream.nextInstance());
        }
        return new PreloadedStream(instances, stream.getHeader());
    }

    // ── Single experiment run with re-evaluation ──────────────────────────────

    static void runExperiment(PreloadedStream ps,
                              Classifier learner,
                              int delta,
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
        int labelsSinceLastReevaluation = 0;

        PrintStream refinedOut = new PrintStream(new FileOutputStream(refinedPath, false), true);

        // ── Main stream loop ──────────────────────────────────────────────────
        for (int i = 0; i < ps.instances.size(); i++) {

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

            // Constant delay (no rho policy on real data)
            pending.add(new PendingEntry(
                    instanceId, example, predClass, t, t + delta));

            // Release all labels due at or before this timestep
            while (!pending.isEmpty() && pending.peek().releaseAt <= t) {
                PendingEntry due = pending.poll();

                // Train on this instance
                learner.trainOnInstance(due.example);

                labelsSinceLastReevaluation++;

                // RE-EVALUATE pending instances every K labels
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
            this.example    = e;
            this.predClass  = predClass;
            this.tArrival   = tArrival;
            this.releaseAt  = releaseAt;
        }
    }
}
