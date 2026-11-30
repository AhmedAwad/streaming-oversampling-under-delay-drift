package moa.tasks;

import moa.classifiers.AbstractClassifier;
import moa.classifiers.Classifier;
import moa.classifiers.bayes.NaiveBayes;
import moa.classifiers.lazy.kNN;
import moa.classifiers.meta.AdaptiveRandomForest;
import moa.classifiers.meta.OzaBag;
import moa.classifiers.meta.TemporallyAugmentedClassifier;
import moa.classifiers.meta.imbalanced.others.CSMOTE;
import moa.classifiers.meta.imbalanced.VFCSMOTE;
import moa.classifiers.meta.imbalanced.onlinebagging.OOB;
import moa.classifiers.meta.imbalanced.onlinebagging.UOB;
import moa.classifiers.meta.imbalanced.others.RebalanceStream;
import moa.classifiers.trees.HoeffdingAdaptiveTree;
import moa.core.InstanceExample;
import moa.core.ObjectRepository;
import moa.core.TimingUtils;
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
 * RunnerRealDelay
 *
 * Parameterised MOA task: real-dataset prequential runner with replay/synthetic
 * tracking. NO re-evaluation — each instance is predicted once at arrival and logged
 * (RQ1 arrival predictions + RQ3 replay overhead).
 *
 * Invoke via the shaded jar, e.g.:
 *   java -jar target/echo-1.0.0.jar "RunnerRealDelay
 *        -d <dataRoot> -o <outputDir> -l ARF;VFCSMOTE_ARF -r 0.0;0.005"
 *
 * List-valued options are SEMICOLON-separated. Each dataset entry is
 * "file.arff" or "file.arff:DisplayName"; the display name (default = filename stem)
 * is used in output filenames. Stream size is read from the loaded file and the
 * delay is Δ = round(δ% · size).
 *
 * Output:
 *   {dataset}__{learner}__delta{X}p{Y}pct.csv             (per-release events)
 *   {dataset}__{learner}__delta{X}p{Y}pct__replayStats.csv (overhead)
 *
 * Checkpoint: set-based; runs may finish out of order. SUCCESS is written only after
 * the pool drains AND every run index is present AND no worker threw. Resume re-runs
 * only the missing indices (assuming datasets/learners/deltas are unchanged).
 */
public class RunnerRealDelay extends ClassificationMainTask {

    private static final long serialVersionUID = 1L;

    @Override
    public String getPurposeString() {
        return "Real-dataset delay sweep (datasets x learners x delay%) with replay/synthetic "
             + "tracking. Logs per-release arrival predictions (RQ1) and replay overhead (RQ3).";
    }

    // ── Options ────────────────────────────────────────────────────────────────

    public FileOption dataRootOption = new FileOption(
            "dataRoot", 'd',
            "Directory containing the real-dataset ARFF files.",
            "C:/Work/BUiD/VFC-SMOTE/data/dataverse_files/Real Datasets/", null, true);

    public FileOption outputDirOption = new FileOption(
            "outputDir", 'o',
            "Directory for per-cell CSV outputs and checkpoint.log.",
            "C:/Work/BUiD/VFC-SMOTE/results_real_v3_replay/", null, true);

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
            + "0.0 is the no-delay baseline.",
            "0.0;0.001;0.005;0.01");

    public StringOption seedsOption = new StringOption(
            "seeds", 'S',
            "Semicolon-separated random seeds; each (dataset, learner, delta) cell is run once "
            + "per seed. Stochastic learners honour it via setRandomSeed; deterministic ones "
            + "(KNN, NV) simply repeat. Paper default \"1\"; revision uses \"1;2;3;4;5;6;7;8;9;10\".",
            "1");

    public IntOption threadsOption = new IntOption(
            "threads", 't',
            "Number of worker threads for the parallel sweep.",
            Runtime.getRuntime().availableProcessors(), 1, Integer.MAX_VALUE);

    // ── Runtime configuration (set from options at task start) ──────────────────

    static String DATA_ROOT;
    static String OUTPUT_ROOT;
    static String CHECKPOINT_FILE;

    // VFC-SMOTE paper parameters (Section 4) — fixed
    static final int    MIN_SIZE_ALLOWED = 100;
    static final double PERC_CORR_CLASS  = 1.0;

    // ── Checkpoint lock for thread-safe logging ───────────────────────────────

    static final Object CHECKPOINT_LOCK = new Object();

    // ── Learner factory ───────────────────────────────────────────────────────

    @FunctionalInterface
    interface LearnerFactory {
        Classifier create(boolean delayed, int seed);
    }

    /** Full learner registry; the -l option selects an ordered subset of these keys. */
    static LinkedHashMap<String, LearnerFactory> buildRegistry() {
        LinkedHashMap<String, LearnerFactory> m = new LinkedHashMap<>();
        m.put("ARF",          (d, s) -> makeARF(s));
        m.put("HAT",          (d, s) -> makeHAT(s));
        m.put("KNN",          (d, s) -> makeKNN(s));
        m.put("NV",           (d, s) -> makeNV(s));
        m.put("SWT",          RunnerRealDelay::makeSWT);
        m.put("OzaBag",       (d, s) -> makeOzaBag(s));
        m.put("CSMOTE",       (d, s) -> makeCSmote(s));
        m.put("RB",           (d, s) -> makeRB(s));
        // Matched cheap-base variants (fairness check): same oversampler, HAT base.
        m.put("CSMOTE_HAT",   (d, s) -> makeCSmoteHAT(s));
        m.put("RB_HAT",       (d, s) -> makeRBHAT(s));
        m.put("OOB",          (d, s) -> makeOOB(s));
        m.put("UOB",          (d, s) -> makeUOB(s));
        m.put("VFCSMOTE_ARF", (d, s) -> makeVFCSMOTE_ARF(s));
        m.put("VFCSMOTE_HAT", (d, s) -> makeVFCSMOTE_HAT(s));
        m.put("VFCSMOTE_KNN", (d, s) -> makeVFCSMOTE_KNN(s));
        m.put("VFCSMOTE_NV",  (d, s) -> makeVFCSMOTE_NV(s));
        m.put("VFCSMOTE_SWT", RunnerRealDelay::makeVFCSMOTE_SWT);
        return m;
    }

    // ── Factories ─────────────────────────────────────────────────────────────

    /** A default AdaptiveRandomForest seeded through its public API. */
    static AdaptiveRandomForest seededARF(int seed) {
        AdaptiveRandomForest a = new AdaptiveRandomForest();
        a.setRandomSeed(seed);
        return a;
    }

    static Classifier makeARF(int seed)    { return seededARF(seed); }
    static Classifier makeOOB(int seed)    { OOB o = new OOB(); seed(o, seed); return o; }
    static Classifier makeUOB(int seed)    { UOB o = new UOB(); seed(o, seed); return o; }
    static Classifier makeCSmote(int seed) { CSMOTE c = new CSMOTE(); seed(c, seed); return c; }
    static Classifier makeRB(int seed)     { RebalanceStream r = new RebalanceStream(); seed(r, seed); return r; }
    static Classifier makeCSmoteHAT(int seed) { CSMOTE c = new CSMOTE(); c.baseLearnerOption.setCurrentObject(makeHAT(seed)); seed(c, seed); return c; }
    static Classifier makeRBHAT(int seed)     { RebalanceStream r = new RebalanceStream(); r.baseLearnerOption.setCurrentObject(makeHAT(seed)); seed(r, seed); return r; }
    static Classifier makeHAT(int seed)    { HoeffdingAdaptiveTree h = new HoeffdingAdaptiveTree(); h.setRandomSeed(seed); return h; }
    static Classifier makeOzaBag(int seed) { OzaBag o = new OzaBag(); o.setRandomSeed(seed); return o; }
    static Classifier makeKNN(int seed)    { return new kNN();        }   // deterministic
    static Classifier makeNV(int seed)     { return new NaiveBayes(); }   // deterministic

    static VFCSMOTE makeVFCSMOTE(Classifier base, int seed) {
        VFCSMOTE v = new VFCSMOTE();
        v.minSizeAllowedOption.setValue(MIN_SIZE_ALLOWED);
        v.percentageCorrectlyClassifiedOption.setValue(PERC_CORR_CLASS);
        if (base != null) v.baseLearnerOption.setCurrentObject(base);
        v.setRandomSeed(seed);
        return v;
    }

    static Classifier makeSWT(boolean delayed, int seed) {
        TemporallyAugmentedClassifier swt = new TemporallyAugmentedClassifier();
        swt.baseLearnerOption.setCurrentObject(seededARF(seed));
        swt.setRandomSeed(seed);
        if (delayed) swt.labelDelayOption.set();
        return swt;
    }

    static Classifier makeVFCSMOTE_ARF(int seed) { return makeVFCSMOTE(seededARF(seed), seed);          }
    static Classifier makeVFCSMOTE_HAT(int seed) { HoeffdingAdaptiveTree h = new HoeffdingAdaptiveTree();
                                                   h.setRandomSeed(seed); return makeVFCSMOTE(h, seed); }
    static Classifier makeVFCSMOTE_NV(int seed)  { return makeVFCSMOTE(new NaiveBayes(), seed);         }
    static Classifier makeVFCSMOTE_KNN(int seed) { return makeVFCSMOTE(new kNN(), seed);                }

    static Classifier makeVFCSMOTE_SWT(boolean delayed, int seed) {
        TemporallyAugmentedClassifier swt = new TemporallyAugmentedClassifier();
        swt.baseLearnerOption.setCurrentObject(seededARF(seed));
        swt.setRandomSeed(seed);
        if (delayed) swt.labelDelayOption.set();
        return makeVFCSMOTE(swt, seed);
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

    static int[] parseInts(String s) {
        List<String> parts = splitList(s);
        int[] d = new int[parts.size()];
        for (int i = 0; i < parts.size(); i++) d[i] = Integer.parseInt(parts.get(i));
        return d;
    }

    /** Seed every component that exposes a seed via its public API (no internals touched). */
    static void seed(Classifier learner, int seed) {
        if (learner instanceof AbstractClassifier) {
            ((AbstractClassifier) learner).setRandomSeed(seed);
        }
        if (learner instanceof OOB) {           // also covers UOB (extends OOB)
            ((OOB) learner).randomSeedOption.setValue(seed);
        }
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
        RunnerRealDelay task = new RunnerRealDelay();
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
            throw new RuntimeException("RunnerRealDelay failed: " + e.getMessage(), e);
        }
    }

    String runSweep(TaskMonitor monitor) throws Exception {

        DATA_ROOT       = withTrailingSlash(dataRootOption.getValue());
        OUTPUT_ROOT     = withTrailingSlash(outputDirOption.getValue());
        CHECKPOINT_FILE = OUTPUT_ROOT + "checkpoint.log";
        int nThreads    = threadsOption.getValue();

        List<DatasetSpec> specs       = parseDatasets(datasetsOption.getValue());
        List<String>      learnerNames = splitList(learnersOption.getValue());
        double[]          deltaPcts    = parseDoubles(deltaPercentsOption.getValue());
        int[]             seedValues   = parseInts(seedsOption.getValue());

        TimingUtils.enablePreciseTiming();

        LinkedHashMap<String, LearnerFactory> registry = buildRegistry();
        for (String name : learnerNames) {
            if (!registry.containsKey(name)) {
                throw new IllegalArgumentException(
                        "Unknown learner key '" + name + "'. Known keys: " + registry.keySet());
            }
        }

        new File(OUTPUT_ROOT).mkdirs();

        int totalRuns = specs.size() * learnerNames.size() * deltaPcts.length * seedValues.length;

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
        monitor.setCurrentActivity("RunnerRealDelay: " + totalRuns + " runs", -1.0);
        System.out.printf("=== RunnerRealDelay ===%n");
        System.out.printf("  Total runs : %d%n", totalRuns);
        System.out.printf("  Already completed: %d%n", alreadyDone.size());
        System.out.printf("  Remaining  : %d%n", totalRuns - alreadyDone.size());
        System.out.printf("  Threads    : %d%n", nThreads);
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

        // Show absolute Δ values per dataset
        System.out.println();
        System.out.printf("  %-12s %8s", "Dataset", "Size");
        for (double pct : deltaPcts)
            System.out.printf(" %10s", String.format("%.1f%%", pct * 100));
        System.out.println();
        for (int s = 0; s < specs.size(); s++) {
            System.out.printf("  %-12s %8d", specs.get(s).display, sizes.get(s));
            for (double pct : deltaPcts)
                System.out.printf(" %10d", (int) Math.round(pct * sizes.get(s)));
            System.out.println();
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
                    for (int seed : seedValues) {
                        runs.add(new RunConfig(
                                sp.display, ps, size, learnerName, factory, delta, delayPct, seed));
                    }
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
                // File naming: dot replaced with 'p', locale-independent.
                String deltaTag = ("delta" + (rc.delayPct * 100.0) + "pct").replace(".", "p");

                String seedTag = "__seed" + rc.seed;

                String outFile = OUTPUT_ROOT
                        + rc.datasetName + "__"
                        + rc.learnerName + "__"
                        + deltaTag + seedTag
                        + ".csv";

                String replayFile = OUTPUT_ROOT
                        + rc.datasetName + "__"
                        + rc.learnerName + "__"
                        + deltaTag + seedTag
                        + "__replayStats.csv";

                String costFile = OUTPUT_ROOT
                        + rc.datasetName + "__"
                        + rc.learnerName + "__"
                        + deltaTag + seedTag
                        + "__costStats.csv";

                int done = completed.incrementAndGet();
                synchronized (System.out) {
                    System.out.printf("[%3d/%d] STARTED  %-14s | %-8s | Δ=%-6d (%.2f%%) | seed=%d%n",
                            done, totalRuns, rc.learnerName, rc.datasetName,
                            rc.delta, rc.delayPct * 100, rc.seed);
                }

                try {
                    Classifier learner = rc.factory.create(rc.delta > 0, rc.seed);

                    RunStats stats = runExperiment(rc.ps, rc.datasetName, rc.streamSize,
                            rc.learnerName, learner, rc.delta, outFile);

                    logReplayStats(replayFile, rc.learnerName, rc.delayPct, rc.seed, stats.replayed);
                    logCostStats(costFile, rc.learnerName, rc.delayPct, rc.seed, stats);

                    // Logged ONLY after both files are written — run genuinely finished.
                    logCheckpoint(runIndex);

                    synchronized (System.out) {
                        System.out.printf("         FINISHED %-14s | %-8s | Δ=%-6d (%.2f%%)%n",
                                rc.learnerName, rc.datasetName,
                                rc.delta, rc.delayPct * 100);
                    }
                } catch (Exception e) {
                    allRunsOk.set(false);  // a failure means we must NOT claim SUCCESS
                    synchronized (System.err) {
                        System.err.printf("[ERROR] %s | %s | Δ=%d (%.2f%%)%n  %s%n",
                                rc.datasetName, rc.learnerName, rc.delta, rc.delayPct * 100,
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
        final int streamSize;
        final String learnerName;
        final LearnerFactory factory;
        final int delta;
        final double delayPct;
        final int seed;

        RunConfig(String datasetName, PreloadedStream ps, int streamSize,
                  String learnerName, LearnerFactory factory, int delta, double delayPct,
                  int seed) {
            this.datasetName = datasetName;
            this.ps = ps;
            this.streamSize = streamSize;
            this.learnerName = learnerName;
            this.factory = factory;
            this.delta = delta;
            this.delayPct = delayPct;
            this.seed = seed;
        }
    }

    // ── Per-run statistics (cost axis for RQ4) ─────────────────────────────────

    static class RunStats {
        final int    replayed;
        final long   wallNs;
        final long   cpuNs;
        final long   modelBytes;
        final long   pendingMax;
        final double pendingMean;
        final long   instances;

        RunStats(int replayed, long wallNs, long cpuNs, long modelBytes,
                 long pendingMax, double pendingMean, long instances) {
            this.replayed    = replayed;
            this.wallNs      = wallNs;
            this.cpuNs       = cpuNs;
            this.modelBytes  = modelBytes;
            this.pendingMax  = pendingMax;
            this.pendingMean = pendingMean;
            this.instances   = instances;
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

    // ── Single experiment run ─────────────────────────────────────────────────

    static RunStats runExperiment(PreloadedStream ps,
                             String datasetName,
                             int streamSize,
                             String learnerName,
                             Classifier learner,
                             int delta,
                             String outputPath) throws Exception {

        Instances taskDataset = new Instances(ps.header, 0);
        taskDataset.setClassIndex(ps.header.classIndex());
        InstancesHeader taskHeader = new InstancesHeader(taskDataset);

        learner.setModelContext(taskHeader);
        learner.prepareForUse();

        Queue<PendingEntry> pending      = new LinkedList<>();
        boolean             headerWritten = false;
        long                t             = 0;

        long pendingMax = 0, pendingSum = 0, pendingSamples = 0;
        long wallStart = System.nanoTime();
        long cpuStart  = TimingUtils.getNanoCPUTimeOfCurrentThread();

        PrintStream out =
                new PrintStream(new FileOutputStream(outputPath, false));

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

            // Predict at arrival time
            double[] votes     = learner.getVotesForInstance(example.getData());
            int      predClass = argmax(votes);

            pending.add(new PendingEntry(
                    example, predClass, t, t + delta));

            // Release all labels due at or before this timestep
            while (!pending.isEmpty() && pending.peek().releaseAt <= t) {
                PendingEntry due       = pending.poll();
                int          trueClass = (int) due.example.getData().classValue();

                // Log raw event
                if (!headerWritten) {
                    out.println("t_arrival,t_release,true_class,pred_class");
                    headerWritten = true;
                }
                out.printf("%d,%d,%d,%d%n",
                        due.tArrival, t, trueClass, due.predClass);

                // Train on real
                learner.trainOnInstance(due.example);
            }

            long qs = pending.size();
            if (qs > pendingMax) pendingMax = qs;
            pendingSum += qs;
            pendingSamples++;
        }

        // ── Flush remaining pending entries ───────────────────────────────────
        while (!pending.isEmpty()) {
            PendingEntry due       = pending.poll();
            t++;
            int trueClass = (int) due.example.getData().classValue();

            if (!headerWritten) {
                out.println("t_arrival,t_release,true_class,pred_class");
                headerWritten = true;
            }
            out.printf("%d,%d,%d,%d%n",
                    due.tArrival, t, trueClass, due.predClass);

            learner.trainOnInstance(due.example);
        }

        out.close();

        long wallNs = System.nanoTime() - wallStart;
        long cpuNs  = TimingUtils.getNanoCPUTimeOfCurrentThread() - cpuStart;
        long modelBytes = learner.measureByteSize();
        double pendingMean = pendingSamples > 0 ? (double) pendingSum / pendingSamples : 0.0;

        return new RunStats(extractReplayCount(learner), wallNs, cpuNs, modelBytes,
                            pendingMax, pendingMean, ps.instances.size());
    }

    // ── Extract replay count ──────────────────────────────────────────────────

    static int extractReplayCount(Classifier learner) {
        if (learner instanceof VFCSMOTE) {
            return ((VFCSMOTE) learner).getCumulativeSyntheticsGenerated();
        } else if (learner instanceof CSMOTE) {
            return ((CSMOTE) learner).getCumulativeSyntheticsGenerated();
        } else if (learner instanceof RebalanceStream) {
            return ((RebalanceStream) learner).getCumulativeSyntheticsGenerated();
        } else if (learner instanceof OOB) {
            return ((OOB) learner).getCumulativeResampledInstances();
        } else if (learner instanceof UOB) {
            return ((UOB) learner).getCumulativeResampledInstances();
        }
        return 0;  // ARF / bare learners have no oversampling
    }

    // ── Log replay stats ──────────────────────────────────────────────────────

    static void logReplayStats(String path, String learner, double delayPct, int seed, int count)
            throws IOException {
        try (PrintWriter pw = new PrintWriter(new FileWriter(path, false))) {
            pw.println("learner,delta_pct,seed,n_replayed");
            pw.printf("%s,%.3f,%d,%d%n", learner, delayPct, seed, count);
        }
    }

    // ── Cost stats (runtime / memory / queue) — addresses RQ4 ──────────────────

    static void logCostStats(String path, String learner, double delayPct, int seed, RunStats s)
            throws IOException {
        try (PrintWriter pw = new PrintWriter(new FileWriter(path, false))) {
            pw.println("learner,delta_pct,seed,n_instances,wall_ms,cpu_ms,model_bytes,"
                    + "pending_max,pending_mean,n_replayed");
            pw.printf("%s,%.3f,%d,%d,%.3f,%.3f,%d,%d,%.2f,%d%n",
                    learner, delayPct, seed, s.instances,
                    s.wallNs / 1e6, s.cpuNs / 1e6, s.modelBytes,
                    s.pendingMax, s.pendingMean, s.replayed);
        }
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
        final InstanceExample example;
        final int             predClass;
        final long            tArrival;
        final long            releaseAt;

        PendingEntry(InstanceExample e, int predClass,
                     long tArrival, long releaseAt) {
            this.example   = e;
            this.predClass = predClass;
            this.tArrival  = tArrival;
            this.releaseAt = releaseAt;
        }
    }
}
