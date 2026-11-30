package moa.tasks;

import moa.classifiers.AbstractClassifier;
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
import moa.core.TimingUtils;
import moa.streams.ArffFileStream;
import com.github.javacliparser.FileOption;
import com.github.javacliparser.FlagOption;
import com.github.javacliparser.IntOption;
import com.github.javacliparser.StringOption;
import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.Instances;
import com.yahoo.labs.samoa.instances.InstancesHeader;

import java.io.*;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedList;
import java.util.List;
import java.util.Queue;
import java.util.Set;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicBoolean;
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

    public StringOption seedsOption = new StringOption(
            "seeds", 'S',
            "Semicolon-separated random seeds; each (stream, learner, rho) cell is run once "
            + "per seed. Stochastic learners honour it via setRandomSeed; deterministic ones "
            + "(KNN, NV) simply repeat. Paper default \"1\"; revision uses \"1;2;3;4;5;6;7;8;9;10\".",
            "1");

    public IntOption reevalIntervalOption = new IntOption(
            "reevalInterval", 'k',
            "DEPRECATED / IGNORED: re-evaluation now occurs once per instance at "
                + "label release (eviction), so there is no K-sampling interval. "
                + "Flag retained only for CLI backward-compatibility.",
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

    public FlagOption resumeFromOutputsOption = new FlagOption(
            "resumeFromOutputs", 'R',
            "Resume by output: scan the output dir's *__costStats.csv for already-completed "
            + "(stream,learner,rho,seed) cells and skip them, instead of the run-index "
            + "checkpoint. Robust to enumeration changes (e.g. seed de-duplication). The "
            + "skipped set is written to resumed_skiplist.txt for auditing.");

    public FlagOption dryRunOption = new FlagOption(
            "dryRun", 'n',
            "Dry run: build the run list (applying -R skips if set), print how many cells "
            + "would be skipped and how many remain, then exit WITHOUT executing anything.");

    // ── Deterministic learners (verified from MOA 2020.07.1 bytecode: isRandomizable()
    //    == false, no Random, no seed in factory; the reeval pipeline is seed-invariant).
    //    They produce identical output for every seed, so only ONE seed is run for them.
    //    SWT (ARF-based) and HAT (setRandomSeed) ARE stochastic and keep the full seed set.
    static final Set<String> DETERMINISTIC_LEARNERS =
            new HashSet<>(Arrays.asList("NV", "KNN", "CSMOTE_HAT", "RB_HAT"));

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
    static final Object COST_STATS_LOCK = new Object();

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
        m.put("SWT",          RunnerSyntheticReeval::makeSWT);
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
        m.put("VFCSMOTE_SWT", RunnerSyntheticReeval::makeVFCSMOTE_SWT);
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

    static Classifier makeSWT(boolean delayed, int seed) {
        TemporallyAugmentedClassifier swt = new TemporallyAugmentedClassifier();
        swt.baseLearnerOption.setCurrentObject(seededARF(seed));
        swt.setRandomSeed(seed);
        if (delayed) swt.labelDelayOption.set();
        return swt;
    }

    static VFCSMOTE makeVFCSMOTE(Classifier base, int seed) {
        VFCSMOTE v = new VFCSMOTE();
        v.minSizeAllowedOption.setValue(MIN_SIZE_ALLOWED);
        v.percentageCorrectlyClassifiedOption.setValue(PERC_CORR_CLASS);
        if (base != null) v.baseLearnerOption.setCurrentObject(base);
        v.setRandomSeed(seed);
        return v;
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
        logCheckpoint(runNumber, totalRuns, true);
    }

    static void logCheckpoint(int runNumber, int totalRuns, boolean allowAutoSuccess)
            throws IOException {
        synchronized (CHECKPOINT_LOCK) {
            try (PrintWriter pw = new PrintWriter(new FileWriter(CHECKPOINT_FILE, true))) {
                pw.println("RUN " + runNumber + " COMPLETE");
                if (allowAutoSuccess && runNumber == totalRuns - 1) {
                    pw.println("SUCCESS - ALL " + totalRuns + " RUNS COMPLETED");
                }
                pw.flush();
            }
        }
    }

    /** Per-cell identity key = output base name minus OUTPUT_ROOT and the file suffix.
     *  Used by -R to match completed cells independently of the run-index enumeration. */
    static String relativeBaseKey(String driftFolder, String filename,
                                  String learner, double rho, int seed) {
        return driftFolder.replace(".", "_").replace(" ", "_") + "__"
             + filename.replace(".arff", "")                   + "__"
             + learner                                         + "__"
             + ("rho" + rho).replace(".", "p")                 + "__"
             + "seed" + seed;
    }

    /** Scan OUTPUT_ROOT for *__costStats.csv and return the set of completed cell keys.
     *  A costStats row is appended only when a cell finishes, so each row proves a
     *  completed cell. The drift/stream prefix comes from the file name and the
     *  learner/rho/seed from the row — together they rebuild the same relativeBaseKey. */
    static Set<String> buildCompletedSet() throws IOException {
        Set<String> done = new HashSet<>();
        File dir = new File(OUTPUT_ROOT);
        File[] costFiles = dir.listFiles((d, name) -> name.endsWith("__costStats.csv"));
        if (costFiles == null) return done;
        for (File cf : costFiles) {
            String fn = cf.getName();
            String prefix = fn.substring(0, fn.length() - "__costStats.csv".length());
            List<String> lines = Files.readAllLines(cf.toPath());
            for (int li = 1; li < lines.size(); li++) {   // row 0 is the header
                String line = lines.get(li).trim();
                if (line.isEmpty()) continue;
                String[] p = line.split(",");
                if (p.length < 3) continue;
                try {
                    String learner = p[0].trim();
                    double rho     = Double.parseDouble(p[1].trim());
                    int    seed    = Integer.parseInt(p[2].trim());
                    done.add(prefix + "__" + learner + "__"
                            + ("rho" + rho).replace(".", "p") + "__seed" + seed);
                } catch (NumberFormatException ignore) { /* skip malformed row */ }
            }
        }
        return done;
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
        int[]        seedValues   = parseInts(seedsOption.getValue());

        TimingUtils.enablePreciseTiming();

        LinkedHashMap<String, LearnerFactory> registry = buildRegistry();
        for (String name : learnerNames) {
            if (!registry.containsKey(name)) {
                throw new IllegalArgumentException(
                        "Unknown learner key '" + name + "'. Known keys: " + registry.keySet());
            }
        }

        new File(OUTPUT_ROOT).mkdirs();

        final boolean resume = resumeFromOutputsOption.isSet();
        final boolean dryRun = dryRunOption.isSet();

        // Deterministic learners run only ONE seed (see DETERMINISTIC_LEARNERS); subtract
        // their redundant (seeds-1) cells per drift×stream×rho from the total.
        int detLearners = 0;
        for (String ln : learnerNames) if (DETERMINISTIC_LEARNERS.contains(ln)) detLearners++;
        int totalRuns = driftFolders.size() * streamFiles.size()
                * learnerNames.size() * rhoValues.length * seedValues.length
                - driftFolders.size() * streamFiles.size()
                * detLearners * rhoValues.length * (seedValues.length - 1);

        // -R resume: a cell is complete iff it already has a costStats row on disk.
        final Set<String> completedSet = resume ? buildCompletedSet() : new HashSet<>();

        Checkpoint cp = readCheckpoint();

        if (!resume && cp.success) {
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

        int startFrom = resume ? 0 : cp.lastCompleted + 1;
        monitor.setCurrentActivity("RunnerSyntheticReeval: " + totalRuns + " runs", -1.0);
        System.out.printf("=== RunnerSyntheticReeval ===%n");
        System.out.printf("  Total runs : %d%n", totalRuns);
        System.out.printf("  Resuming from run: %d%n", startFrom);
        System.out.printf("  Threads    : %d%n", nThreads);
        System.out.printf("  K (reeval) : %d%n", REEVALUATION_INTERVAL);
        System.out.printf("  Learners   : %s%n", learnerNames);
        System.out.printf("  Output     : %s%n%n", OUTPUT_ROOT);

        long wallStart = System.currentTimeMillis();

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

                String costFile = OUTPUT_ROOT
                        + driftFolder.replace(".", "_").replace(" ", "_") + "__"
                        + filename.replace(".arff", "")
                        + "__costStats.csv";
                initCostStatsFile(costFile);

                for (String learnerName : learnerNames) {
                    final LearnerFactory factory = registry.get(learnerName);
                    final boolean deterministic = DETERMINISTIC_LEARNERS.contains(learnerName);

                    for (double rho : rhoValues) {
                        for (int seed : seedValues) {
                            runs.add(new RunConfig(
                                    runIndex++, driftFolder, filename, isSudden,
                                    ps, learnerName, factory, rho, seed, costFile));
                            if (deterministic) break;   // one seed suffices
                        }
                    }
                }
            }
        }

        System.out.println();

        // -R: count/audit the already-completed cells; -n: report and exit before work.
        int skipCount = 0;
        if (resume) {
            try (PrintWriter pw = new PrintWriter(new FileWriter(OUTPUT_ROOT + "resumed_skiplist.txt", false))) {
                for (RunConfig rc : runs) {
                    String key = relativeBaseKey(rc.driftFolder, rc.filename, rc.learnerName, rc.rho, rc.seed);
                    if (completedSet.contains(key)) { skipCount++; pw.println(key); }
                }
            }
            System.out.printf("  Resume (-R): %d of %d cells already complete -> skipping; %d remaining%n",
                    skipCount, totalRuns, totalRuns - skipCount);
            System.out.printf("  Audit     : %sresumed_skiplist.txt%n%n", OUTPUT_ROOT);
        }

        if (dryRun) {
            System.out.printf("=== DRY RUN: would run %d cells (%d skipped of %d). No work done. ===%n",
                    totalRuns - skipCount, skipCount, totalRuns);
            return String.format("Dry run: %d to run, %d skipped, %d total.",
                    totalRuns - skipCount, skipCount, totalRuns);
        }

        AtomicInteger completed = new AtomicInteger(resume ? skipCount : startFrom);
        final AtomicBoolean allRunsOk = new AtomicBoolean(true);
        ExecutorService pool = Executors.newFixedThreadPool(nThreads);
        List<Future<?>> futures = new ArrayList<>();

        // Execute runs
        for (int i = startFrom; i < runs.size(); i++) {
            final int globalRunIndex = i;
            final RunConfig rc = runs.get(i);

            if (resume && completedSet.contains(relativeBaseKey(
                    rc.driftFolder, rc.filename, rc.learnerName, rc.rho, rc.seed))) {
                continue;   // already complete — skip without re-running
            }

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
                Classifier learner = rc.factory.create(delayed, rc.seed);

                String baseFilename = OUTPUT_ROOT
                        + rc.driftFolder.replace(".", "_").replace(" ", "_") + "__"
                        + rc.filename.replace(".arff", "")                   + "__"
                        + rc.learnerName                                     + "__"
                        + ("rho" + rc.rho).replace(".", "p")                 + "__"
                        + ("seed" + rc.seed);

                String refinedFile = baseFilename + "__refined.csv";

                int done = completed.incrementAndGet();
                synchronized (System.out) {
                    System.out.printf("[%4d/%d] %-12s | %-12s | %-15s | rho=%.2f | seed=%d%n",
                            done, totalRuns, rc.learnerName,
                            rc.driftFolder, rc.filename.replace(".arff", ""), rc.rho, rc.seed);
                }

                try {
                    RunStats stats = runExperiment(rc.ps, rc.isSudden, learner, policy, refinedFile);
                    logCostStats(rc.costFile, rc.learnerName, rc.rho, rc.seed, stats);
                    // In -R mode the last-index cell may be skipped, so don't let the
                    // index trigger write SUCCESS; it's written explicitly after the pool.
                    logCheckpoint(globalRunIndex, totalRuns, !resume);
                } catch (Exception e) {
                    allRunsOk.set(false);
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

        // -R: SUCCESS is written here (not by the index trigger) once every cell is
        // accounted for — skipped ones plus freshly-run ones — and none errored.
        if (resume && allRunsOk.get()) {
            synchronized (CHECKPOINT_LOCK) {
                try (PrintWriter pw = new PrintWriter(new FileWriter(CHECKPOINT_FILE, true))) {
                    pw.println("SUCCESS - ALL " + totalRuns + " RUNS COMPLETED");
                }
            }
            System.out.println("Resume complete — all cells done, SUCCESS written.");
        } else if (resume) {
            System.out.println("Resume finished WITH ERRORS — SUCCESS not written; re-run with -R to retry failed cells.");
        }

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
        final int seed;
        final String costFile;

        RunConfig(int runIndex, String driftFolder, String filename, boolean isSudden,
                  PreloadedStream ps, String learnerName, LearnerFactory factory,
                  double rho, int seed, String costFile) {
            this.runIndex = runIndex;
            this.driftFolder = driftFolder;
            this.filename = filename;
            this.isSudden = isSudden;
            this.ps = ps;
            this.learnerName = learnerName;
            this.factory = factory;
            this.rho = rho;
            this.seed = seed;
            this.costFile = costFile;
        }
    }

    // ── Per-run statistics (cost axis for RQ4) ─────────────────────────────────

    static class RunStats {
        final long   reevalPredictions;
        final long   wallNs;
        final long   cpuNs;
        final long   modelBytes;
        final long   pendingMax;
        final double pendingMean;
        final long   instances;

        RunStats(long reevalPredictions, long wallNs, long cpuNs, long modelBytes,
                 long pendingMax, double pendingMean, long instances) {
            this.reevalPredictions = reevalPredictions;
            this.wallNs            = wallNs;
            this.cpuNs             = cpuNs;
            this.modelBytes        = modelBytes;
            this.pendingMax        = pendingMax;
            this.pendingMean       = pendingMean;
            this.instances         = instances;
        }
    }

    // ── Cost stats (runtime / memory / queue / re-eval) — addresses RQ4 ────────

    static void initCostStatsFile(String path) throws IOException {
        File f = new File(path);
        if (!f.exists()) {
            try (PrintWriter pw = new PrintWriter(new FileWriter(path, false))) {
                pw.println("learner,rho,seed,n_instances,wall_ms,cpu_ms,model_bytes,"
                        + "pending_max,pending_mean,reeval_predictions");
            }
        }
    }

    static void logCostStats(String path, String learner, double rho, int seed, RunStats s)
            throws IOException {
        synchronized (COST_STATS_LOCK) {
            try (PrintWriter pw = new PrintWriter(new FileWriter(path, true))) {
                pw.printf("%s,%.2f,%d,%d,%.3f,%.3f,%d,%d,%.2f,%d%n",
                        learner, rho, seed, s.instances,
                        s.wallNs / 1e6, s.cpuNs / 1e6, s.modelBytes,
                        s.pendingMax, s.pendingMean, s.reevalPredictions);
                pw.flush();
            } catch (IOException e) {
                System.err.println("ERROR writing cost stats to " + path + ": " + e.getMessage());
                throw e;
            }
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

    static RunStats runExperiment(PreloadedStream ps,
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
        // (re-evaluation now occurs once per instance at eviction; no K-tick counter)

        long reevalPreds = 0;
        long pendingMax = 0, pendingSum = 0, pendingSamples = 0;
        long wallStart = System.nanoTime();
        long cpuStart  = TimingUtils.getNanoCPUTimeOfCurrentThread();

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

                // PREDICT-AT-EVICTION: one final re-prediction at label release —
                // the prediction the model commits to at release — made BEFORE
                // training on this instance's now-arrived label. Linear cost:
                // exactly one re-prediction per delayed instance (no K-tick sweep).
                if (!refinedHeaderWritten) {
                    refinedOut.println("instance_id,t_arrival,t_refinement,arrival_pred,refined_pred,delta_t");
                    refinedHeaderWritten = true;
                }
                double[] refinedVotes = learner.getVotesForInstance(due.example.getData());
                int refinedPred = argmax(refinedVotes);
                reevalPreds++;
                refinedOut.printf("%d,%d,%d,%d,%d,%d%n",
                        due.instanceId,
                        due.tArrival,
                        t,                 // time of refinement = release time
                        due.predClass,     // arrival prediction (first)
                        refinedPred,       // final refined prediction (last before eviction)
                        t - due.tArrival); // delay experienced

                // Train on this instance (label now known)
                learner.trainOnInstance(due.example);
            }

            long qs = pending.size();
            if (qs > pendingMax) pendingMax = qs;
            pendingSum += qs;
            pendingSamples++;
        }

        // ── Flush remaining pending entries ───────────────────────────────────
        while (!pending.isEmpty()) {
            PendingEntry due = pending.poll();
            t++;

            // PREDICT-AT-EVICTION for the final flush: one re-prediction at
            // release, before training.
            if (!refinedHeaderWritten) {
                refinedOut.println("instance_id,t_arrival,t_refinement,arrival_pred,refined_pred,delta_t");
                refinedHeaderWritten = true;
            }
            double[] refinedVotes = learner.getVotesForInstance(due.example.getData());
            int refinedPred = argmax(refinedVotes);
            reevalPreds++;
            refinedOut.printf("%d,%d,%d,%d,%d,%d%n",
                    due.instanceId,
                    due.tArrival,
                    t,
                    due.predClass,
                    refinedPred,
                    t - due.tArrival);

            learner.trainOnInstance(due.example);
        }

        refinedOut.close();

        long wallNs = System.nanoTime() - wallStart;
        long cpuNs  = TimingUtils.getNanoCPUTimeOfCurrentThread() - cpuStart;
        long modelBytes = learner.measureByteSize();
        double pendingMean = pendingSamples > 0 ? (double) pendingSum / pendingSamples : 0.0;

        return new RunStats(reevalPreds, wallNs, cpuNs, modelBytes,
                            pendingMax, pendingMean, ps.instances.size());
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
