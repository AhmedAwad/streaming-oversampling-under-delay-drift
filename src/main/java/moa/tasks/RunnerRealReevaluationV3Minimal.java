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
import moa.streams.ArffFileStream;
import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.Instances;
import com.yahoo.labs.samoa.instances.InstancesHeader;

import java.io.*;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.LinkedList;
import java.util.List;
import java.util.Queue;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * RunnerRealReevaluationV3Minimal
 *
 * Real-dataset counterpart of RunnerReevaluationV3Minimal.
 *
 * Key differences from the synthetic version:
 *   - Delay is parameterised as a PERCENTAGE of stream size (Δ = δ% · streamSize),
 *     mirroring RunnerRealV2 — there is no drift width W on real data, so the
 *     ρ = Δ/W concept does not apply.
 *   - Delay is CONSTANT across the stream (no rho-based policy near a drift point),
 *     because real datasets have unknown / multiple drift points.
 *   - δ = 0% is skipped (no re-evaluation data — matches the synthetic skip of ρ = 0).
 *
 * Optimizations (kept from V3Minimal):
 *   - Skip arrival file (already produced by RunnerRealV2)
 *   - Skip replay stats (already produced by RunnerRealV2)
 *   - Only log refined predictions (the new data)
 *   - K = 100 re-evaluation sampling
 *
 * Implements Grzenda et al. (2019) re-evaluation with K=100 sampling.
 *
 * Output: {dataset}__{learner}__delta{X}p{Y}pct__refined.csv
 * Format: instance_id,t_arrival,t_refinement,arrival_pred,refined_pred,delta_t
 */
public class RunnerRealReevaluationV3Minimal {

    // ── Paths ─────────────────────────────────────────────────────────────────

    static final String DATA_ROOT   =
            "C:/Work/BUiD/VFC-SMOTE/data/dataverse_files/Real Datasets/";
    static final String OUTPUT_ROOT =
            "C:/Work/BUiD/VFC-SMOTE/results_real_reevaluation_new_dataset/";

    static final String CHECKPOINT_FILE = OUTPUT_ROOT + "checkpoint.log";

    // ── Synchronization locks ─────────────────────────────────────────────────

    static final Object CHECKPOINT_LOCK = new Object();

    // ── Experiment parameters ─────────────────────────────────────────────────

    // VFC-SMOTE paper parameters (Section 4)
    static final int    MIN_SIZE_ALLOWED = 100;
    static final double PERC_CORR_CLASS  = 1.0;

    // Re-evaluation sampling: re-evaluate every K labels (not every label)
    // K=100 → 100x data reduction while preserving recovery dynamics
    static final int REEVALUATION_INTERVAL = 100;

    // ── Parallelism ───────────────────────────────────────────────────────────

    static final int N_THREADS = Runtime.getRuntime().availableProcessors();

    // ── Dataset registry ──────────────────────────────────────────────────────
    // {filename, displayName, streamSize}
    static final Object[][] DATASETS = {
//            {"Elec.arff",   "Elec",   45_312},
//            {"KDDCup.arff", "KDDCup", 494_021},
//            {"PAKDD.arff",  "PAKDD",  50_000},
            {"ForestCoverType.arff",                 "Covertype",  581_012},
            {"INSECTS-abrupt_imbalanced.arff",       "Insects",    355_275},
            {"creditcard.arff",                      "CreditCard", 284_807},
    };

    // Percentage-based delays for fair cross-dataset comparison.
    // Skip 0% (no re-evaluation data — same logic as skipping ρ=0 in the synthetic runner).
    static final double[] DELAY_PERCENTAGES = {0.001, 0.005, 0.01};  // 0.1%, 0.5%, 1%

    // ── Learner factory ───────────────────────────────────────────────────────

    @FunctionalInterface
    interface LearnerFactory {
        Classifier create(boolean delayed);
    }

    // ── Learner registry ──────────────────────────────────────────────────────
    // All learners listed; comment in/out as needed for selective runs.

    static final Object[][] LEARNERS = {
            {"ARF",          (LearnerFactory) (d) -> makeARF()          },
            {"OOB",          (LearnerFactory) (d) -> makeOOB()          },
            {"UOB",          (LearnerFactory) (d) -> makeUOB()          },
            {"CSMOTE",       (LearnerFactory) (d) -> makeCSmote()       },
            {"RB",           (LearnerFactory) (d) -> makeRB()           },
            {"VFCSMOTE_ARF", (LearnerFactory) (d) -> makeVFCSMOTE_ARF() },
            {"HAT",          (LearnerFactory) (d) -> makeHAT()          },
            {"SWT",          (LearnerFactory)  RunnerRealReevaluationV3Minimal::makeSWT},
            {"OzaBag",       (LearnerFactory) (d) -> makeOzaBag()       },
            {"KNN",          (LearnerFactory) (d) -> makeKNN()          },
            {"NV",           (LearnerFactory) (d) -> makeNV()           },
            {"VFCSMOTE_HAT", (LearnerFactory) (d) -> makeVFCSMOTE_HAT() },
            {"VFCSMOTE_NV",  (LearnerFactory) (d) -> makeVFCSMOTE_NV()  },
            {"VFCSMOTE_KNN", (LearnerFactory) (d) -> makeVFCSMOTE_KNN() },
            {"VFCSMOTE_SWT", (LearnerFactory)  RunnerRealReevaluationV3Minimal::makeVFCSMOTE_SWT},
    };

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

    // ── Checkpoint ────────────────────────────────────────────────────────────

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

    /**
     * Record that ONE run finished. Appends only that run's line.
     * Never writes SUCCESS — that is main()'s job, after the pool drains.
     */
    static void logCheckpoint(int runNumber) throws IOException {
        synchronized (CHECKPOINT_LOCK) {
            try (PrintWriter pw = new PrintWriter(new FileWriter(CHECKPOINT_FILE, true))) {
                pw.println("RUN " + runNumber + " COMPLETE");
                pw.flush();
            }
        }
    }

    /** Append the SUCCESS marker. Called once, by main(), after all runs finish. */
    static void logSuccess(int totalRuns) throws IOException {
        synchronized (CHECKPOINT_LOCK) {
            try (PrintWriter pw = new PrintWriter(new FileWriter(CHECKPOINT_FILE, true))) {
                pw.println("SUCCESS - ALL " + totalRuns + " RUNS COMPLETED");
                pw.flush();
            }
        }
    }

    // ── Main ──────────────────────────────────────────────────────────────────

//    public static void main(String[] args) throws Exception {
//
//        new File(OUTPUT_ROOT).mkdirs();
//
//        int totalRuns = DATASETS.length
//                * LEARNERS.length
//                * DELAY_PERCENTAGES.length;
//
//        Checkpoint cp = readCheckpoint();
//
//        if (cp.success) {
//            System.out.println("=== Previous run completed successfully ===");
//            System.out.print("Restart from beginning? (y/n): ");
//            BufferedReader reader = new BufferedReader(new InputStreamReader(System.in));
//            String response = reader.readLine().trim().toLowerCase();
//            if (!response.equals("y")) {
//                System.out.println("Exiting. Delete checkpoint.log to force restart.");
//                return;
//            }
//            new File(CHECKPOINT_FILE).delete();
//            cp = new Checkpoint(-1, false);
//        }
//
//        int startFrom = cp.lastCompleted + 1;
//        System.out.printf("=== RunnerRealReevaluationV3Minimal ===%n");
//        System.out.printf("  Total runs : %d%n", totalRuns);
//        System.out.printf("  Resuming from run: %d%n", startFrom);
//        System.out.printf("  Threads    : %d%n", N_THREADS);
//        System.out.printf("  Output     : %s%n%n", OUTPUT_ROOT);
//
//        AtomicInteger completed = new AtomicInteger(startFrom);
//        long wallStart = System.currentTimeMillis();
//
//        ExecutorService pool = Executors.newFixedThreadPool(N_THREADS);
//        List<Future<?>> futures = new ArrayList<>();
//
//        // Build run list and pre-load streams
//        List<RunConfig> runs = new ArrayList<>();
//        int runIndex = 0;
//
//        for (Object[] datasetEntry : DATASETS) {
//            final String filename     = (String) datasetEntry[0];
//            final String displayName  = (String) datasetEntry[1];
//            final int    streamSize   = (int)    datasetEntry[2];
//            final String filePath     = DATA_ROOT + filename;
//
//            final PreloadedStream ps = loadStream(filePath, streamSize);
//            System.out.printf("  Loaded: %s (%d instances)%n",
//                    filename, ps.instances.size());
//
//            for (Object[] learnerEntry : LEARNERS) {
//                final String         learnerName = (String)         learnerEntry[0];
//                final LearnerFactory factory     = (LearnerFactory) learnerEntry[1];
//
//                for (double deltaPct : DELAY_PERCENTAGES) {
//                    runs.add(new RunConfig(
//                            runIndex++, displayName, filename, streamSize,
//                            ps, learnerName, factory, deltaPct));
//                }
//            }
//        }
//
//        System.out.println();
//
//        // Execute runs
//        for (int i = startFrom; i < runs.size(); i++) {
//            final int globalRunIndex = i;
//            final RunConfig rc = runs.get(i);
//
//            futures.add(pool.submit(() -> {
//                // Constant delay: Δ = δ% · streamSize (rounded to int)
//                int delta = (int) Math.round(rc.deltaPct * rc.streamSize);
//
//                boolean delayed = (delta > 0);
//                Classifier learner = rc.factory.create(delayed);
//
//                // File naming mirrors RunnerRealV2's delta{X.X}pct convention.
//                // Example: Elec__VFCSMOTE_ARF__delta0p5pct__refined.csv
//                String deltaTag = ("delta" + (rc.deltaPct * 100.0) + "pct").replace(".", "p");
//
//                String baseFilename = OUTPUT_ROOT
//                        + rc.displayName     + "__"
//                        + rc.learnerName     + "__"
//                        + deltaTag;
//
//                String refinedFile = baseFilename + "__refined.csv";
//
//                int done = completed.incrementAndGet();
//                synchronized (System.out) {
//                    System.out.printf("[%4d/%d] %-15s | %-12s | δ=%.3f%% (Δ=%d)%n",
//                            done, totalRuns, rc.learnerName,
//                            rc.displayName, rc.deltaPct * 100.0, delta);
//                }
//
//                try {
//                    runExperiment(rc.ps, learner, delta, refinedFile);
//                    logCheckpoint(globalRunIndex, totalRuns);
//                } catch (Exception e) {
//                    synchronized (System.err) {
//                        System.err.printf("[ERROR] %s | %s | δ=%.3f%%%n  %s%n",
//                                rc.displayName, rc.learnerName, rc.deltaPct * 100.0,
//                                e.getMessage());
//                        e.printStackTrace();
//                    }
//                }
//            }));
//        }
//
//        pool.shutdown();
//        pool.awaitTermination(Long.MAX_VALUE, TimeUnit.HOURS);
//
//        long elapsed = (System.currentTimeMillis() - wallStart) / 1000;
//        System.out.printf("%n=== All %d runs complete in %ds. Results: %s ===%n",
//                totalRuns, elapsed, OUTPUT_ROOT);
//    }

    public static void main(String[] args) throws Exception {

        new File(OUTPUT_ROOT).mkdirs();

        int totalRuns = DATASETS.length
                * LEARNERS.length
                * DELAY_PERCENTAGES.length;

        Checkpoint cp = readCheckpoint();

        if (cp.success) {
            System.out.println("=== Previous run completed successfully ===");
            System.out.print("Restart from beginning? (y/n): ");
            BufferedReader reader = new BufferedReader(new InputStreamReader(System.in));
            String response = reader.readLine().trim().toLowerCase();
            if (!response.equals("y")) {
                System.out.println("Exiting. Delete checkpoint.log to force restart.");
                return;
            }
            new File(CHECKPOINT_FILE).delete();
            cp = new Checkpoint(new java.util.HashSet<>(), false);
        }

        final java.util.Set<Integer> alreadyDone = cp.completedRuns;
        System.out.printf("=== RunnerRealReevaluationV3Minimal ===%n");
        System.out.printf("  Total runs : %d%n", totalRuns);
        System.out.printf("  Already completed: %d%n", alreadyDone.size());
        System.out.printf("  Remaining  : %d%n", totalRuns - alreadyDone.size());
        System.out.printf("  Threads    : %d%n", N_THREADS);
        System.out.printf("  Output     : %s%n%n", OUTPUT_ROOT);

        AtomicInteger completed = new AtomicInteger(alreadyDone.size());
        long wallStart = System.currentTimeMillis();

        ExecutorService pool = Executors.newFixedThreadPool(N_THREADS);
        List<Future<?>> futures = new ArrayList<>();

        // Build run list and pre-load streams
        List<RunConfig> runs = new ArrayList<>();
        int runIndex = 0;

        for (Object[] datasetEntry : DATASETS) {
            final String filename     = (String) datasetEntry[0];
            final String displayName  = (String) datasetEntry[1];
            final int    streamSize   = (int)    datasetEntry[2];
            final String filePath     = DATA_ROOT + filename;

            final PreloadedStream ps = loadStream(filePath, streamSize);
            System.out.printf("  Loaded: %s (%d instances)%n",
                    filename, ps.instances.size());

            for (Object[] learnerEntry : LEARNERS) {
                final String         learnerName = (String)         learnerEntry[0];
                final LearnerFactory factory     = (LearnerFactory) learnerEntry[1];

                for (double deltaPct : DELAY_PERCENTAGES) {
                    runs.add(new RunConfig(
                            runIndex++, displayName, filename, streamSize,
                            ps, learnerName, factory, deltaPct));
                }
            }
        }

        System.out.println();

        // Tracks whether every submitted run finished without throwing.
        final java.util.concurrent.atomic.AtomicBoolean allRunsOk =
                new java.util.concurrent.atomic.AtomicBoolean(true);

        // Execute runs — skip any already recorded complete in the checkpoint.
        for (int i = 0; i < runs.size(); i++) {
            if (alreadyDone.contains(i)) {
                continue;  // finished in a previous session — do not re-run
            }
            final int globalRunIndex = i;
            final RunConfig rc = runs.get(i);

            futures.add(pool.submit(() -> {
                // Constant delay: Δ = δ% · streamSize (rounded to int)
                int delta = (int) Math.round(rc.deltaPct * rc.streamSize);

                boolean delayed = (delta > 0);
                Classifier learner = rc.factory.create(delayed);

                // File naming mirrors RunnerRealV2's delta{X.X}pct convention.
                String deltaTag = ("delta" + (rc.deltaPct * 100.0) + "pct").replace(".", "p");

                String baseFilename = OUTPUT_ROOT
                        + rc.displayName     + "__"
                        + rc.learnerName     + "__"
                        + deltaTag;

                String refinedFile = baseFilename + "__refined.csv";

                int done = completed.incrementAndGet();
                synchronized (System.out) {
                    System.out.printf("[%4d/%d] STARTED  %-15s | %-12s | δ=%.3f%% (Δ=%d)%n",
                            done, totalRuns, rc.learnerName,
                            rc.displayName, rc.deltaPct * 100.0, delta);
                }

                try {
                    runExperiment(rc.ps, learner, delta, refinedFile);
                    // Logged ONLY after runExperiment returns — run genuinely finished.
                    logCheckpoint(globalRunIndex);
                    synchronized (System.out) {
                        System.out.printf("         FINISHED %-15s | %-12s | δ=%.3f%%%n",
                                rc.learnerName, rc.displayName, rc.deltaPct * 100.0);
                    }
                } catch (Exception e) {
                    allRunsOk.set(false);  // a failure means we must NOT claim SUCCESS
                    synchronized (System.err) {
                        System.err.printf("[ERROR] %s | %s | δ=%.3f%%%n  %s%n",
                                rc.displayName, rc.learnerName, rc.deltaPct * 100.0,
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

        if (allRunsOk.get() && everyRunDone) {
            logSuccess(totalRuns);
            System.out.printf("%n=== SUCCESS: all %d runs complete in %ds. Results: %s ===%n",
                    totalRuns, elapsed, OUTPUT_ROOT);
        } else {
            int missing = totalRuns - finalCp.completedRuns.size();
            System.out.printf("%n=== INCOMPLETE: %d/%d runs done (%d missing/failed) "
                            + "in %ds. Re-run to resume. Results: %s ===%n",
                    finalCp.completedRuns.size(), totalRuns, missing,
                    elapsed, OUTPUT_ROOT);
        }
    }
    // ── Run configuration ─────────────────────────────────────────────────────

    static class RunConfig {
        final int runIndex;
        final String displayName;
        final String filename;
        final int streamSize;
        final PreloadedStream ps;
        final String learnerName;
        final LearnerFactory factory;
        final double deltaPct;

        RunConfig(int runIndex, String displayName, String filename, int streamSize,
                  PreloadedStream ps, String learnerName, LearnerFactory factory,
                  double deltaPct) {
            this.runIndex    = runIndex;
            this.displayName = displayName;
            this.filename    = filename;
            this.streamSize  = streamSize;
            this.ps          = ps;
            this.learnerName = learnerName;
            this.factory     = factory;
            this.deltaPct    = deltaPct;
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

    static PreloadedStream loadStream(String arffPath, int instanceLimit) throws Exception {
        ArffFileStream stream = new ArffFileStream(arffPath, -1);
        stream.prepareForUse();
        ArrayList<InstanceExample> instances = new ArrayList<>(instanceLimit);
        int count = 0;
        while (stream.hasMoreInstances() && count < instanceLimit) {
            instances.add((InstanceExample) stream.nextInstance());
            count++;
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
