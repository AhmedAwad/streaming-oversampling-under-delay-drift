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
 * RunnerReevaluationV3_minimal
 *
 * Minimal re-evaluation runner with K=100 sampling.
 *
 * Optimizations:
 * - Skip ρ=0 (no re-evaluation data)
 * - Skip arrival file (already have from ValidationV3)
 * - Skip replay stats (already have from ValidationV3)
 * - Only log refined predictions (the new data)
 *
 * Implements Grzenda et al. (2019) re-evaluation with K=100 sampling
 *
 * Output: {stream}_{learner}__rho{X}p{Y}__refined.csv
 * Format: instance_id,t_arrival,t_refinement,arrival_pred,refined_pred,delta_t
 */
public class RunnerReevaluationV3Minimal {

    // ── Paths ─────────────────────────────────────────────────────────────────

    static final String DATA_ROOT   =
            "C:/Work/BUiD/VFC-SMOTE/data/dataverse_files/Artificial Datasets/";
    static final String OUTPUT_ROOT =
            "C:/Work/BUiD/VFC-SMOTE/results_reevaluation_rho_0_25/";

    static final String CHECKPOINT_FILE = OUTPUT_ROOT + "checkpoint.log";

    // ── Synchronization locks ─────────────────────────────────────────────────

    static final Object CHECKPOINT_LOCK = new Object();

    // ── Experiment parameters ─────────────────────────────────────────────────

    static final int    INSTANCE_LIMIT   = 100_000;
    static final int    DRIFT_SUDDEN     = 50_000;
    static final int    DRIFT_GRAD_START = 45_000;
    static final int    DRIFT_GRAD_END   = 55_000;
    static final int    DRIFT_WIDTH_W    = 10_000;

    // VFC-SMOTE paper parameters (Section 4)
    static final int    MIN_SIZE_ALLOWED = 100;
    static final double PERC_CORR_CLASS  = 1.0;

    // Re-evaluation sampling: re-evaluate every K labels (not every label)
    // K=100 → 100x data reduction while preserving recovery dynamics
    static final int REEVALUATION_INTERVAL = 100;

    // ── Parallelism ───────────────────────────────────────────────────────────

    static final int N_THREADS = Runtime.getRuntime().availableProcessors();

    // ── Dataset matrix ────────────────────────────────────────────────────────

    static final String[] DRIFT_FOLDERS = {
//            "P.y. cd",
//            "P.x_y. cd",
            "P.y_x. cd",
    };

    static final Object[][] STREAMS = {
            {"sea_1,9.arff",   true},
            {"sea_2,8.arff",   true},
            {"sea_3,7.arff",   true},
//            {"sea_4,6.arff",   true},
            {"seaG_1,9.arff",  false},
            {"seaG_2,8.arff",  false},
            {"seaG_3,7.arff",  false},
//            {"seaG_4,6.arff",  false},
//            {"sine_1,9.arff",  true},
//            {"sine_2,8.arff",  true},
//            {"sine_3,7.arff",  true},
//            {"sine_4,6.arff",  true},
//            {"sineG_1,9.arff", false},
//            {"sineG_2,8.arff", false},
//            {"sineG_3,7.arff", false},
//            {"sineG_4,6.arff", false},
    };

    static final double[] RHO_VALUES = {0.25, 1.0, 2.0};  // Skip ρ=0 (no re-evaluation data)

    // ── Learner factory ───────────────────────────────────────────────────────

    @FunctionalInterface
    interface LearnerFactory {
        Classifier create(boolean delayed);
    }

    // ── Learner registry ──────────────────────────────────────────────────────

    static final Object[][] LEARNERS = {
//            {"ARF",          (LearnerFactory) (d) -> makeARF()          },
//            {"OOB",          (LearnerFactory) (d) -> makeOOB()          },
//            {"UOB",          (LearnerFactory) (d) -> makeUOB()          },
//            {"CSMOTE",       (LearnerFactory) (d) -> makeCSmote()       },
//            {"RB",           (LearnerFactory) (d) -> makeRB()           },
//            {"VFCSMOTE_ARF", (LearnerFactory) (d) -> makeVFCSMOTE_ARF() },
            {"HAT",          (LearnerFactory) (d) -> makeHAT()          },
            {"SWT",          (LearnerFactory)  RunnerReevaluationV3Minimal::makeSWT},
            {"OzaBag",       (LearnerFactory) (d) -> makeOzaBag()       },
            {"KNN",       (LearnerFactory) (d) -> makeKNN()       },
            {"NV",       (LearnerFactory) (d) -> makeNV()       },
//            {"VFCSMOTE_HAT", (LearnerFactory) (d) -> makeVFCSMOTE_HAT() },
//            {"VFCSMOTE_NV",  (LearnerFactory) (d) -> makeVFCSMOTE_NV()  },
//            {"VFCSMOTE_KNN", (LearnerFactory) (d) -> makeVFCSMOTE_KNN() },
//            {"VFCSMOTE_SWT", (LearnerFactory)       RunnerReevaluationV1::makeVFCSMOTE_SWT},
    };

    //all 6 streams
    // learners round 1: OOB, UOB, RB, all rhos
    // Learners round 2: ARF, CSMOTE, VFC_*
    // ── Factories ─────────────────────────────────────────────────────────────

    static Classifier makeARF()    { return new AdaptiveRandomForest();  }
    static Classifier makeOOB()    { return new OOB();                   }
    static Classifier makeUOB()    { return new UOB();                   }
    static Classifier makeCSmote() { return new CSMOTE();                }
    static Classifier makeRB()     { return new RebalanceStream();       }

    static Classifier makeHAT()    { return new HoeffdingAdaptiveTree(); }
    static Classifier makeOzaBag()    { return new OzaBag();             }

    static Classifier makeKNN()    { return new kNN();             }
    static Classifier makeNV()    { return new NaiveBayes();             }
    static Classifier makeSWT(boolean delayed)    {
        TemporallyAugmentedClassifier swt = new TemporallyAugmentedClassifier();
        swt.baseLearnerOption.setCurrentObject(new AdaptiveRandomForest());
        if (delayed)
            swt.labelDelayOption.set();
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

    // ── Main ──────────────────────────────────────────────────────────────────

    public static void main(String[] args) throws Exception {

        new File(OUTPUT_ROOT).mkdirs();

        int totalRuns = DRIFT_FOLDERS.length
                * STREAMS.length
                * LEARNERS.length
                * RHO_VALUES.length;  // 3 × 16 × 10 × 4 = 1,920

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
            cp = new Checkpoint(-1, false);
        }

        int startFrom = cp.lastCompleted + 1;
        System.out.printf("=== RunnerReevaluationV3Minimal ===%n");
        System.out.printf("  Total runs : %d%n", totalRuns);
        System.out.printf("  Resuming from run: %d%n", startFrom);
        System.out.printf("  Threads    : %d%n", N_THREADS);
        System.out.printf("  Output     : %s%n%n", OUTPUT_ROOT);

        AtomicInteger completed = new AtomicInteger(startFrom);
        long wallStart = System.currentTimeMillis();

        ExecutorService pool = Executors.newFixedThreadPool(N_THREADS);
        List<Future<?>> futures = new ArrayList<>();

        // Build run list and pre-load streams
        List<RunConfig> runs = new ArrayList<>();
        int runIndex = 0;

        for (String driftFolder : DRIFT_FOLDERS) {
            for (Object[] streamEntry : STREAMS) {
                final String  filename = (String)  streamEntry[0];
                final boolean isSudden = (boolean) streamEntry[1];
                final String  filePath = DATA_ROOT + driftFolder + "/" + filename;

                final PreloadedStream ps = loadStream(filePath);
                System.out.printf("  Loaded: %s/%s (%d instances)%n",
                        driftFolder, filename, ps.instances.size());

                for (Object[] learnerEntry : LEARNERS) {
                    final String learnerName = (String) learnerEntry[0];
                    final LearnerFactory factory = (LearnerFactory) learnerEntry[1];

                    for (double rho : RHO_VALUES) {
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
        System.out.printf("%n=== All %d runs complete in %ds. Results: %s ===%n",
                totalRuns, elapsed, OUTPUT_ROOT);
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

            // Progress indicator every 10k instances
            if (i % 1000 == 0 && i > 0) {
//                System.out.printf("  [Progress] %d/%d (%.1f%%) | t=%d | pending=%d%n",
//                        i, ps.instances.size(), (i * 100.0) / ps.instances.size(), t, pending.size());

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