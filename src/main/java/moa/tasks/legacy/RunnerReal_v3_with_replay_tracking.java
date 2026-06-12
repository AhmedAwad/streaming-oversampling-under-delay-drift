package moa.tasks.legacy;

import moa.classifiers.Classifier;
import moa.classifiers.bayes.NaiveBayes;
import moa.classifiers.lazy.kNN;
import moa.classifiers.meta.AdaptiveRandomForest;
import moa.classifiers.meta.TemporallyAugmentedClassifier;
import moa.classifiers.meta.imbalanced.others.CSMOTE;
import moa.classifiers.meta.imbalanced.VFCSMOTE;
import moa.classifiers.meta.imbalanced.onlinebagging.OOB;
import moa.classifiers.meta.imbalanced.onlinebagging.UOB;
import moa.classifiers.meta.imbalanced.others.RebalanceStream;

import moa.classifiers.trees.HoeffdingAdaptiveTree;
import moa.core.InstanceExample;
import moa.streams.ArffFileStream;
import com.yahoo.labs.samoa.instances.DenseInstance;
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
import java.util.Random;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * RunnerReal_v3 with Replay Tracking
 *
 * Real dataset experiments with percentage-based delays and replay/synthetic tracking.
 *
 * Scope:
 *   3 datasets × 15 learners × 4 delay% = 180 runs
 *   Learners: 5 VFCSMOTE variants + 5 baselines + 5 ECHO variants
 *
 * Delay parameterization:
 *   Δ ∈ {0%, 0.1%, 0.5%, 1.0%} of stream size for fair cross-dataset comparison
 *
 * Replay tracking:
 *   - VFC-SMOTE/CSMOTE: cumulative synthetics generated
 *   - OOB/UOB: cumulative resampled instances
 *   - RebalanceStream: cumulative synthetics generated
 *   - ECHO: cumulative replayed instances
 *
 * Output: results_real_v3_replay/
 *   - {dataset}__{learner}__delta{X.X}pct.csv (performance)
 *   - {dataset}__{learner}__delta{X.X}pct__replayStats.csv (overhead)
 * Checkpoint: results_real_v3_replay/checkpoint.log
 */
public class RunnerReal_v3_with_replay_tracking {

    // ── Paths ─────────────────────────────────────────────────────────────────

    static final String DATA_ROOT   =
            "F:/Work/BUiD/VFC-SMOTE/data/dataverse_files/Real Datasets/";
    static final String OUTPUT_ROOT =
            "C:/Work/BUiD/streaming-oversampling-under-delay-drift/results_real_v3_replay/";
    static final String CHECKPOINT_FILE =
            OUTPUT_ROOT + "checkpoint.log";

    // ── Checkpoint lock for thread-safe logging ───────────────────────────────

    static final Object CHECKPOINT_LOCK = new Object();

    // ── Experiment parameters ─────────────────────────────────────────────────

    static final int    MIN_SIZE_ALLOWED = 100;
    static final double PERC_CORR_CLASS  = 1.0;

    // ECHO hyperparameters
    static final int    ECHO_CAPACITY      = 20_000;
    static final int    ECHO_WARMUP        = 100;
    static final double ECHO_TAU           = 0.1;
    static final double ECHO_EMA_BETA      = 0.9;
    static final double ECHO_TRACE_LAMBDA  = 0.5;
    static final double ECHO_DRIFT_THRESH  = 0.05;
    static final int    ECHO_DRIFT_COOLDOWN= 10_000;
    static final double ECHO_ETA           = 0.0001;
    static final double ECHO_ETA_BOOST     = 0.0005;
    static final double ECHO_KAPPA         = 2.0;
    static final int    ECHO_K_MIN         = 1;
    static final int    ECHO_K_MAX         = 20;
    static final double ECHO_C_BUDGET      = 10.0;
    static final double ECHO_RATE_EMA_BETA = 0.9;
    static final double ECHO_RATE_THRESHOLD= 5.0;

    // ── Parallelism ───────────────────────────────────────────────────────────

    static final int N_THREADS = Runtime.getRuntime().availableProcessors();

    // ── Dataset registry ──────────────────────────────────────────────────────

    static final Object[][] DATASETS = {
            {"Elec.arff",   "Elec",   45_312},
            {"KDDCup.arff", "KDDCup", 494_021},
            {"PAKDD.arff",  "PAKDD",  50_000},
    };

    // Percentage-based delays for fair cross-dataset comparison
    static final double[] DELAY_PERCENTAGES = {0.0, 0.001, 0.005, 0.01};  // 0%, 0.1%, 0.5%, 1%

    // ── Learner registry ──────────────────────────────────────────────────────

    @FunctionalInterface
    interface LearnerFactory {
        Classifier create(boolean delayed);
    }

    static final Object[][] LEARNERS = {
            {"ARF",          (LearnerFactory) (d) -> makeARF()          },
            {"OOB",          (LearnerFactory) (d) -> makeOOB()          },
            {"UOB",          (LearnerFactory) (d) -> makeUOB()          },
            {"CSMOTE",       (LearnerFactory) (d) -> makeCSmote()       },
            {"RB",           (LearnerFactory) (d) -> makeRB()           },
            {"VFCSMOTE_ARF", (LearnerFactory) (d) -> makeVFCSMOTE_ARF() },
            {"VFCSMOTE_HAT", (LearnerFactory) (d) -> makeVFCSMOTE_HAT() },
            {"VFCSMOTE_NV",  (LearnerFactory) (d) -> makeVFCSMOTE_NV()  },
            {"VFCSMOTE_KNN", (LearnerFactory) (d) -> makeVFCSMOTE_KNN() },
            {"VFCSMOTE_SWT", (LearnerFactory)       RunnerReal_v3_with_replay_tracking::makeVFCSMOTE_SWT},
            {"ECHO_ARF",     (LearnerFactory) (d) -> makeECHO_ARF()     },
            {"ECHO_HAT",     (LearnerFactory) (d) -> makeECHO_HAT()     },
            {"ECHO_KNN",     (LearnerFactory) (d) -> makeECHO_KNN()     },
            {"ECHO_NV",      (LearnerFactory) (d) -> makeECHO_NV()      },
            {"ECHO_SWT",     (LearnerFactory) (d) -> makeECHO_SWT()     },
    };

    // ── Factories ─────────────────────────────────────────────────────────────

    static Classifier makeARF()    { return new AdaptiveRandomForest();  }
    static Classifier makeOOB()    { return new OOB();                   }
    static Classifier makeUOB()    { return new UOB();                   }
    static Classifier makeCSmote() { return new CSMOTE();                }
    static Classifier makeRB()     { return new RebalanceStream();       }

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



    static Classifier makeECHO_ARF() { return new AdaptiveRandomForest(); }
    static Classifier makeECHO_HAT() { return new HoeffdingAdaptiveTree(); }
    static Classifier makeECHO_KNN() { return new kNN(); }
    static Classifier makeECHO_NV()  { return new NaiveBayes(); }
    static Classifier makeECHO_SWT() {
        TemporallyAugmentedClassifier swt = new TemporallyAugmentedClassifier();
        swt.baseLearnerOption.setCurrentObject(new AdaptiveRandomForest());
        swt.labelDelayOption.set();
        return swt;
    }

    // ── Checkpoint management ─────────────────────────────────────────────────

    static class Checkpoint {
        int lastCompleted;  // Last successfully completed run number (0-indexed)
        boolean success;    // True if all runs completed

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

            // Parse: "RUN 42 COMPLETE"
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

        int totalRuns = DATASETS.length * LEARNERS.length * DELAY_PERCENTAGES.length;
        // 3 × 15 × 4 = 180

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
            // Delete checkpoint and start fresh
            new File(CHECKPOINT_FILE).delete();
            cp = new Checkpoint(-1, false);
        }

        int startFrom = cp.lastCompleted + 1;
        System.out.printf("=== RunnerReal_v3 with Replay Tracking ===%n");
        System.out.printf("  Total runs : %d%n", totalRuns);
        System.out.printf("  Resuming from run: %d%n", startFrom);
        System.out.printf("  Threads    : %d%n", N_THREADS);
        System.out.printf("  Output     : %s%n%n", OUTPUT_ROOT);

        // Show absolute Δ values per dataset
        System.out.println("  Delay percentages and absolute values:");
        System.out.printf("  %-10s %8s", "Dataset", "Size");
        for (double pct : DELAY_PERCENTAGES) 
            System.out.printf(" %10s", String.format("%.1f%%", pct*100));
        System.out.println();
        for (Object[] ds : DATASETS) {
            int size = (int) ds[2];
            System.out.printf("  %-10s %8d", ds[1], size);
            for (double pct : DELAY_PERCENTAGES) {
                int delta = (int)(pct * size);
                System.out.printf(" %10d", delta);
            }
            System.out.println();
        }
        System.out.println();

        AtomicInteger completed = new AtomicInteger(startFrom);
        long wallStart = System.currentTimeMillis();

        ExecutorService pool = Executors.newFixedThreadPool(N_THREADS);
        List<Future<?>> futures = new ArrayList<>();

        // Build run list
        List<RunConfig> runs = new ArrayList<>();
        for (Object[] dataset : DATASETS) {
            final String filename    = (String) dataset[0];
            final String datasetName = (String) dataset[1];
            final int    streamSize  = (int)    dataset[2];
            final String filePath    = DATA_ROOT + filename;

            for (Object[] learnerDef : LEARNERS) {
                final String         learnerName = (String)        learnerDef[0];
                final LearnerFactory factory     = (LearnerFactory) learnerDef[1];

                for (double delayPct : DELAY_PERCENTAGES) {
                    int delta = (int)(delayPct * streamSize);
                    runs.add(new RunConfig(
                        filePath, datasetName, streamSize,
                        learnerName, factory, delta, delayPct
                    ));
                }
            }
        }

        // Pre-load all streams
        System.out.println("Pre-loading streams...");
        PreloadedStream elec   = loadStream(DATA_ROOT + "Elec.arff");
        PreloadedStream kdd    = loadStream(DATA_ROOT + "KDDCup.arff");
        PreloadedStream pakdd  = loadStream(DATA_ROOT + "PAKDD.arff");
        System.out.printf("  Elec:   %d instances%n", elec.instances.size());
        System.out.printf("  KDDCup: %d instances%n", kdd.instances.size());
        System.out.printf("  PAKDD:  %d instances%n%n", pakdd.instances.size());

        // Execute runs
        for (int i = startFrom; i < runs.size(); i++) {
            final int runIndex = i;
            final RunConfig rc = runs.get(i);

            // Select pre-loaded stream
            final PreloadedStream ps;
            if (rc.datasetName.equals("Elec"))        ps = elec;
            else if (rc.datasetName.equals("KDDCup")) ps = kdd;
            else                                      ps = pakdd;

            futures.add(pool.submit(() -> {
                String outFile = OUTPUT_ROOT
                        + rc.datasetName + "__"
                        + rc.learnerName + "__"
                        + String.format("delta%.1fpct", rc.delayPct * 100)
                        + ".csv";

                String replayFile = OUTPUT_ROOT
                        + rc.datasetName + "__"
                        + rc.learnerName + "__"
                        + String.format("delta%.1fpct", rc.delayPct * 100)
                        + "__replayStats.csv";

                int done = completed.incrementAndGet();
                synchronized (System.out) {
                    System.out.printf("[%3d/%d] %-14s | %-8s | Δ=%-6d (%.2f%%)%n",
                            done, totalRuns, rc.learnerName, rc.datasetName,
                            rc.delta, rc.delayPct * 100);
                }

                try {
                    Classifier learner = rc.factory.create(rc.delta > 0);


                    int replayCount = runExperiment(ps, rc.datasetName, rc.streamSize,
                            rc.learnerName, learner, rc.delta, outFile);

                    // Log replay stats
                    logReplayStats(replayFile, rc.learnerName, rc.delayPct, replayCount);

                    logCheckpoint(runIndex, totalRuns);
                } catch (Exception e) {
                    synchronized (System.err) {
                        System.err.printf("[ERROR] %s | %s | Δ=%d (%.2f%%)%n  %s%n",
                                rc.datasetName, rc.learnerName, rc.delta, rc.delayPct*100, e.getMessage());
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
        final String filePath;
        final String datasetName;
        final int streamSize;
        final String learnerName;
        final LearnerFactory factory;
        final int delta;
        final double delayPct;

        RunConfig(String filePath, String datasetName, int streamSize,
                  String learnerName, LearnerFactory factory, int delta, double delayPct) {
            this.filePath = filePath;
            this.datasetName = datasetName;
            this.streamSize = streamSize;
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

    // ── Single experiment run ─────────────────────────────────────────────────

    static int runExperiment(PreloadedStream ps,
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
        int                 echoReplayCount = 0;

        PrintStream out =
                new PrintStream(new FileOutputStream(outputPath, false));

        // ── Main stream loop ──────────────────────────────────────────────────
        for (int i = 0; i < ps.instances.size(); i++) {

            Instance raw = ps.instances.get(i).getData().copy();
            raw.setDataset(taskDataset);
            InstanceExample example = new InstanceExample(raw);
            t++;

            // Predict at arrival time
            double[] votes     = learner.getVotesForInstance(example.getData());
            int      predClass = argmax(votes);

            pending.add(new PendingEntry(
                    example, votes, predClass, t, t + delta));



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

        // Extract replay count from learner
        int totalReplayed = extractReplayCount(learner, learnerName, echoReplayCount);
        return totalReplayed;
    }

    // ── Extract replay count ──────────────────────────────────────────────────

    static int extractReplayCount(Classifier learner, String learnerName, int echoCount) {
        if (learnerName.startsWith("ECHO")) {
            return echoCount;
        } else if (learner instanceof VFCSMOTE) {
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
        return 0;  // ARF has no oversampling
    }

    // ── Log replay stats ──────────────────────────────────────────────────────

    static void logReplayStats(String path, String learner, double delayPct, int count)
            throws IOException {
        try (PrintWriter pw = new PrintWriter(new FileWriter(path, false))) {
            pw.println("learner,delta_pct,n_replayed");
            pw.printf("%s,%.3f,%d%n", learner, delayPct, count);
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

    static double[] extractFeatures(Instance instance) {
        int classIndex = instance.classIndex();
        int numAttr    = instance.numAttributes();
        double[] features = new double[numAttr - 1];
        int j = 0;
        for (int i = 0; i < numAttr; i++) {
            if (i != classIndex) features[j++] = instance.value(i);
        }
        return features;
    }

    static InstanceExample createReplayInstance(double[] features,
                                                int classLabel,
                                                Instances dataset) {
        int classIndex = dataset.classIndex();
        double[] vals  = new double[dataset.numAttributes()];
        int j = 0;
        for (int i = 0; i < dataset.numAttributes(); i++) {
            vals[i] = (i == classIndex) ? classLabel : features[j++];
        }
        Instance inst = new DenseInstance(1.0, vals);
        inst.setDataset(dataset);
        return new InstanceExample(inst);
    }

    // ── Pending entry ─────────────────────────────────────────────────────────

    static class PendingEntry {
        final InstanceExample example;
        final double[]        votes;
        final int             predClass;
        final long            tArrival;
        final long            releaseAt;

        PendingEntry(InstanceExample e, double[] votes, int predClass,
                     long tArrival, long releaseAt) {
            this.example   = e;
            this.votes     = votes;
            this.predClass = predClass;
            this.tArrival  = tArrival;
            this.releaseAt = releaseAt;
        }
    }
}
