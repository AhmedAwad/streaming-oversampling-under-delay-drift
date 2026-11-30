package moa.tasks;

import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.Instances;
import com.yahoo.labs.samoa.instances.InstancesHeader;
import moa.classifiers.Classifier;
import moa.core.InstanceExample;
import moa.streams.ArffFileStream;

import java.io.FileWriter;
import java.io.PrintWriter;
import java.lang.reflect.Field;
import java.util.Collection;
import java.util.LinkedHashMap;

/**
 * Deployability MEMORY probe — measures the metric the delay/reeval runners do NOT:
 * the peak number of training instances a learner STORES, and its growth vs n.
 *
 * It deliberately REUSES the exact overlapping construction of the production
 * runners so the learner and stream are byte-identical to the experiment:
 *   - learners come from {@link RunnerRealDelay#buildRegistry()} /
 *     {@link RunnerSyntheticDelay#buildRegistry()} (same factories, same options);
 *   - streams load via the same {@code new ArffFileStream(path, -1)} path.
 * It then strips the delay/prediction/CSV machinery and runs a plain
 * train-and-sample loop, logging the buffered-instance count (reflection) and
 * MOA measureByteSize at intervals.
 *
 * Memory is seed/sweep-independent (the buffered-instance COUNT does not depend
 * on the random seed), so one seed and no δ/ρ sweep are needed.
 *
 * Usage:
 *   java -javaagent:sizeofag.jar -cp echo-1.0.0.jar moa.tasks.RunnerMemoryProbe \
 *        --track real --seed 1009 --cap 50000 --out mem.csv \
 *        --streams "data/real/PAKDD.arff:PAKDD;data/real/Elec.arff:Elec" \
 *        --learners "CSMOTE;VFCSMOTE_ARF;KNN"
 */
public class RunnerMemoryProbe {

    /** Sum instances held across all Instances-typed and Collection-typed fields, up the hierarchy. */
    static long bufferCount(Object o) {
        long n = 0;
        for (Class<?> c = o.getClass(); c != null && c != Object.class; c = c.getSuperclass()) {
            for (Field f : c.getDeclaredFields()) {
                try {
                    f.setAccessible(true);
                    Object v = f.get(o);
                    if (v instanceof Instances)       n += ((Instances) v).numInstances();
                    else if (v instanceof Collection) n += ((Collection<?>) v).size();
                } catch (Throwable ignore) { }
            }
        }
        return n;
    }

    static boolean isSyn(String track) {
        return track.equalsIgnoreCase("syn") || track.equalsIgnoreCase("synthetic");
    }

    /** Reuse the EXACT learner construction of the matching production runner. */
    static Classifier construct(String track, String learnerKey, int seed) {
        if (isSyn(track)) {
            RunnerSyntheticDelay.LearnerFactory f = RunnerSyntheticDelay.buildRegistry().get(learnerKey);
            if (f == null) throw new IllegalArgumentException("Unknown learner: " + learnerKey);
            return f.create(false, seed);
        } else {
            RunnerRealDelay.LearnerFactory f = RunnerRealDelay.buildRegistry().get(learnerKey);
            if (f == null) throw new IllegalArgumentException("Unknown learner: " + learnerKey);
            return f.create(false, seed);
        }
    }

    static Instances[] loadHeaderAndData(String arffPath, int cap, java.util.ArrayList<Instance> out) throws Exception {
        ArffFileStream stream = new ArffFileStream(arffPath, -1);  // SAME as the runners
        stream.prepareForUse();
        InstancesHeader header = stream.getHeader();
        int count = 0;
        while (stream.hasMoreInstances() && count < cap) {
            out.add(((InstanceExample) stream.nextInstance()).getData());
            count++;
        }
        return new Instances[]{ header };
    }

    public static void main(String[] args) throws Exception {
        String track = "real", streams = "", learners = "", outPath = "mem_probe.csv";
        int seed = 1009, cap = 2_000_000, every = 5000, byteEvery = 0;
        long budgetBytes = 0;   // 0 = no budget (just run to cap); else stop a learner when model_bytes exceeds it
        for (int i = 0; i < args.length - 1; i++) {
            switch (args[i]) {
                case "--track":    track = args[++i]; break;
                case "--streams":  streams = args[++i]; break;
                case "--learners": learners = args[++i]; break;
                case "--seed":     seed = Integer.parseInt(args[++i]); break;
                case "--cap":      cap = Integer.parseInt(args[++i]); break;
                case "--every":    every = Integer.parseInt(args[++i]); break;
                case "--byteEvery": byteEvery = Integer.parseInt(args[++i]); break;
                case "--budgetMB": budgetBytes = Long.parseLong(args[++i]) * 1_000_000L; break;
                case "--out":      outPath = args[++i]; break;
                default: break;
            }
        }

        if (byteEvery <= 0) byteEvery = every;   // default: measure bytes at every buffer log

        try (PrintWriter pw = new PrintWriter(new FileWriter(outPath, false))) {
            pw.println("track,stream,learner,seed,n,buffer_instances,model_bytes,status");
            for (String streamSpec : streams.split(";")) {
                if (streamSpec.isEmpty()) continue;
                String path = streamSpec, name = streamSpec;
                int colon = streamSpec.lastIndexOf(':');
                if (colon > 1) { path = streamSpec.substring(0, colon); name = streamSpec.substring(colon + 1); }

                java.util.ArrayList<Instance> data = new java.util.ArrayList<>();
                InstancesHeader header = (InstancesHeader) loadHeaderAndData(path, cap, data)[0];
                System.out.printf("Stream %s: %d instances%n", name, data.size());

                for (String lk : learners.split(";")) {
                    if (lk.isEmpty()) continue;
                    Classifier c = construct(track, lk, seed);
                    // Per-learner isolation, IDENTICAL to runExperiment() in the runners: a private dataset object
                    // and a private copy of every instance. Without it a learner that writes into
                    // instance.dataset() (stock C-SMOTE does) leaks its buffer into the learners measured after it.
                    Instances taskDataset = new Instances(header, 0);
                    taskDataset.setClassIndex(header.classIndex());
                    InstancesHeader taskHeader = new InstancesHeader(taskDataset);
                    c.setModelContext(taskHeader);
                    c.prepareForUse();
                    for (int i = 0; i < data.size(); i++) {
                        Instance raw = data.get(i).copy();
                        raw.setDataset(taskDataset);
                        c.trainOnInstance(raw);
                        int n = i + 1;
                        boolean last = (n == data.size());
                        if (n % every == 0 || last) {
                            long buf = bufferCount(c);                       // cheap O(1) reflection — dense trajectory
                            boolean doBytes = (n % byteEvery == 0 || last);  // expensive sizeofag walk — sparse
                            long bytes = doBytes ? c.measureByteSize() : -1L;
                            // measureByteSize() is a 32-bit int: a model above 2^31 bytes comes back NEGATIVE.
                            // Undo one wrap (a lower bound of the true size) so the budget test below fires.
                            if (doBytes && bytes < 0) bytes += 4294967296L;
                            boolean over = budgetBytes > 0 && bytes >= 0 && bytes > budgetBytes;
                            String status = over ? "EXCEEDED" : (last ? "FINISHED" : "running");
                            pw.printf("%s,\"%s\",%s,%d,%d,%d,%d,%s%n", track, name, lk, seed, n, buf, bytes, status);
                            pw.flush();
                            System.out.printf("  %-14s n=%-7d buffer=%-8d bytes=%-12d %s%n", lk, n, buf, bytes, status);
                            if (over) break;   // learner blew the deployment memory budget on this stream
                        }
                    }
                }
            }
        }
        System.out.println("DONE -> " + outPath);
    }
}
