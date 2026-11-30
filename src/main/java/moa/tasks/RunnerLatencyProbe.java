package moa.tasks;

import java.io.BufferedOutputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.FileWriter;
import java.io.PrintWriter;
import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.Locale;

import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.Instances;
import com.yahoo.labs.samoa.instances.InstancesHeader;

import moa.classifiers.Classifier;
import moa.core.InstanceExample;
import moa.core.TimingUtils;

/**
 * Per-instance latency probe (revision, reviewer point R4): how the processing time of ONE arriving instance
 * develops over a real stream, including the tail, under the label-delay protocol of {@link RunnerRealDelay}.
 *
 * The evaluation loop is the same as RunnerRealDelay.runExperiment (predict at arrival, queue the instance, train on
 * every label released at this step, private copy of each instance), with the same learner factories. Differences:
 * nothing is written inside the timed region, and the time of every step is recorded.
 *
 * Step time of instance i = time to predict it + time to train on the labels released at step i (wall clock, so
 * garbage-collection pauses are included, as they would be in deployment). The flush of the still-pending labels
 * after the last arrival is not part of any step and is reported separately in the summary.
 *
 * ONE learner and ONE delay per JVM (clean timing, a failure cannot affect another run). No size measurement.
 *
 * Output (prefix = {outDir}/{dataset}__{learner}__delta{X}pct__seed{N}):
 *   __latwin.csv   one row per window of --window instances:
 *                  n_end,count,mean_us,p50_us,p95_us,p99_us,max_us,predict_mean_us,train_mean_us,
 *                  window_wall_ms,window_cpu_ms,pending,buffer_instances
 *   __latsum.csv   one row for the run: overall mean/p50/p95/p99/p99.9/max, totals, flush time
 *   __latraw.bin   optional (--raw): step time of every instance, int32 big-endian, microseconds
 *
 * Args: --stream path:Name --learner KEY --delta FRACTION(0.001 = 0.1%) --seed N --window N --out DIR [--cap N] [--raw]
 */
public class RunnerLatencyProbe {

    static final class Pending {
        final InstanceExample ex; final long releaseAt;
        Pending(InstanceExample ex, long releaseAt) { this.ex = ex; this.releaseAt = releaseAt; }
    }

    static double pct(long[] sorted, int n, double p) {
        if (n == 0) return Double.NaN;
        int k = (int) Math.ceil(p * n) - 1;
        return sorted[Math.max(0, Math.min(n - 1, k))] / 1000.0;   // ns -> us
    }

    public static void main(String[] args) throws Exception {
        Locale.setDefault(Locale.ROOT);
        String streamSpec = null, learnerKey = null, outDir = null;
        double deltaFrac = 0.0; int seed = 1009, window = 1000, cap = -1; boolean raw = false;
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--stream":  streamSpec = args[++i]; break;
                case "--learner": learnerKey = args[++i]; break;
                case "--delta":   deltaFrac = Double.parseDouble(args[++i]); break;
                case "--seed":    seed = Integer.parseInt(args[++i]); break;
                case "--window":  window = Integer.parseInt(args[++i]); break;
                case "--cap":     cap = Integer.parseInt(args[++i]); break;
                case "--out":     outDir = args[++i]; break;
                case "--raw":     raw = true; break;
                default: throw new IllegalArgumentException("Unknown argument: " + args[i]);
            }
        }
        if (streamSpec == null || learnerKey == null || outDir == null)
            throw new IllegalArgumentException("--stream, --learner and --out are required");
        int c = streamSpec.lastIndexOf(':');
        String path = streamSpec.substring(0, c), name = streamSpec.substring(c + 1);

        RunnerRealDelay.LearnerFactory factory = RunnerRealDelay.buildRegistry().get(learnerKey);
        if (factory == null) throw new IllegalArgumentException("Unknown learner: " + learnerKey);

        RunnerRealDelay.PreloadedStream ps = RunnerRealDelay.loadStream(path);
        int n = cap > 0 ? Math.min(cap, ps.instances.size()) : ps.instances.size();
        int delta = (int) Math.round(deltaFrac * ps.instances.size());   // same rule as RunnerRealDelay
        System.out.printf("Stream %s: %d instances, learner %s, delta %d (%.2f%%), seed %d%n",
                name, n, learnerKey, delta, deltaFrac * 100, seed);

        Classifier learner = factory.create(delta > 0, seed);
        Instances taskDataset = new Instances(ps.header, 0);
        taskDataset.setClassIndex(ps.header.classIndex());
        learner.setModelContext(new InstancesHeader(taskDataset));
        learner.prepareForUse();

        new File(outDir).mkdirs();
        String deltaTag = ("delta" + (deltaFrac * 100.0) + "pct").replace(".", "p");
        String prefix = outDir + "/" + name + "__" + learnerKey + "__" + deltaTag + "__seed" + seed;

        long[] all = new long[n];            // step time of every instance, ns
        long[] win = new long[window];
        ArrayDeque<Pending> pending = new ArrayDeque<>();
        long t = 0, sumPredict = 0, sumTrain = 0, winPredict = 0, winTrain = 0;
        int w = 0;

        try (PrintWriter pw = new PrintWriter(new FileWriter(prefix + "__latwin.csv", false))) {
            pw.println("n_end,count,mean_us,p50_us,p95_us,p99_us,max_us,predict_mean_us,train_mean_us,"
                    + "window_wall_ms,window_cpu_ms,pending,buffer_instances");
            long runWall0 = System.nanoTime();
            long winWall0 = runWall0, winCpu0 = TimingUtils.getNanoCPUTimeOfCurrentThread();

            for (int i = 0; i < n; i++) {
                Instance rawInst = ps.instances.get(i).getData().copy();
                rawInst.setDataset(taskDataset);
                InstanceExample example = new InstanceExample(rawInst);
                t++;

                long a = System.nanoTime();
                learner.getVotesForInstance(rawInst);                 // predict at arrival
                long b = System.nanoTime();
                pending.add(new Pending(example, t + delta));
                while (!pending.isEmpty() && pending.peek().releaseAt <= t) {
                    learner.trainOnInstance(pending.poll().ex);       // train on every label released now
                }
                long d = System.nanoTime();

                long step = d - a;
                all[i] = step; win[w++] = step;
                winPredict += b - a; winTrain += d - b;

                if (w == window || i == n - 1) {
                    long wallNs = System.nanoTime() - winWall0;
                    long cpuNs = TimingUtils.getNanoCPUTimeOfCurrentThread() - winCpu0;
                    long s = 0; for (int k = 0; k < w; k++) s += win[k];
                    long[] sorted = Arrays.copyOf(win, w); Arrays.sort(sorted);
                    pw.printf("%d,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.3f,%.3f,%d,%d%n",
                            i + 1, w, s / 1000.0 / w, pct(sorted, w, 0.50), pct(sorted, w, 0.95), pct(sorted, w, 0.99),
                            sorted[w - 1] / 1000.0, winPredict / 1000.0 / w, winTrain / 1000.0 / w,
                            wallNs / 1e6, cpuNs / 1e6, pending.size(), RunnerMemoryProbe.bufferCount(learner));
                    pw.flush();
                    if ((i + 1) % (window * 10) == 0 || i == n - 1)
                        System.out.printf("  %s n=%d  window mean=%.1f us  p99=%.1f us  max=%.1f us%n",
                                learnerKey, i + 1, s / 1000.0 / w, pct(sorted, w, 0.99), sorted[w - 1] / 1000.0);
                    sumPredict += winPredict; sumTrain += winTrain;
                    w = 0; winPredict = 0; winTrain = 0;
                    winWall0 = System.nanoTime(); winCpu0 = TimingUtils.getNanoCPUTimeOfCurrentThread();
                }
            }
            long loopWall = System.nanoTime() - runWall0;

            long f0 = System.nanoTime();
            int flushed = pending.size();
            while (!pending.isEmpty()) learner.trainOnInstance(pending.poll().ex);
            long flushNs = System.nanoTime() - f0;

            long[] sorted = Arrays.copyOf(all, n); Arrays.sort(sorted);
            long total = 0; for (long v : all) total += v;
            try (PrintWriter sw = new PrintWriter(new FileWriter(prefix + "__latsum.csv", false))) {
                sw.println("stream,learner,delta_pct,seed,n_instances,mean_us,p50_us,p95_us,p99_us,p999_us,max_us,"
                        + "predict_mean_us,train_mean_us,steps_total_ms,loop_wall_ms,flush_instances,flush_ms");
                sw.printf("%s,%s,%.3f,%d,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.3f,%.3f,%d,%.3f%n",
                        name, learnerKey, deltaFrac, seed, n, total / 1000.0 / n, pct(sorted, n, 0.50),
                        pct(sorted, n, 0.95), pct(sorted, n, 0.99), pct(sorted, n, 0.999), sorted[n - 1] / 1000.0,
                        sumPredict / 1000.0 / n, sumTrain / 1000.0 / n, total / 1e6, loopWall / 1e6,
                        flushed, flushNs / 1e6);
            }
        }
        if (raw) {
            try (DataOutputStream dos = new DataOutputStream(
                    new BufferedOutputStream(new FileOutputStream(prefix + "__latraw.bin")))) {
                for (long v : all) dos.writeInt((int) Math.min(Integer.MAX_VALUE, v / 1000));
            }
        }
        System.out.println("DONE -> " + prefix + "__latsum.csv");
    }
}
