package moa.tasks;

import java.io.File;
import java.io.FileOutputStream;
import java.io.PrintStream;
import java.util.LinkedList;
import java.util.Queue;

import com.github.javacliparser.FileOption;
import com.github.javacliparser.FloatOption;
import com.github.javacliparser.IntOption;
import com.yahoo.labs.samoa.instances.Instance;

import moa.classifiers.AbstractClassifier;
import moa.classifiers.Classifier;
import moa.classifiers.MultiClassClassifier;
import moa.core.Example;
import moa.core.InstanceExample;
import moa.core.Measurement;
import moa.core.ObjectRepository;
import moa.core.TimingUtils;
import moa.core.Utils;
import moa.evaluation.LearningEvaluation;
import moa.evaluation.LearningPerformanceEvaluator;
import moa.evaluation.WindowClassificationPerformanceEvaluator;
import moa.evaluation.preview.LearningCurve;
import moa.learners.Learner;
import moa.options.ClassOption;
import moa.streams.ExampleStream;
import moa.tasks.TaskMonitor;

/**
 * EvaluatePrequentialDelayedVFCSMOTE
 *
 * Prequential (test-then-train) evaluation with a pluggable label delay policy,
 * built specifically for the VFC-SMOTE delayed label study.
 *
 * At each timestep t:
 *   1. Feature vector x is presented for prediction immediately (prequential).
 *   2. The label y is held in a pending queue and released to the learner
 *      only at timestep t + delta, where delta is determined by the
 *      active VFCSMOTELabelDelayPolicy.
 *   3. The evaluator is updated at label release time using the prediction
 *      made at arrival time to correctly reflect the model state at the
 *      moment x was observed.
 *
 * Policies (defined in VFCSMOTELabelDelayPolicy.java):
 *   VFCSMOTENoDelayPolicy    delta = 0            reproduces original paper
 *   VFCSMOTEFixedDelayPolicy delta = k steps      for sudden drift streams
 *   VFCSMOTERhoDelayPolicy   delta = round(rho*W) for gradual drift streams
 *
 * Drift reset options mirror the paper evaluation protocol:
 *   driftReset      reset metrics at this step        (sudden drift: 50000)
 *   driftResetStart suppress metrics from this step   (gradual drift: 45000)
 *   driftResetEnd   reset and resume from this step   (gradual drift: 55000)
 */
public class EvaluatePrequentialDelayedVFCSMOTE extends ClassificationMainTask {

    @Override
    public String getPurposeString() {
        return "Prequential evaluation with pluggable label delay for the "
             + "VFC-SMOTE delayed label study. "
             + "Use VFCSMOTENoDelayPolicy to replicate the original paper results.";
    }

    private static final long serialVersionUID = 1L;

    // ── Options ───────────────────────────────────────────────────────────────

    public ClassOption learnerOption = new ClassOption(
            "learner", 'l',
            "Learner to train (e.g. VFCSMOTE prepended to a base classifier).",
            Learner.class,
            "moa.classifiers.meta.imbalanced.VFCSMOTE");

    public ClassOption streamOption = new ClassOption(
            "stream", 's',
            "Stream to learn from. Use ArffFileStream for the paper datasets.",
            ExampleStream.class,
            "ArffFileStream");

    public ClassOption evaluatorOption = new ClassOption(
            "evaluator", 'e',
            "Classification performance evaluator.",
            LearningPerformanceEvaluator.class,
            "WindowClassificationPerformanceEvaluator");

    public ClassOption delayPolicyOption = new ClassOption(
            "delayPolicy", 'p',
            "Label delay policy. VFCSMOTENoDelayPolicy reproduces paper results.",
            VFCSMOTELabelDelayPolicy.class,
            "VFCSMOTENoDelayPolicy");

    public IntOption instanceLimitOption = new IntOption(
            "instanceLimit", 'i',
            "Maximum number of instances to process. -1 = unlimited.",
            100000, -1, Integer.MAX_VALUE);

    public IntOption sampleFrequencyOption = new IntOption(
            "sampleFrequency", 'f',
            "Report performance every this many instances processed.",
            1000, 1, Integer.MAX_VALUE);

    public IntOption driftResetOption = new IntOption(
            "driftReset", 'r',
            "Reset evaluator at this timestep (sudden drift point = 50000). "
            + "-1 to disable.",
            -1, -1, Integer.MAX_VALUE);

    public IntOption driftResetStartOption = new IntOption(
            "driftResetStart", 'a',
            "Suppress metrics from this timestep (gradual drift start = 45000). "
            + "-1 to disable.",
            -1, -1, Integer.MAX_VALUE);

    public IntOption driftResetEndOption = new IntOption(
            "driftResetEnd", 'b',
            "Reset evaluator and resume at this timestep (gradual drift end = 55000). "
            + "-1 to disable.",
            -1, -1, Integer.MAX_VALUE);

    public FileOption outputFileOption = new FileOption(
            "outputFile", 'o',
            "Write CSV results to this file. Blank = stdout only.",
            null, "csv", true);

    public IntOption randomSeedOption = new IntOption(
            "randomSeed", 'z',
            "Random seed applied to the learner via setRandomSeed before training. "
            + "-1 leaves the learner's own default.",
            -1, -1, Integer.MAX_VALUE);

    // ── Pending instance holder ───────────────────────────────────────────────

    private static class PendingInstance {
        final InstanceExample example;       // full (x, y)
        final double[]        votesAtArrival; // prediction made at arrival time
        final long            releaseAt;      // timestep at which to train

        PendingInstance(InstanceExample example,
                        double[] votesAtArrival,
                        long releaseAt) {
            this.example         = example;
            this.votesAtArrival  = votesAtArrival;
            this.releaseAt       = releaseAt;
        }
    }

    // ── Main task ─────────────────────────────────────────────────────────────

    @Override
    public Object doMainTask(TaskMonitor monitor, ObjectRepository repository) {

        Learner learner = (Learner) getPreparedClassOption(this.learnerOption);
        ExampleStream stream =
                (ExampleStream) getPreparedClassOption(this.streamOption);
        LearningPerformanceEvaluator evaluator =
                (LearningPerformanceEvaluator) getPreparedClassOption(this.evaluatorOption);
        VFCSMOTELabelDelayPolicy delayPolicy =
                (VFCSMOTELabelDelayPolicy) getPreparedClassOption(this.delayPolicyOption);

        int seed = this.randomSeedOption.getValue();
        if (seed >= 0 && learner instanceof AbstractClassifier) {
            ((AbstractClassifier) learner).setRandomSeed(seed);
        }

        learner.setModelContext(stream.getHeader());
        learner.prepareForUse();

        TimingUtils.enablePreciseTiming();
        long cpuStart = TimingUtils.getNanoCPUTimeOfCurrentThread();

        LearningCurve learningCurve =
                new LearningCurve("learning evaluation instances processed");

        Queue<PendingInstance> pending = new LinkedList<>();

        int instanceLimit   = this.instanceLimitOption.getValue();
        int sampleFreq      = this.sampleFrequencyOption.getValue();
        int driftReset      = this.driftResetOption.getValue();
        int driftResetStart = this.driftResetStartOption.getValue();
        int driftResetEnd   = this.driftResetEndOption.getValue();

        boolean metricsActive = true;
        boolean headerWritten = false;
        long    t             = 0;

        PrintStream out = System.out;
        File outputFile = this.outputFileOption.getFile();
        if (outputFile != null) {
            try {
                out = new PrintStream(new FileOutputStream(outputFile, false));
            } catch (Exception ex) {
                throw new RuntimeException(
                        "Cannot open output file: " + outputFile, ex);
            }
        }

        monitor.setCurrentActivity(
                "EvaluatePrequentialDelayedVFCSMOTE ["
                + delayPolicy.getClass().getSimpleName() + "]", -1.0);

        // ── Stream loop ───────────────────────────────────────────────────────
        while (stream.hasMoreInstances()
               && (instanceLimit < 0 || t < instanceLimit)) {

            InstanceExample example = (InstanceExample) stream.nextInstance();
            t++;

            // Drift reset logic — mirrors the paper's evaluation protocol
            if (driftReset >= 0 && t == driftReset) {
                evaluator.reset();
                metricsActive = true;
            }
            if (driftResetStart >= 0 && t == driftResetStart) {
                metricsActive = false;   // suppress during gradual transition
            }
            if (driftResetEnd >= 0 && t == driftResetEnd) {
                evaluator.reset();
                metricsActive = true;
            }

            // Predict at arrival time — before any label is seen
            double[] votes = learner.getVotesForInstance((Example) example.getData());

            // Enqueue with computed release timestep
            long releaseAt = t + delayPolicy.getDelay(t);
            pending.add(new PendingInstance(example, votes, releaseAt));

            // Release all labels due at or before this timestep
            // FIFO + constant delay guarantees correct ordering
            while (!pending.isEmpty() && pending.peek().releaseAt <= t) {
                PendingInstance due = pending.poll();

                if (metricsActive) {
                    // Evaluate using the prediction made at arrival, not now
                    evaluator.addResult(due.example, due.votesAtArrival);
                }

                // Train — only place trainOnInstance is called
                // NoDelayPolicy: synchronous (replicates paper)
                // Other policies: delayed by delta steps
                learner.trainOnInstance(due.example);
            }

            // Periodic snapshot
            if (t % sampleFreq == 0) {
                if (monitor.taskShouldAbort()) return null;

                double progress = instanceLimit > 0
                        ? (double) t / instanceLimit : -1.0;
                monitor.setCurrentActivity(
                        "Evaluating [" + delayPolicy.getClass().getSimpleName()
                                + "] instance " + t, progress);

                Measurement[] evalM = evaluator.getPerformanceMeasurements();
                Measurement[] taskM = {
                        new Measurement("learning evaluation instances processed", t),
                        new Measurement("delay delta (steps)", delayPolicy.getDelay(t)),
                        new Measurement("pending queue size", pending.size()),
                        new Measurement("metrics active", metricsActive ? 1 : 0),
                        new Measurement("model size (bytes)", learner.measureByteSize()),
                        new Measurement("cpu time (s)", TimingUtils.nanoTimeToSeconds(
                                TimingUtils.getNanoCPUTimeOfCurrentThread() - cpuStart)),
                };

                Measurement[] all = new Measurement[taskM.length + evalM.length];
                System.arraycopy(taskM, 0, all, 0, taskM.length);
                System.arraycopy(evalM, 0, all, taskM.length, evalM.length);

                if (!headerWritten) {
                    StringBuilder header = new StringBuilder();
                    for (Measurement m : all) {
                        if (header.length() > 0) header.append(",");
                        header.append(m.getName());
                    }
                    out.println(header);
                    headerWritten = true;
                }

                StringBuilder row = new StringBuilder();
                for (Measurement m : all) {
                    if (row.length() > 0) row.append(",");
                    row.append(String.format("%.6f", m.getValue()));
                }
                out.println(row);

                learningCurve.insertEntry(new LearningEvaluation(all));
            }

            if (monitor.resultPreviewRequested()) {
                monitor.setLatestResultPreview(learningCurve.copy());
            }
        }

        // Flush pending queue — train on remaining instances but do not evaluate
        while (!pending.isEmpty()) {
            learner.trainOnInstance(pending.poll().example);
        }

        if (outputFile != null) out.close();

        return learningCurve;
    }

    @Override
    public Class<?> getTaskResultType() {
        return LearningCurve.class;
    }
}
