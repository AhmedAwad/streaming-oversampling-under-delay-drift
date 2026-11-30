package moa.tasks;

import com.yahoo.labs.samoa.instances.Instance;
import moa.classifiers.core.driftdetection.ADWIN;
import moa.streams.ArffFileStream;

import java.io.File;
import java.io.PrintWriter;
import java.util.ArrayDeque;

/**
 * RunnerRealPriorDriftADWIN
 *
 * Learner-free probe of CLASS-PRIOR drift on the real datasets. Feeds the label stream
 * to a default {@code new ADWIN()} exactly as C-SMOTE / RebalanceStream do
 * ({@code adwin.setInput(instance.classValue())}) and replays C-SMOTE's buffer rule
 * (CSMOTE.checkADWINWidth: on change, trim the raw window to adwin.getWidth()).
 * Deterministic: one pass per dataset, no learner, no seed, no delay.
 *
 * Usage: java -cp echo-1.0.0.jar moa.tasks.RunnerRealPriorDriftADWIN dataRoot outDir
 *        [file.arff:Name;...]
 *
 * Output:
 *   prior_drift_events.csv  dataset,t,buffer_before,buffer_after
 *   prior_drift_trace.csv   dataset,t,buffer,n_class0,n_class1,gate_open_frac  (every 1000)
 *   prior_drift_summary.csv per dataset totals
 * gate_open = smaller class in the window has more than 100 instances (C-SMOTE -m default).
 */
public class RunnerRealPriorDriftADWIN {

    static final int EVERY = 1000;
    static final int MIN_SIZE_ALLOWED = 100;

    public static void main(String[] args) throws Exception {
        String dataRoot = args[0];
        String outDir = args[1];
        String specs = args.length > 2 ? args[2]
                : "Elec.arff:Elec;PAKDD.arff:PAKDD;KDDCup.arff:KDDCup;ForestCoverType.arff:Covertype;"
                + "INSECTS-abrupt_imbalanced.arff:Insects;creditcard.arff:CreditCard";
        new File(outDir).mkdirs();
        try (PrintWriter ev = new PrintWriter(new File(outDir, "prior_drift_events.csv"), "UTF-8");
             PrintWriter tr = new PrintWriter(new File(outDir, "prior_drift_trace.csv"), "UTF-8");
             PrintWriter sm = new PrintWriter(new File(outDir, "prior_drift_summary.csv"), "UTF-8")) {
            ev.println("dataset,t,buffer_before,buffer_after");
            tr.println("dataset,t,buffer,n_class0,n_class1,gate_open_frac");
            sm.println("dataset,n_instances,n_prior_changes,changes_per_1k,peak_buffer,mean_buffer,"
                    + "final_buffer,gate_open_frac,longest_run_without_trim");
            for (String spec : specs.split(";")) {
                String[] p = spec.split(":");
                run(new File(dataRoot, p[0]).getPath(), p.length > 1 ? p[1] : p[0], ev, tr, sm);
            }
        }
    }

    static void run(String path, String name, PrintWriter ev, PrintWriter tr, PrintWriter sm) {
        ArffFileStream stream = new ArffFileStream(path, -1);
        stream.prepareForUse();
        ADWIN adwin = new ADWIN();
        ArrayDeque<Integer> window = new ArrayDeque<>();
        long[] cnt = new long[2];
        long t = 0, changes = 0, peak = 0, gateOpen = 0, gateOpenInterval = 0;
        long lastTrim = 0, longestRun = 0;
        double sumBuffer = 0;
        while (stream.hasMoreInstances()) {
            Instance inst = stream.nextInstance().getData();
            int y = (int) inst.classValue();
            t++;
            window.addLast(y);
            cnt[y == 1 ? 1 : 0]++;
            adwin.setInput(inst.classValue());
            if (adwin.getChange()) {
                int before = window.size();
                int diff = before - adwin.getWidth();
                for (int i = 0; i < diff; i++) {
                    int old = window.removeFirst();
                    cnt[old == 1 ? 1 : 0]--;
                }
                if (diff > 0) {
                    changes++;
                    longestRun = Math.max(longestRun, t - lastTrim);
                    lastTrim = t;
                    ev.printf("%s,%d,%d,%d%n", name, t, before, window.size());
                }
            }
            int size = window.size();
            peak = Math.max(peak, size);
            sumBuffer += size;
            if (Math.min(cnt[0], cnt[1]) > MIN_SIZE_ALLOWED) { gateOpen++; gateOpenInterval++; }
            if (t % EVERY == 0) {
                tr.printf("%s,%d,%d,%d,%d,%.4f%n", name, t, size, cnt[0], cnt[1],
                        gateOpenInterval / (double) EVERY);
                gateOpenInterval = 0;
            }
        }
        longestRun = Math.max(longestRun, t - lastTrim);
        sm.printf("%s,%d,%d,%.4f,%d,%.1f,%d,%.4f,%d%n", name, t, changes, changes * 1000.0 / t,
                peak, sumBuffer / t, window.size(), gateOpen / (double) t, longestRun);
        System.out.printf("%-10s n=%d changes=%d peak=%d mean=%.0f gate_open=%.3f%n",
                name, t, changes, peak, sumBuffer / t, gateOpen / (double) t);
    }
}
