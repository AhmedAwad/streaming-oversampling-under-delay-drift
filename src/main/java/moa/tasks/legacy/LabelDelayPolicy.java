package moa.tasks.legacy;

import com.github.javacliparser.IntOption;
import com.github.javacliparser.FloatOption;
import moa.core.ObjectRepository;
import moa.options.AbstractOptionHandler;
import moa.tasks.TaskMonitor;

// ══════════════════════════════════════════════════════════════════════════════
// INTERFACE
// ══════════════════════════════════════════════════════════════════════════════

/**
 * LabelDelayPolicy
 *
 * Pluggable interface controlling when a label is released to the learner
 * after the feature vector arrives. Implementations return the number of
 * stream steps to wait before trainOnInstance is called.
 *
 * Contract:
 *   getDelay(t) >= 0 for all t
 *   getDelay(t) == 0  →  label released immediately (synchronous)
 */
interface LabelDelayPolicy {
    /**
     * Return the number of stream steps to delay the label for an instance
     * that arrived at timestep t.
     */
    long getDelay(long t);
}


// ══════════════════════════════════════════════════════════════════════════════
// POLICY 1: NoDelayPolicy  (delta = 0)
// ══════════════════════════════════════════════════════════════════════════════

/**
 * NoDelayPolicy — synchronous label release.
 *
 * Labels are available immediately at arrival time. This reproduces the
 * standard prequential evaluation protocol used in the original VFC-SMOTE
 * paper and all existing streaming oversampling literature.
 *
 * Use this policy to:
 *   (a) replicate the paper's results as a sanity check
 *   (b) establish the synchronous performance ceiling for comparison
 */
class NoDelayPolicy extends AbstractOptionHandler implements LabelDelayPolicy {

    private static final long serialVersionUID = 1L;

    @Override
    public String getPurposeString() {
        return "No label delay — synchronous release. Reproduces original paper results.";
    }

    @Override
    public long getDelay(long t) {
        return 0L;
    }

    @Override
    public void getDescription(StringBuilder sb, int indent) {
        sb.append("NoDelayPolicy: delta = 0 (synchronous, replicates paper)");
    }

    @Override
    protected void prepareForUseImpl(TaskMonitor monitor, ObjectRepository repository) {
        // nothing to initialise
    }
}


// ══════════════════════════════════════════════════════════════════════════════
// POLICY 2: FixedDelayPolicy  (delta = constant)
// ══════════════════════════════════════════════════════════════════════════════

/**
 * FixedDelayPolicy — constant label delay of exactly deltaSteps stream steps.
 *
 * The label for instance arriving at timestep t is released at t + deltaSteps.
 * This is the simplest delay model and is suitable for sudden drift streams
 * where the drift window W = 1 and rho-based delay is degenerate.
 *
 * For gradual drift streams, prefer RhoDelayPolicy which expresses delay
 * relative to the drift window width W.
 *
 * Example CLI:
 *   -dp (FixedDelayPolicy -d 2500)
 */
class FixedDelayPolicy extends AbstractOptionHandler implements LabelDelayPolicy {

    private static final long serialVersionUID = 1L;

    public IntOption deltaStepsOption = new IntOption(
            "deltaSteps", 'd',
            "Number of stream steps to delay the label. "
            + "0 is equivalent to NoDelayPolicy.",
            2500, 0, Integer.MAX_VALUE);

    @Override
    public String getPurposeString() {
        return "Fixed constant label delay of deltaSteps stream steps.";
    }

    @Override
    public long getDelay(long t) {
        return (long) this.deltaStepsOption.getValue();
    }

    @Override
    public void getDescription(StringBuilder sb, int indent) {
        sb.append("FixedDelayPolicy: delta = ")
          .append(this.deltaStepsOption.getValue())
          .append(" steps");
    }

    @Override
    protected void prepareForUseImpl(TaskMonitor monitor, ObjectRepository repository) {
        // nothing to initialise
    }
}


// ══════════════════════════════════════════════════════════════════════════════
// POLICY 3: RhoDelayPolicy  (delta = round(rho * driftWidth))
// ══════════════════════════════════════════════════════════════════════════════

/**
 * RhoDelayPolicy — delay expressed as a multiple of the drift window width W.
 *
 * delta = round(rho * driftWidth)
 *
 * This policy implements the core experimental variable of the ρ = Δ/W
 * hypothesis. Three regimes are of primary interest:
 *
 *   rho = 0.25  →  Safe regime:    label arrives well before drift completes
 *   rho = 1.0   →  Boundary:       label arrives exactly as drift completes
 *   rho = 2.0   →  Unsafe regime:  label arrives after drift has fully settled
 *
 * For the VFC-SMOTE paper datasets:
 *   Gradual drift streams (seaG, sineG): driftWidth = 10000
 *     rho=0.25 → delta=2500 steps
 *     rho=1.0  → delta=10000 steps
 *     rho=2.0  → delta=20000 steps
 *
 *   Sudden drift streams (sea, sine): driftWidth = 1 (instantaneous)
 *     Use FixedDelayPolicy instead for sudden drift — rho is degenerate here.
 *
 * Example CLI:
 *   -dp (RhoDelayPolicy -r 1.0 -w 10000)
 */
class RhoDelayPolicy extends AbstractOptionHandler implements LabelDelayPolicy {

    private static final long serialVersionUID = 1L;

    public FloatOption rhoOption = new FloatOption(
            "rho", 'r',
            "Delay ratio rho = delta / driftWidth. "
            + "rho=0 reproduces NoDelayPolicy. "
            + "rho<1: safe regime (label arrives before drift completes). "
            + "rho=1: boundary regime. "
            + "rho>1: unsafe regime (label arrives after drift has settled).",
            1.0, 0.0, Double.MAX_VALUE);

    public IntOption driftWidthOption = new IntOption(
            "driftWidth", 'w',
            "Drift window width W in stream steps. "
            + "For gradual drift VFC-SMOTE streams: W = 10000 "
            + "(drift from step 45000 to 55000). "
            + "For sudden drift: use FixedDelayPolicy instead.",
            10000, 1, Integer.MAX_VALUE);

    private long cachedDelta = -1L;

    @Override
    public String getPurposeString() {
        return "Label delay expressed as rho * driftWidth. "
             + "Implements the rho = delta/W experimental variable.";
    }

    @Override
    public long getDelay(long t) {
        if (cachedDelta < 0) {
            // Compute once and cache — delta is constant for a given rho and W
            double rho = this.rhoOption.getValue();
            int W      = this.driftWidthOption.getValue();
            cachedDelta = Math.round(rho * W);
        }
        return cachedDelta;
    }

    /**
     * Convenience method: return the computed delta for logging/reporting.
     */
    public long getComputedDelta() {
        return getDelay(0L);
    }

    /**
     * Return rho for reporting.
     */
    public double getRho() {
        return this.rhoOption.getValue();
    }

    @Override
    public void getDescription(StringBuilder sb, int indent) {
        sb.append("RhoDelayPolicy: rho=")
          .append(this.rhoOption.getValue())
          .append(", W=")
          .append(this.driftWidthOption.getValue())
          .append(", delta=")
          .append(getComputedDelta())
          .append(" steps");
    }

    @Override
    protected void prepareForUseImpl(TaskMonitor monitor, ObjectRepository repository) {
        // Pre-compute and log delta on initialisation
        long delta = getDelay(0L);
        System.out.printf("[RhoDelayPolicy] rho=%.3f, W=%d, delta=%d steps%n",
                this.rhoOption.getValue(),
                this.driftWidthOption.getValue(),
                delta);
    }
}
