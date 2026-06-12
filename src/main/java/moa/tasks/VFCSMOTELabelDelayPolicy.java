package moa.tasks;

import com.github.javacliparser.FloatOption;
import com.github.javacliparser.IntOption;
import moa.core.ObjectRepository;
import moa.options.AbstractOptionHandler;
import moa.tasks.TaskMonitor;

// ══════════════════════════════════════════════════════════════════════════════
// INTERFACE
// ══════════════════════════════════════════════════════════════════════════════

/**
 * VFCSMOTELabelDelayPolicy
 *
 * Pluggable interface controlling when a label is released to the learner
 * after the feature vector arrives. getDelay(t) returns the number of stream
 * steps to wait before trainOnInstance is called for an instance arriving at t.
 *
 * getDelay(t) == 0  →  synchronous release (reproduces original paper)
 * getDelay(t) >  0  →  delayed release by that many steps
 */
interface VFCSMOTELabelDelayPolicy {
    long getDelay(long t);
}


// ══════════════════════════════════════════════════════════════════════════════
// POLICY 1 — VFCSMOTENoDelayPolicy  (delta = 0)
// ══════════════════════════════════════════════════════════════════════════════

/**
 * VFCSMOTENoDelayPolicy — synchronous label release, delta = 0.
 *
 * Labels are available immediately at arrival time. This reproduces the
 * standard prequential evaluation used in the original VFC-SMOTE paper and
 * all existing streaming oversampling literature. Use this policy to:
 *   (a) replicate the paper's published results as a sanity check
 *   (b) establish the synchronous performance ceiling for comparison with
 *       the delayed conditions
 *
 * CLI: -p VFCSMOTENoDelayPolicy
 */
class VFCSMOTENoDelayPolicy extends AbstractOptionHandler
        implements VFCSMOTELabelDelayPolicy {

    private static final long serialVersionUID = 1L;

    @Override
    public String getPurposeString() {
        return "No label delay (delta=0). Reproduces original VFC-SMOTE paper results.";
    }

    @Override
    public long getDelay(long t) {
        return 0L;
    }

    @Override
    public void getDescription(StringBuilder sb, int indent) {
        sb.append("VFCSMOTENoDelayPolicy: delta=0 (synchronous, replicates paper)");
    }

    @Override
    protected void prepareForUseImpl(TaskMonitor monitor, ObjectRepository repository) {
        // nothing to initialise
    }
}


// ══════════════════════════════════════════════════════════════════════════════
// POLICY 2 — VFCSMOTEFixedDelayPolicy  (delta = constant k steps)
// ══════════════════════════════════════════════════════════════════════════════

/**
 * VFCSMOTEFixedDelayPolicy — constant label delay of exactly deltaSteps steps.
 *
 * The label for an instance arriving at timestep t is released at t + deltaSteps.
 * Use this policy for sudden drift streams (sea, sine) where W=1 and the
 * rho-based parameterisation is degenerate. Suggested values for 100,000-instance
 * streams with drift at step 50,000:
 *   deltaSteps = 500   (small delay, within drift)
 *   deltaSteps = 5000  (medium delay, crosses drift)
 *   deltaSteps = 15000 (large delay, well past drift)
 *
 * CLI: -p (VFCSMOTEFixedDelayPolicy -d 5000)
 */
class VFCSMOTEFixedDelayPolicy extends AbstractOptionHandler
        implements VFCSMOTELabelDelayPolicy {

    private static final long serialVersionUID = 1L;

    public IntOption deltaStepsOption = new IntOption(
            "deltaSteps", 'd',
            "Number of stream steps to delay the label. 0 = synchronous.",
            5000, 0, Integer.MAX_VALUE);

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
        sb.append("VFCSMOTEFixedDelayPolicy: delta=")
          .append(this.deltaStepsOption.getValue())
          .append(" steps");
    }

    @Override
    protected void prepareForUseImpl(TaskMonitor monitor, ObjectRepository repository) {
        System.out.printf("[VFCSMOTEFixedDelayPolicy] delta=%d steps%n",
                this.deltaStepsOption.getValue());
    }
}


// ══════════════════════════════════════════════════════════════════════════════
// POLICY 3 — VFCSMOTERhoDelayPolicy  (delta = round(rho * W))
// ══════════════════════════════════════════════════════════════════════════════

/**
 * VFCSMOTERhoDelayPolicy — delay as a multiple of the drift window width W.
 *
 * delta = round(rho * driftWidth)
 *
 * This policy implements the core experimental variable rho = delta/W.
 * Three regimes are of primary interest:
 *
 *   rho = 0.25  safe regime:     label arrives well before drift completes
 *   rho = 1.0   boundary regime: label arrives exactly as drift completes
 *   rho = 2.0   unsafe regime:   label arrives after drift has fully settled
 *
 * For the VFC-SMOTE paper gradual drift datasets (seaG, sineG):
 *   driftWidth = 10000 (drift from step 45000 to 55000)
 *     rho=0.25 -> delta=2500  steps
 *     rho=1.0  -> delta=10000 steps
 *     rho=2.0  -> delta=20000 steps
 *
 * For sudden drift streams use VFCSMOTEFixedDelayPolicy instead —
 * rho is degenerate when W=1.
 *
 * CLI: -p (VFCSMOTERhoDelayPolicy -r 1.0 -w 10000)
 */
class VFCSMOTERhoDelayPolicy extends AbstractOptionHandler
        implements VFCSMOTELabelDelayPolicy {

    private static final long serialVersionUID = 1L;

    public FloatOption rhoOption = new FloatOption(
            "rho", 'r',
            "Delay ratio rho = delta / driftWidth. "
            + "rho=0 is equivalent to VFCSMOTENoDelayPolicy. "
            + "rho<1: label arrives before drift completes (safe). "
            + "rho=1: label arrives as drift completes (boundary). "
            + "rho>1: label arrives after drift has settled (unsafe).",
            1.0, 0.0, Double.MAX_VALUE);

    public IntOption driftWidthOption = new IntOption(
            "driftWidth", 'w',
            "Drift window width W in stream steps. "
            + "For VFC-SMOTE paper gradual drift streams: W=10000 "
            + "(drift runs from step 45000 to 55000). "
            + "For sudden drift streams use VFCSMOTEFixedDelayPolicy instead.",
            10000, 1, Integer.MAX_VALUE);

    // Cached so delta is computed once and reused
    private long cachedDelta = -1L;

    @Override
    public String getPurposeString() {
        return "Label delay expressed as rho * driftWidth. "
             + "Implements the rho=delta/W experimental variable.";
    }

    @Override
    public long getDelay(long t) {
        if (cachedDelta < 0L) {
            cachedDelta = Math.round(this.rhoOption.getValue()
                                   * this.driftWidthOption.getValue());
        }
        return cachedDelta;
    }

    public double getRho() {
        return this.rhoOption.getValue();
    }

    public long getComputedDelta() {
        return getDelay(0L);
    }

    @Override
    public void getDescription(StringBuilder sb, int indent) {
        sb.append("VFCSMOTERhoDelayPolicy: rho=")
          .append(this.rhoOption.getValue())
          .append(", W=")
          .append(this.driftWidthOption.getValue())
          .append(", delta=")
          .append(getComputedDelta())
          .append(" steps");
    }

    @Override
    protected void prepareForUseImpl(TaskMonitor monitor, ObjectRepository repository) {
        long delta = getDelay(0L);
        System.out.printf("[VFCSMOTERhoDelayPolicy] rho=%.3f, W=%d, delta=%d steps%n",
                this.rhoOption.getValue(),
                this.driftWidthOption.getValue(),
                delta);
    }
}
