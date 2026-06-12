package moa.tasks;

import com.github.javacliparser.FloatOption;
import com.github.javacliparser.IntOption;
import moa.core.ObjectRepository;
import moa.options.AbstractOptionHandler;
import moa.tasks.TaskMonitor;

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
public class VFCSMOTERhoDelayPolicy extends AbstractOptionHandler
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
