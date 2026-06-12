package moa.tasks;

import com.github.javacliparser.IntOption;
import moa.core.ObjectRepository;
import moa.options.AbstractOptionHandler;
import moa.tasks.TaskMonitor;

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
public class VFCSMOTEFixedDelayPolicy extends AbstractOptionHandler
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
