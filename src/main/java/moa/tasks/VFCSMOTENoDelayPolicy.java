package moa.tasks;

import moa.core.ObjectRepository;
import moa.options.AbstractOptionHandler;
import moa.tasks.TaskMonitor;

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
public class VFCSMOTENoDelayPolicy extends AbstractOptionHandler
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
