package moa.tasks;

/**
 * VFCSMOTELabelDelayPolicy
 *
 * Pluggable interface controlling when a label is released to the learner
 * after the feature vector arrives. getDelay(t) returns the number of stream
 * steps to wait before trainOnInstance is called for an instance arriving at t.
 *
 * getDelay(t) == 0  →  synchronous release (reproduces original paper)
 * getDelay(t) >  0  →  delayed release by that many steps
 *
 * Implementations:
 *   VFCSMOTENoDelayPolicy     delta = 0
 *   VFCSMOTEFixedDelayPolicy  delta = constant k steps
 *   VFCSMOTERhoDelayPolicy    delta = round(rho * driftWidth)
 */
public interface VFCSMOTELabelDelayPolicy {
    long getDelay(long t);
}
