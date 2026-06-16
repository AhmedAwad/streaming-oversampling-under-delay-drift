"""
Analyze Re-evaluation Recovery: ARF vs VFCSMOTE_ARF

Compares recovery capacity between baseline (ARF) and oversampling (VFCSMOTE_ARF)
to determine if oversampling contributes to prediction refinement beyond base learner adaptation.

Input: Refined prediction files from RunnerReevaluationV3_minimal
Output: Recovery metrics, statistical tests, visualization
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

# ============================================================================
# Configuration
# ============================================================================

# Repo-anchored paths (independent of where python is launched)
REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS   = REPO_ROOT / "results"

DATA_DIR = RESULTS / "results_reevaluation_rho_1"
OUTPUT_DIR = RESULTS / "figures" / "reevaluation_rho_1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Files to analyze (modify these paths as needed)
FILES = {
    'ARF': DATA_DIR / "P_y_x__cd__sea_1,9__ARF__rho1p0__refined.csv",
    'VFCSMOTE_ARF': DATA_DIR / "P_y_x__cd__sea_1,9__VFCSMOTE_ARF__rho1p0__refined.csv"
}

# ============================================================================
# Load Data
# ============================================================================

def load_refined_predictions(filepath):
    """Load refined predictions CSV."""
    print(f"Loading: {filepath.name}")
    df = pd.read_csv(filepath)
    print(f"  Rows: {len(df):,}")
    print(f"  Unique instances: {df['instance_id'].nunique():,}")
    return df

# Load both files
data = {}
for learner, filepath in FILES.items():
    if filepath.exists():
        data[learner] = load_refined_predictions(filepath)
    else:
        print(f"ERROR: File not found: {filepath}")
        exit(1)

print("\n" + "="*80)

# ============================================================================
# Compute Recovery Metrics
# ============================================================================

def compute_recovery_metrics(df, learner_name):
    """
    Compute recovery metrics for each instance.
    
    Recovery = Did prediction improve from arrival to any refinement?
    """
    
    metrics = []
    
    for instance_id, group in df.groupby('instance_id'):
        # Get arrival prediction (first row for this instance)
        arrival_pred = group.iloc[0]['arrival_pred']
        
        # Get all refined predictions
        refined_preds = group['refined_pred'].values
        
        # Check if prediction ever changed from arrival
        changed = any(refined_preds != arrival_pred)
        
        # Get final refined prediction (last observation)
        final_refined = refined_preds[-1]
        
        # Did prediction flip from arrival to final?
        flipped = (arrival_pred != final_refined)
        
        # Number of refinements for this instance
        n_refinements = len(refined_preds)
        
        # Time of first refinement
        t_first_refinement = group.iloc[0]['t_refinement']
        
        # Time of last refinement
        t_last_refinement = group.iloc[-1]['t_refinement']
        
        # Total time in queue
        total_delta_t = group.iloc[-1]['delta_t']
        
        metrics.append({
            'instance_id': instance_id,
            'learner': learner_name,
            't_arrival': group.iloc[0]['t_arrival'],
            'arrival_pred': arrival_pred,
            'final_refined_pred': final_refined,
            'changed_ever': changed,
            'flipped_arrival_to_final': flipped,
            'n_refinements': n_refinements,
            't_first_refinement': t_first_refinement,
            't_last_refinement': t_last_refinement,
            'total_delta_t': total_delta_t
        })
    
    return pd.DataFrame(metrics)

# Compute metrics for both learners
metrics_arf = compute_recovery_metrics(data['ARF'], 'ARF')
metrics_vfc = compute_recovery_metrics(data['VFCSMOTE_ARF'], 'VFCSMOTE_ARF')

# Combine
all_metrics = pd.concat([metrics_arf, metrics_vfc], ignore_index=True)

print("\n" + "="*80)
print("RECOVERY METRICS SUMMARY")
print("="*80)

for learner in ['ARF', 'VFCSMOTE_ARF']:
    subset = all_metrics[all_metrics['learner'] == learner]
    
    pct_changed = (subset['changed_ever'].sum() / len(subset)) * 100
    pct_flipped = (subset['flipped_arrival_to_final'].sum() / len(subset)) * 100
    avg_refinements = subset['n_refinements'].mean()
    
    print(f"\n{learner}:")
    print(f"  Instances that changed prediction: {pct_changed:.2f}%")
    print(f"  Instances that flipped arrival→final: {pct_flipped:.2f}%")
    print(f"  Avg refinements per instance: {avg_refinements:.1f}")

# ============================================================================
# Statistical Test: Does VFCSMOTE recover more?
# ============================================================================

print("\n" + "="*80)
print("STATISTICAL COMPARISON")
print("="*80)

# Test 1: Proportion of instances that changed prediction
arf_changed = metrics_arf['changed_ever'].sum()
vfc_changed = metrics_vfc['changed_ever'].sum()
n_arf = len(metrics_arf)
n_vfc = len(metrics_vfc)

# Chi-square test for proportions
contingency = np.array([
    [arf_changed, n_arf - arf_changed],
    [vfc_changed, n_vfc - vfc_changed]
])

chi2, p_value_chi2 = stats.chi2_contingency(contingency)[:2]

print(f"\nTest: Do methods differ in % instances with changed predictions?")
print(f"  ARF: {arf_changed}/{n_arf} = {(arf_changed/n_arf)*100:.2f}%")
print(f"  VFCSMOTE: {vfc_changed}/{n_vfc} = {(vfc_changed/n_vfc)*100:.2f}%")
print(f"  Chi-square: χ²={chi2:.4f}, p={p_value_chi2:.4f}")

if p_value_chi2 < 0.05:
    print(f"  → SIGNIFICANT difference (p < 0.05)")
else:
    print(f"  → No significant difference (p ≥ 0.05)")

# Test 2: Number of refinements per instance
arf_n_ref = metrics_arf['n_refinements'].values
vfc_n_ref = metrics_vfc['n_refinements'].values

stat, p_value_mw = stats.mannwhitneyu(arf_n_ref, vfc_n_ref, alternative='two-sided')

print(f"\nTest: Do methods differ in number of refinements?")
print(f"  ARF mean: {arf_n_ref.mean():.2f}")
print(f"  VFCSMOTE mean: {vfc_n_ref.mean():.2f}")
print(f"  Mann-Whitney U: U={stat:.0f}, p={p_value_mw:.4f}")

if p_value_mw < 0.05:
    print(f"  → SIGNIFICANT difference (p < 0.05)")
else:
    print(f"  → No significant difference (p ≥ 0.05)")

# ============================================================================
# Temporal Analysis: When do predictions change?
# ============================================================================

print("\n" + "="*80)
print("TEMPORAL RECOVERY ANALYSIS")
print("="*80)

def analyze_temporal_recovery(df, learner_name):
    """Analyze how predictions evolve over time in the queue."""
    
    # Track accuracy at different time points
    time_bins = np.arange(0, df['delta_t'].max() + 1000, 1000)
    
    recovery_curve = []
    
    for t in time_bins:
        # Get predictions at approximately this time point
        subset = df[np.abs(df['delta_t'] - t) < 500]  # ±500 timestep window
        
        if len(subset) > 0:
            # What % match arrival prediction?
            matches_arrival = (subset['refined_pred'] == subset['arrival_pred']).mean() * 100
            
            recovery_curve.append({
                'learner': learner_name,
                'delta_t': t,
                'pct_matches_arrival': matches_arrival,
                'n_samples': len(subset)
            })
    
    return pd.DataFrame(recovery_curve)

arf_temporal = analyze_temporal_recovery(data['ARF'], 'ARF')
vfc_temporal = analyze_temporal_recovery(data['VFCSMOTE_ARF'], 'VFCSMOTE_ARF')

temporal_combined = pd.concat([arf_temporal, vfc_temporal], ignore_index=True)

print("\nTemporal recovery curves computed.")
print(f"  ARF: {len(arf_temporal)} time points")
print(f"  VFCSMOTE: {len(vfc_temporal)} time points")

# ============================================================================
# Visualization
# ============================================================================

print("\n" + "="*80)
print("GENERATING PLOTS")
print("="*80)

# Plot 1: Prediction Stability Over Time
fig, ax = plt.subplots(figsize=(12, 6))

for learner in ['ARF', 'VFCSMOTE_ARF']:
    subset = temporal_combined[temporal_combined['learner'] == learner]
    ax.plot(subset['delta_t'], subset['pct_matches_arrival'], 
            marker='o', label=learner, linewidth=2, markersize=4)

ax.set_xlabel('Time Since Arrival (Δt)', fontsize=12)
ax.set_ylabel('% Predictions Matching Arrival', fontsize=12)
ax.set_title('Prediction Stability During Delay Window (ρ=0.25)', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
ax.axhline(y=100, color='gray', linestyle='--', alpha=0.5, label='Perfect stability')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'recovery_temporal_stability.png', dpi=300, bbox_inches='tight')
print(f"  Saved: recovery_temporal_stability.png")
plt.close()

# Plot 2: Distribution of Refinement Counts
fig, ax = plt.subplots(figsize=(10, 6))

arf_counts = metrics_arf['n_refinements'].value_counts().sort_index()
vfc_counts = metrics_vfc['n_refinements'].value_counts().sort_index()

x = np.arange(len(arf_counts))
width = 0.35

ax.bar(x - width/2, arf_counts.values, width, label='ARF', alpha=0.8)
ax.bar(x + width/2, vfc_counts.values, width, label='VFCSMOTE_ARF', alpha=0.8)

ax.set_xlabel('Number of Refinements', fontsize=12)
ax.set_ylabel('Number of Instances', fontsize=12)
ax.set_title('Distribution of Refinement Counts per Instance', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(arf_counts.index)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'recovery_refinement_distribution.png', dpi=300, bbox_inches='tight')
print(f"  Saved: recovery_refinement_distribution.png")
plt.close()

# Plot 3: Prediction Change Comparison
fig, ax = plt.subplots(figsize=(10, 6))

metrics_summary = all_metrics.groupby('learner').agg({
    'changed_ever': lambda x: (x.sum() / len(x)) * 100,
    'flipped_arrival_to_final': lambda x: (x.sum() / len(x)) * 100
}).reset_index()

x = np.arange(len(metrics_summary))
width = 0.35

ax.bar(x - width/2, metrics_summary['changed_ever'], width, 
       label='Changed at any point', alpha=0.8)
ax.bar(x + width/2, metrics_summary['flipped_arrival_to_final'], width, 
       label='Flipped arrival→final', alpha=0.8)

ax.set_ylabel('Percentage of Instances (%)', fontsize=12)
ax.set_title('Prediction Changes: ARF vs VFCSMOTE_ARF', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics_summary['learner'])
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'recovery_prediction_changes.png', dpi=300, bbox_inches='tight')
print(f"  Saved: recovery_prediction_changes.png")
plt.close()

# ============================================================================
# Save Summary Report
# ============================================================================

print("\n" + "="*80)
print("SAVING SUMMARY REPORT")
print("="*80)

with open(OUTPUT_DIR / 'recovery_analysis_summary.txt', 'w') as f:
    f.write("="*80 + "\n")
    f.write("RE-EVALUATION RECOVERY ANALYSIS: ARF vs VFCSMOTE_ARF\n")
    f.write("="*80 + "\n\n")
    
    f.write(f"Files analyzed:\n")
    for learner, filepath in FILES.items():
        f.write(f"  {learner}: {filepath.name}\n")
    
    f.write("\n" + "="*80 + "\n")
    f.write("RECOVERY METRICS\n")
    f.write("="*80 + "\n\n")
    
    for learner in ['ARF', 'VFCSMOTE_ARF']:
        subset = all_metrics[all_metrics['learner'] == learner]
        
        pct_changed = (subset['changed_ever'].sum() / len(subset)) * 100
        pct_flipped = (subset['flipped_arrival_to_final'].sum() / len(subset)) * 100
        avg_refinements = subset['n_refinements'].mean()
        
        f.write(f"{learner}:\n")
        f.write(f"  Total instances: {len(subset):,}\n")
        f.write(f"  Predictions changed at any point: {pct_changed:.2f}%\n")
        f.write(f"  Predictions flipped arrival→final: {pct_flipped:.2f}%\n")
        f.write(f"  Average refinements per instance: {avg_refinements:.2f}\n\n")
    
    f.write("="*80 + "\n")
    f.write("STATISTICAL TESTS\n")
    f.write("="*80 + "\n\n")
    
    f.write("Test 1: Proportion of instances with changed predictions\n")
    f.write(f"  ARF: {(arf_changed/n_arf)*100:.2f}%\n")
    f.write(f"  VFCSMOTE: {(vfc_changed/n_vfc)*100:.2f}%\n")
    f.write(f"  Chi-square test: χ²={chi2:.4f}, p={p_value_chi2:.4f}\n")
    f.write(f"  Result: {'SIGNIFICANT' if p_value_chi2 < 0.05 else 'NOT SIGNIFICANT'}\n\n")
    
    f.write("Test 2: Number of refinements per instance\n")
    f.write(f"  ARF mean: {arf_n_ref.mean():.2f}\n")
    f.write(f"  VFCSMOTE mean: {vfc_n_ref.mean():.2f}\n")
    f.write(f"  Mann-Whitney U test: U={stat:.0f}, p={p_value_mw:.4f}\n")
    f.write(f"  Result: {'SIGNIFICANT' if p_value_mw < 0.05 else 'NOT SIGNIFICANT'}\n\n")
    
    f.write("="*80 + "\n")
    f.write("INTERPRETATION\n")
    f.write("="*80 + "\n\n")
    
    if p_value_chi2 < 0.05 or p_value_mw < 0.05:
        f.write("FINDING: Oversampling (VFCSMOTE) shows SIGNIFICANT difference in recovery\n")
        f.write("         compared to baseline (ARF).\n\n")
        f.write("IMPLICATION: Oversampling contributes to prediction refinement beyond\n")
        f.write("             base learner adaptation alone.\n\n")
    else:
        f.write("FINDING: No significant difference in recovery between ARF and VFCSMOTE.\n\n")
        f.write("IMPLICATION: Recovery is driven primarily by base learner (ARF) adaptation.\n")
        f.write("             Oversampling does not provide additional recovery capacity.\n\n")

print(f"  Saved: recovery_analysis_summary.txt")

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
print(f"\nOutput directory: {OUTPUT_DIR}")
print("\nGenerated files:")
print("  - recovery_temporal_stability.png")
print("  - recovery_refinement_distribution.png")
print("  - recovery_prediction_changes.png")
print("  - recovery_analysis_summary.txt")
print("\nNext steps:")
print("  1. Review plots and summary report")
print("  2. If VFCSMOTE shows significant recovery → expand to full 24-run pilot")
print("  3. If no difference → reconsider re-evaluation study scope")
