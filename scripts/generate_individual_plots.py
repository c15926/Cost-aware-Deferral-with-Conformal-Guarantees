
"""
Generate individual high-quality plots for publication.
Each plot is saved as a separate file with publication-ready formatting.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# Set publication-quality defaults
plt.rcParams.update({
    'font.size': 14,
    'axes.labelsize': 16,
    'axes.titlesize': 18,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 13,
    'figure.titlesize': 20,
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
})

def load_results():
    """Load all experiment results"""
    with open('experiments/ehr_sepsis2019/results.json', 'r') as f:
        base_results = json.load(f)

    try:
        with open('experiments/ehr_sepsis2019/cp_methods_comparison.json', 'r') as f:
            cp_results = json.load(f)
    except:
        cp_results = None

    return base_results, cp_results

def plot_risk_coverage_curve(results, output_dir='experiments/ehr_sepsis2019'):
    """Plot 1: Risk-Coverage Curves (ID vs OOD)"""
    fig, ax = plt.subplots(figsize=(8, 6))

    colors = {'id_test': '#2E86AB', 'ood_test': '#A23B72'}
    labels = {'id_test': 'ID Test', 'ood_test': 'OOD Test'}

    for split_name in ['id_test', 'ood_test']:
        rc = results[split_name]['rc_curve']
        coverage = np.array(rc['coverage'])
        risk = np.array(rc['risk'])

        ax.plot(coverage, risk,
                marker='o', markersize=5, linewidth=3,
                color=colors[split_name], label=labels[split_name],
                alpha=0.8)

    ax.set_xlabel('Coverage (Fraction of Predictions Made)', fontweight='bold')
    ax.set_ylabel('Risk (Error Rate)', fontweight='bold')
    ax.set_title('Risk-Coverage Trade-off', fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.legend(loc='upper right', framealpha=0.95)
    ax.set_xlim([-0.05, 1.05])
    ax.set_ylim([0, max([max(results[s]['rc_curve']['risk']) for s in ['id_test', 'ood_test']]) * 1.15])

    plt.tight_layout()
    plt.savefig(f'{output_dir}/fig1_risk_coverage_curve.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{output_dir}/fig1_risk_coverage_curve.pdf', bbox_inches='tight')
    plt.close()
    print("✓ Generated: fig1_risk_coverage_curve.png/.pdf")

def plot_expected_cost_comparison(results, output_dir='experiments/ehr_sepsis2019'):
    """Plot 2: Expected Cost Comparison (ID vs OOD)"""
    fig, ax = plt.subplots(figsize=(7, 6))

    splits = ['ID Test', 'OOD Test']
    costs = [results['id_test']['expected_cost'],
             results['ood_test']['expected_cost']]
    colors = ['#2E86AB', '#A23B72']

    bars = ax.bar(splits, costs, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax.set_ylabel('Expected Clinical Cost', fontweight='bold')
    ax.set_title('Expected Cost Comparison', fontweight='bold', pad=20)
    ax.grid(True, axis='y', alpha=0.3, linewidth=0.5)

    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}', ha='center', va='bottom',
                fontweight='bold', fontsize=15)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/fig2_expected_cost.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{output_dir}/fig2_expected_cost.pdf', bbox_inches='tight')
    plt.close()
    print("✓ Generated: fig2_expected_cost.png/.pdf")

def plot_calibration_ece(results, output_dir='experiments/ehr_sepsis2019'):
    """Plot 3: Expected Calibration Error (ECE)"""
    fig, ax = plt.subplots(figsize=(7, 6))

    splits = ['ID Test', 'OOD Test']
    ece_vals = [results['id_test']['ece'], results['ood_test']['ece']]
    colors = ['#2E86AB', '#A23B72']

    bars = ax.bar(splits, ece_vals, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

    # Reference lines
    ax.axhline(y=0.05, color='#06A77D', linestyle='--', linewidth=2.5,
               label='Excellent (<0.05)', zorder=0)
    ax.axhline(y=0.1, color='#F77F00', linestyle='--', linewidth=2.5,
               label='Good (<0.1)', zorder=0)

    ax.set_ylabel('Expected Calibration Error (ECE)', fontweight='bold')
    ax.set_title('Calibration Quality', fontweight='bold', pad=20)
    ax.legend(loc='upper right', framealpha=0.95)
    ax.grid(True, axis='y', alpha=0.3, linewidth=0.5)

    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}', ha='center', va='bottom',
                fontweight='bold', fontsize=15)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/fig3_calibration_ece.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{output_dir}/fig3_calibration_ece.pdf', bbox_inches='tight')
    plt.close()
    print("✓ Generated: fig3_calibration_ece.png/.pdf")

def plot_clinical_safety_metrics(results, output_dir='experiments/ehr_sepsis2019'):
    """Plot 4: Clinical Safety Metrics (NPV, Sensitivity, Specificity)"""
    fig, ax = plt.subplots(figsize=(9, 6))

    id_npv = results['id_test']['npv_at_sens']
    ood_npv = results['ood_test']['npv_at_sens']

    metrics = ['NPV', 'Sensitivity', 'Specificity']
    id_vals = [id_npv['npv'], id_npv['sens'], id_npv['spec']]
    ood_vals = [ood_npv['npv'], ood_npv['sens'], ood_npv['spec']]

    x = np.arange(len(metrics))
    width = 0.35

    bars1 = ax.bar(x - width/2, id_vals, width, label='ID Test',
                   color='#2E86AB', alpha=0.8, edgecolor='black', linewidth=1.5)
    bars2 = ax.bar(x + width/2, ood_vals, width, label='OOD Test',
                   color='#A23B72', alpha=0.8, edgecolor='black', linewidth=1.5)

    ax.set_ylabel('Score', fontweight='bold')
    ax.set_title('Clinical Safety Metrics @ Target Sensitivity', fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontweight='bold')
    ax.legend(loc='lower left', framealpha=0.95)
    ax.grid(True, axis='y', alpha=0.3, linewidth=0.5)
    ax.set_ylim([0, 1.1])

    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=11)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/fig4_clinical_safety.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{output_dir}/fig4_clinical_safety.pdf', bbox_inches='tight')
    plt.close()
    print("✓ Generated: fig4_clinical_safety.png/.pdf")

def plot_ood_robustness(results, output_dir='experiments/ehr_sepsis2019'):
    """Plot 5: OOD Robustness Analysis"""
    fig, ax = plt.subplots(figsize=(8, 6))

    id_cost = results['id_test']['expected_cost']
    ood_cost = results['ood_test']['expected_cost']
    id_ece = results['id_test']['ece']
    ood_ece = results['ood_test']['ece']

    cost_increase = ((ood_cost - id_cost) / id_cost) * 100
    ece_increase = ((ood_ece - id_ece) / id_ece) * 100

    metrics = ['Expected Cost\nIncrease (%)', 'Calibration (ECE)\nDegradation (%)']
    values = [cost_increase, ece_increase]
    colors = ['#D62828', '#F77F00']

    bars = ax.bar(metrics, values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax.set_ylabel('Relative Increase (%)', fontweight='bold')
    ax.set_title('OOD Distribution Shift Impact', fontweight='bold', pad=20)
    ax.grid(True, axis='y', alpha=0.3, linewidth=0.5)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1)

    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'+{height:.1f}%', ha='center', va='bottom',
                fontweight='bold', fontsize=15)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/fig5_ood_robustness.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{output_dir}/fig5_ood_robustness.pdf', bbox_inches='tight')
    plt.close()
    print("✓ Generated: fig5_ood_robustness.png/.pdf")

def plot_cp_methods_coverage(cp_results, output_dir='experiments/ehr_sepsis2019'):
    """Plot 6: CP Methods Coverage Comparison"""
    if cp_results is None:
        print("⚠ Skipping CP methods plots (data not available)")
        return

    fig, ax = plt.subplots(figsize=(9, 6))

    methods = ['Vanilla\nSplit CP', 'Mondrian CP\n(Gender)', 'Weighted CP\n(OOD Robust)']
    id_cov = [cp_results['vanilla']['id']['coverage'],
              cp_results['mondrian']['id']['coverage'],
              cp_results['weighted']['id']['coverage']]
    ood_cov = [cp_results['vanilla']['ood']['coverage'],
               cp_results['mondrian']['ood']['coverage'],
               cp_results['weighted']['ood']['coverage']]

    x = np.arange(len(methods))
    width = 0.35

    bars1 = ax.bar(x - width/2, id_cov, width, label='ID Test',
                   color='#2E86AB', alpha=0.8, edgecolor='black', linewidth=1.5)
    bars2 = ax.bar(x + width/2, ood_cov, width, label='OOD Test',
                   color='#A23B72', alpha=0.8, edgecolor='black', linewidth=1.5)

    ax.axhline(y=0.9, color='#06A77D', linestyle='--', linewidth=2.5,
               label='Target (90%)', zorder=0)

    ax.set_ylabel('Coverage', fontweight='bold')
    ax.set_title('CP Methods: Coverage Comparison', fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.legend(loc='lower right', framealpha=0.95)
    ax.grid(True, axis='y', alpha=0.3, linewidth=0.5)
    ax.set_ylim([0.85, 0.92])

    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=11)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/fig6_cp_coverage_comparison.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{output_dir}/fig6_cp_coverage_comparison.pdf', bbox_inches='tight')
    plt.close()
    print("✓ Generated: fig6_cp_coverage_comparison.png/.pdf")

def plot_mondrian_fairness(cp_results, output_dir='experiments/ehr_sepsis2019'):
    """Plot 7: Mondrian CP Gender Fairness"""
    if cp_results is None:
        return

    fig, ax = plt.subplots(figsize=(7, 6))

    mondrian_id = cp_results['mondrian']['id']['coverage_by_group']
    mondrian_ood = cp_results['mondrian']['ood']['coverage_by_group']

    genders = ['Female', 'Male']
    id_by_gender = [mondrian_id.get('0', 0), mondrian_id.get('1', 0)]
    ood_by_gender = [mondrian_ood.get('0', 0), mondrian_ood.get('1', 0)]

    x = np.arange(len(genders))
    width = 0.35

    bars1 = ax.bar(x - width/2, id_by_gender, width, label='ID Test',
                   color='#2E86AB', alpha=0.8, edgecolor='black', linewidth=1.5)
    bars2 = ax.bar(x + width/2, ood_by_gender, width, label='OOD Test',
                   color='#A23B72', alpha=0.8, edgecolor='black', linewidth=1.5)

    ax.axhline(y=0.9, color='#06A77D', linestyle='--', linewidth=2.5,
               label='Target (90%)', zorder=0)

    ax.set_ylabel('Coverage', fontweight='bold')
    ax.set_title('Mondrian CP: Gender Fairness', fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(genders, fontweight='bold')
    ax.legend(loc='lower right', framealpha=0.95)
    ax.grid(True, axis='y', alpha=0.3, linewidth=0.5)
    ax.set_ylim([0.85, 0.92])

    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom',
                    fontweight='bold', fontsize=13)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/fig7_mondrian_fairness.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{output_dir}/fig7_mondrian_fairness.pdf', bbox_inches='tight')
    plt.close()
    print("✓ Generated: fig7_mondrian_fairness.png/.pdf")

def plot_cp_ood_robustness(cp_results, output_dir='experiments/ehr_sepsis2019'):
    """Plot 8: CP Methods OOD Robustness"""
    if cp_results is None:
        return

    fig, ax = plt.subplots(figsize=(9, 6))

    methods = ['Vanilla\nSplit CP', 'Mondrian CP\n(Gender)', 'Weighted CP\n(OOD Robust)']
    coverage_drops = []

    for method_name in ['vanilla', 'mondrian', 'weighted']:
        id_c = cp_results[method_name]['id']['coverage']
        ood_c = cp_results[method_name]['ood']['coverage']
        drop = (id_c - ood_c) * 100  # in percentage points
        coverage_drops.append(drop)

    colors = ['#457B9D', '#06A77D', '#F77F00']
    bars = ax.bar(methods, coverage_drops, color=colors, alpha=0.8,
                  edgecolor='black', linewidth=1.5)

    ax.set_ylabel('Coverage Drop (percentage points)', fontweight='bold')
    ax.set_title('OOD Robustness: Coverage Degradation', fontweight='bold', pad=20)
    ax.grid(True, axis='y', alpha=0.3, linewidth=0.5)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1)

    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}pp', ha='center', va='bottom',
                fontweight='bold', fontsize=14)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/fig8_cp_ood_robustness.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{output_dir}/fig8_cp_ood_robustness.pdf', bbox_inches='tight')
    plt.close()
    print("✓ Generated: fig8_cp_ood_robustness.png/.pdf")

def plot_prediction_set_size(cp_results, output_dir='experiments/ehr_sepsis2019'):
    """Plot 9: Average Prediction Set Size"""
    if cp_results is None:
        return

    fig, ax = plt.subplots(figsize=(9, 6))

    methods = ['Vanilla\nSplit CP', 'Mondrian CP\n(Gender)', 'Weighted CP\n(OOD Robust)']
    id_size = [cp_results['vanilla']['id']['avg_set_size'],
               cp_results['mondrian']['id']['avg_set_size'],
               cp_results['weighted']['id']['avg_set_size']]
    ood_size = [cp_results['vanilla']['ood']['avg_set_size'],
                cp_results['mondrian']['ood']['avg_set_size'],
                cp_results['weighted']['ood']['avg_set_size']]

    x = np.arange(len(methods))
    width = 0.35

    bars1 = ax.bar(x - width/2, id_size, width, label='ID Test',
                   color='#2E86AB', alpha=0.8, edgecolor='black', linewidth=1.5)
    bars2 = ax.bar(x + width/2, ood_size, width, label='OOD Test',
                   color='#A23B72', alpha=0.8, edgecolor='black', linewidth=1.5)

    ax.set_ylabel('Average Prediction Set Size', fontweight='bold')
    ax.set_title('Prediction Efficiency', fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.legend(loc='upper right', framealpha=0.95)
    ax.grid(True, axis='y', alpha=0.3, linewidth=0.5)

    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}', ha='center', va='bottom', fontsize=11)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/fig9_prediction_set_size.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{output_dir}/fig9_prediction_set_size.pdf', bbox_inches='tight')
    plt.close()
    print("✓ Generated: fig9_prediction_set_size.png/.pdf")

def main():
    print("="*60)
    print("GENERATING INDIVIDUAL PUBLICATION-QUALITY PLOTS")
    print("="*60)

    # Load results
    results, cp_results = load_results()

    print("\n📊 Basic Experiment Plots:")
    plot_risk_coverage_curve(results)
    plot_expected_cost_comparison(results)
    plot_calibration_ece(results)
    plot_clinical_safety_metrics(results)
    plot_ood_robustness(results)

    if cp_results:
        print("\n📊 Advanced CP Methods Plots:")
        plot_cp_methods_coverage(cp_results)
        plot_mondrian_fairness(cp_results)
        plot_cp_ood_robustness(cp_results)
        plot_prediction_set_size(cp_results)

    print("\n" + "="*60)
    print("✅ ALL PLOTS GENERATED SUCCESSFULLY!")
    print("="*60)
    print("\nGenerated files in experiments/ehr_sepsis2019/:")
    print("  • fig1_risk_coverage_curve.png/.pdf")
    print("  • fig2_expected_cost.png/.pdf")
    print("  • fig3_calibration_ece.png/.pdf")
    print("  • fig4_clinical_safety.png/.pdf")
    print("  • fig5_ood_robustness.png/.pdf")
    if cp_results:
        print("  • fig6_cp_coverage_comparison.png/.pdf")
        print("  • fig7_mondrian_fairness.png/.pdf")
        print("  • fig8_cp_ood_robustness.png/.pdf")
        print("  • fig9_prediction_set_size.png/.pdf")
    print("\n💡 All plots are saved in both PNG (300 DPI) and PDF formats")
    print("   for publication use.")

if __name__ == "__main__":
    main()
