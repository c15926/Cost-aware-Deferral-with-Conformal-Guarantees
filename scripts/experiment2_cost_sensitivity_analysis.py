"""
Experiment 2: Cost Function Sensitivity Analysis

This script analyzes:
- Expected cost landscape across different tau values
- Sensitivity analysis for different cost weight configurations
- Comparison with trivial baseline expected cost
- Robustness of tau=0.8 selection
"""

import os
import sys
import yaml
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from itertools import product

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.sepsis2019_loader import load_sepsis_splits
from src.models.tabular_mlp import MLPClassifier
from src.calibration.temperature_scaling import TemperatureScaler
from src.triage.cost import CostMatrix

def get_device(cfg):
    if cfg.get('device', 'auto') == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return cfg['device']

def train_epoch(model, loader, device, optim, crit):
    model.train()
    total = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optim.zero_grad()
        logits = model(x)
        loss = crit(logits, y)
        loss.backward()
        optim.step()
        total += loss.item() * x.size(0)
    return total / len(loader.dataset)

@torch.no_grad()
def infer(model, loader, device):
    model.eval()
    logits_all = []
    y_all = []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        logits_all.append(logits.cpu().numpy())
        y_all.append(y.numpy())
    logits = np.concatenate(logits_all, 0)
    y = np.concatenate(y_all, 0)
    ex = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = ex / ex.sum(axis=1, keepdims=True)
    return logits, probs, y

def expected_cost_from_confmat(tp, fp, tn, fn, defers, costs):
    """Compute expected cost from confusion matrix."""
    total = tp + fp + tn + fn + defers
    if total == 0:
        return 0.0
    return (costs.fn * fn + costs.fp * fp + costs.defer * defers) / total

def compute_expected_cost_at_tau(probs, labels, tau, costs):
    """Compute expected cost at a specific tau value."""
    max_probs = probs.max(axis=1)
    defer_mask = max_probs < tau
    keep = ~defer_mask

    if keep.sum() == 0:
        # All deferred
        return costs.defer, {
            'tp': 0, 'tn': 0, 'fp': 0, 'fn': 0,
            'defers': int(defer_mask.sum()),
            'coverage': 0.0
        }

    yhat = probs[keep].argmax(axis=1)
    y = labels[keep]

    tp = ((yhat == 1) & (y == 1)).sum()
    tn = ((yhat == 0) & (y == 0)).sum()
    fp = ((yhat == 1) & (y == 0)).sum()
    fn = ((yhat == 0) & (y == 1)).sum()
    n_defers = defer_mask.sum()

    cost = expected_cost_from_confmat(tp, fp, tn, fn, n_defers, costs)
    coverage = keep.mean()

    return cost, {
        'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn),
        'defers': int(n_defers),
        'coverage': float(coverage)
    }

def compute_trivial_baseline_cost(labels, costs):
    """
    Compute expected cost for trivial baseline: always predict no sepsis (class 0).

    Expected cost = prevalence * c_FN + (1 - prevalence) * 0
                  = prevalence * c_FN
    """
    prevalence = labels.mean()
    n = len(labels)
    n_pos = labels.sum()
    n_neg = n - n_pos

    # Always predict 0 (no sepsis) -> TP=0, TN=n_neg, FP=0, FN=n_pos
    expected_cost = (costs.fn * n_pos) / n

    return expected_cost, {
        'prevalence': float(prevalence),
        'n_samples': int(n),
        'n_positive': int(n_pos),
        'n_negative': int(n_neg),
        'tp': 0,
        'tn': int(n_neg),
        'fp': 0,
        'fn': int(n_pos)
    }

def grid_search_tau_detailed(calib_probs, calib_labels, test_probs, test_labels, tau_grid, costs):
    """
    Grid search for optimal tau with detailed results at each tau.
    """
    calib_results = []
    test_results = []

    for tau in tau_grid:
        # Calibration set
        calib_cost, calib_details = compute_expected_cost_at_tau(calib_probs, calib_labels, tau, costs)
        calib_results.append({
            'tau': tau,
            'expected_cost': calib_cost,
            **calib_details
        })

        # Test set
        test_cost, test_details = compute_expected_cost_at_tau(test_probs, test_labels, tau, costs)
        test_results.append({
            'tau': tau,
            'expected_cost': test_cost,
            **test_details
        })

    return calib_results, test_results

def main():
    cfg_path = 'configs/ehr_sepsis2019.yaml'
    with open(cfg_path, 'r') as f:
        cfg = yaml.safe_load(f)

    device = get_device(cfg)
    print(f"Using device: {device}")

    # Load data
    train_set, calib_set, id_set, ood_set = load_sepsis_splits(cfg['data'])
    in_dim = train_set[0][0].numel()

    train_loader = DataLoader(train_set, batch_size=cfg['train']['batch_size'], shuffle=True)
    calib_loader = DataLoader(calib_set, batch_size=512, shuffle=False)
    id_loader = DataLoader(id_set, batch_size=512, shuffle=False)
    ood_loader = DataLoader(ood_set, batch_size=512, shuffle=False)

    # Train model
    model = MLPClassifier(in_dim, cfg['model']['hidden_dims'], num_classes=2,
                          dropout=cfg['model']['dropout']).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg['train']['lr'],
                              weight_decay=cfg['train']['weight_decay'])
    crit = nn.CrossEntropyLoss()

    print("\n=== Training Base Model ===")
    for ep in range(cfg['train']['epochs']):
        loss = train_epoch(model, train_loader, device, optim, crit)
        print(f"[Epoch {ep+1}] train loss = {loss:.4f}")

    # Get calibration logits and apply temperature scaling
    calib_logits, calib_probs, calib_y = infer(model, calib_loader, device)
    ts = TemperatureScaler(device=device)
    if cfg['calibration'].get('temperature_scaling', True):
        ts.fit(torch.from_numpy(calib_logits), torch.from_numpy(calib_y), is_multilabel=False)
        calib_logits = ts.transform(torch.from_numpy(calib_logits)).cpu().numpy()
        ex = np.exp(calib_logits - calib_logits.max(axis=1, keepdims=True))
        calib_probs = ex / ex.sum(axis=1, keepdims=True)

    # Get test predictions
    id_logits, id_probs, id_y = infer(model, id_loader, device)
    ood_logits, ood_probs, ood_y = infer(model, ood_loader, device)

    if cfg['calibration'].get('temperature_scaling', True):
        id_logits = ts.transform(torch.from_numpy(id_logits)).cpu().numpy()
        ood_logits = ts.transform(torch.from_numpy(ood_logits)).cpu().numpy()

        id_probs = np.exp(id_logits - id_logits.max(axis=1, keepdims=True))
        id_probs = id_probs / id_probs.sum(axis=1, keepdims=True)

        ood_probs = np.exp(ood_logits - ood_logits.max(axis=1, keepdims=True))
        ood_probs = ood_probs / ood_probs.sum(axis=1, keepdims=True)

    results = {}

    # =====================================================
    # Part 1: Expected Cost Landscape Across Tau Values
    # =====================================================
    print("\n" + "="*60)
    print("PART 1: Expected Cost Landscape Across Tau Values")
    print("="*60)

    # Fine-grained tau grid
    tau_grid_fine = np.arange(0.5, 1.0, 0.01).tolist()
    default_costs = CostMatrix(fn=10.0, fp=1.0, defer=2.0)

    cost_landscape = {}

    for split_name, (probs, labels) in [('ID Test', (id_probs, id_y)),
                                         ('OOD Test', (ood_probs, ood_y))]:
        calib_results, test_results = grid_search_tau_detailed(
            calib_probs, calib_y, probs, labels, tau_grid_fine, default_costs
        )

        # Trivial baseline
        trivial_cost, trivial_details = compute_trivial_baseline_cost(labels, default_costs)

        # Find optimal tau based on calibration set
        optimal_idx = np.argmin([r['expected_cost'] for r in calib_results])
        optimal_tau = calib_results[optimal_idx]['tau']
        optimal_test_cost = test_results[optimal_idx]['expected_cost']

        cost_landscape[split_name.replace(' ', '_').lower()] = {
            'tau_grid': tau_grid_fine,
            'calib_results': calib_results,
            'test_results': test_results,
            'trivial_baseline_cost': trivial_cost,
            'trivial_baseline_details': trivial_details,
            'optimal_tau_from_calib': float(optimal_tau),
            'optimal_test_cost': float(optimal_test_cost)
        }

        print(f"\n--- {split_name} ---")
        print(f"Prevalence: {trivial_details['prevalence']:.4f}")
        print(f"Trivial Baseline Expected Cost (always predict no sepsis): {trivial_cost:.4f}")
        print(f"  Formula: prevalence * c_FN = {trivial_details['prevalence']:.4f} * 10 = {trivial_cost:.4f}")
        print(f"\nOptimal tau (from calibration): {optimal_tau:.2f}")
        print(f"Test Expected Cost at optimal tau: {optimal_test_cost:.4f}")
        print(f"Cost Improvement over Trivial Baseline: {((trivial_cost - optimal_test_cost) / trivial_cost * 100):.2f}%")

        # Show costs at key tau values
        print(f"\n{'tau':<8} {'Calib Cost':<12} {'Test Cost':<12} {'Coverage':<10} {'Defers':<8}")
        for cr, tr in zip(calib_results, test_results):
            if cr['tau'] in [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]:
                print(f"{cr['tau']:<8.2f} {cr['expected_cost']:<12.4f} {tr['expected_cost']:<12.4f} "
                      f"{tr['coverage']:<10.4f} {tr['defers']:<8}")

    results['cost_landscape'] = cost_landscape

    # =====================================================
    # Part 2: Cost Weight Sensitivity Analysis
    # =====================================================
    print("\n" + "="*60)
    print("PART 2: Cost Weight Sensitivity Analysis")
    print("="*60)

    # Different cost configurations to test
    cost_configurations = [
        {'name': 'Original (10:1:2)', 'fn': 10.0, 'fp': 1.0, 'defer': 2.0},
        {'name': 'High FN (20:1:2)', 'fn': 20.0, 'fp': 1.0, 'defer': 2.0},
        {'name': 'Low FN (5:1:2)', 'fn': 5.0, 'fp': 1.0, 'defer': 2.0},
        {'name': 'High FP (10:2:2)', 'fn': 10.0, 'fp': 2.0, 'defer': 2.0},
        {'name': 'High Defer (10:1:4)', 'fn': 10.0, 'fp': 1.0, 'defer': 4.0},
        {'name': 'Low Defer (10:1:1)', 'fn': 10.0, 'fp': 1.0, 'defer': 1.0},
        {'name': 'Balanced (5:1:1)', 'fn': 5.0, 'fp': 1.0, 'defer': 1.0},
        {'name': 'Clinical High (50:1:5)', 'fn': 50.0, 'fp': 1.0, 'defer': 5.0},
        {'name': 'Equal (1:1:1)', 'fn': 1.0, 'fp': 1.0, 'defer': 1.0},
    ]

    tau_grid_sensitivity = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]

    sensitivity_results = {}

    for split_name, (probs, labels) in [('ID Test', (id_probs, id_y)),
                                         ('OOD Test', (ood_probs, ood_y))]:
        split_results = []
        prevalence = labels.mean()

        print(f"\n--- {split_name} (Prevalence: {prevalence:.4f}) ---")
        print(f"{'Cost Config':<25} {'Trivial':<10} {'Opt Tau':<10} {'Opt Cost':<10} {'Improv %':<10}")

        for cost_config in cost_configurations:
            costs = CostMatrix(fn=cost_config['fn'], fp=cost_config['fp'], defer=cost_config['defer'])

            # Trivial baseline cost
            trivial_cost = prevalence * costs.fn

            # Grid search
            calib_results, test_results = grid_search_tau_detailed(
                calib_probs, calib_y, probs, labels, tau_grid_sensitivity, costs
            )

            optimal_idx = np.argmin([r['expected_cost'] for r in calib_results])
            optimal_tau = calib_results[optimal_idx]['tau']
            optimal_test_cost = test_results[optimal_idx]['expected_cost']

            improvement = (trivial_cost - optimal_test_cost) / trivial_cost * 100 if trivial_cost > 0 else 0

            split_results.append({
                'config_name': cost_config['name'],
                'costs': {'fn': cost_config['fn'], 'fp': cost_config['fp'], 'defer': cost_config['defer']},
                'trivial_baseline_cost': trivial_cost,
                'optimal_tau': float(optimal_tau),
                'optimal_cost': float(optimal_test_cost),
                'improvement_pct': improvement,
                'cost_at_tau_08': test_results[6]['expected_cost']  # tau=0.8
            })

            print(f"{cost_config['name']:<25} {trivial_cost:<10.4f} {optimal_tau:<10.2f} "
                  f"{optimal_test_cost:<10.4f} {improvement:<10.2f}")

        sensitivity_results[split_name.replace(' ', '_').lower()] = split_results

    results['sensitivity_analysis'] = sensitivity_results

    # =====================================================
    # Part 3: Tau Selection Robustness Analysis
    # =====================================================
    print("\n" + "="*60)
    print("PART 3: Tau Selection Robustness Analysis (tau=0.8)")
    print("="*60)

    tau_robustness = {}

    for split_name, (probs, labels) in [('ID Test', (id_probs, id_y)),
                                         ('OOD Test', (ood_probs, ood_y))]:
        print(f"\n--- {split_name} ---")

        # Get results for tau=0.8 vs optimal
        test_results_default = []
        for tau in tau_grid_fine:
            cost, details = compute_expected_cost_at_tau(probs, labels, tau, default_costs)
            test_results_default.append({'tau': tau, 'cost': cost, **details})

        optimal_idx = np.argmin([r['cost'] for r in test_results_default])
        optimal_tau = test_results_default[optimal_idx]['tau']
        optimal_cost = test_results_default[optimal_idx]['cost']

        # Find tau=0.8 result
        tau_08_idx = [i for i, r in enumerate(test_results_default) if abs(r['tau'] - 0.8) < 0.005][0]
        tau_08_cost = test_results_default[tau_08_idx]['cost']
        tau_08_coverage = test_results_default[tau_08_idx]['coverage']

        # Cost difference
        cost_diff = tau_08_cost - optimal_cost
        cost_diff_pct = (cost_diff / optimal_cost * 100) if optimal_cost > 0 else 0

        # Find range of tau where cost is within 5% of optimal
        optimal_range = [r['tau'] for r in test_results_default
                         if r['cost'] <= optimal_cost * 1.05]

        tau_robustness[split_name.replace(' ', '_').lower()] = {
            'optimal_tau': float(optimal_tau),
            'optimal_cost': float(optimal_cost),
            'tau_08_cost': float(tau_08_cost),
            'tau_08_coverage': float(tau_08_coverage),
            'cost_diff': float(cost_diff),
            'cost_diff_pct': float(cost_diff_pct),
            'tau_range_within_5pct': [float(min(optimal_range)), float(max(optimal_range))] if optimal_range else [],
            'tau_08_in_optimal_range': 0.8 in optimal_range if optimal_range else False
        }

        print(f"Optimal tau: {optimal_tau:.2f} (Cost: {optimal_cost:.4f})")
        print(f"tau=0.8 Cost: {tau_08_cost:.4f} (Coverage: {tau_08_coverage:.4f})")
        print(f"Cost difference: {cost_diff:.4f} ({cost_diff_pct:.2f}%)")
        if optimal_range:
            print(f"Tau range within 5% of optimal: [{min(optimal_range):.2f}, {max(optimal_range):.2f}]")
            print(f"tau=0.8 in optimal range: {0.8 >= min(optimal_range) and 0.8 <= max(optimal_range)}")

    results['tau_robustness'] = tau_robustness

    # Save results
    output_dir = 'experiments/ehr_sepsis2019'
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, 'experiment2_cost_sensitivity_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n=== Results saved to {output_dir}/experiment2_cost_sensitivity_results.json ===")

    # Create plots
    create_plots(results, output_dir)

    return results

def create_plots(results, output_dir):
    """Create visualization plots."""

    # =====================================================
    # Plot 1: Expected Cost Landscape
    # =====================================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for idx, (split_name, data) in enumerate(results['cost_landscape'].items()):
        ax = axes[idx]

        tau_grid = data['tau_grid']
        calib_costs = [r['expected_cost'] for r in data['calib_results']]
        test_costs = [r['expected_cost'] for r in data['test_results']]
        trivial_cost = data['trivial_baseline_cost']

        ax.plot(tau_grid, calib_costs, 'b-', linewidth=2, label='Calibration Set', alpha=0.7)
        ax.plot(tau_grid, test_costs, 'r-', linewidth=2, label='Test Set')
        ax.axhline(y=trivial_cost, color='gray', linestyle='--', linewidth=2,
                   label=f'Trivial Baseline ({trivial_cost:.3f})')
        ax.axvline(x=0.8, color='green', linestyle=':', linewidth=2, label='tau=0.8')

        # Mark optimal point
        optimal_tau = data['optimal_tau_from_calib']
        optimal_cost = data['optimal_test_cost']
        ax.scatter([optimal_tau], [optimal_cost], color='red', s=100, zorder=5,
                   label=f'Optimal (tau={optimal_tau:.2f}, cost={optimal_cost:.3f})')

        ax.set_xlabel('Tau (Confidence Threshold)', fontsize=12)
        ax.set_ylabel('Expected Cost', fontsize=12)
        ax.set_title(f'Expected Cost Landscape - {split_name.replace("_", " ").title()}', fontsize=14)
        ax.legend(loc='upper left', fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0.5, 1.0])

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'exp2_cost_landscape.pdf'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'exp2_cost_landscape.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # =====================================================
    # Plot 2: Coverage vs Cost Trade-off
    # =====================================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for idx, (split_name, data) in enumerate(results['cost_landscape'].items()):
        ax = axes[idx]

        coverages = [r['coverage'] for r in data['test_results']]
        costs = [r['expected_cost'] for r in data['test_results']]
        taus = data['tau_grid']

        scatter = ax.scatter(coverages, costs, c=taus, cmap='viridis', s=50, alpha=0.8)
        plt.colorbar(scatter, ax=ax, label='Tau')

        # Mark key tau values
        for tau_val in [0.6, 0.7, 0.8, 0.9]:
            idx_t = [i for i, t in enumerate(taus) if abs(t - tau_val) < 0.005]
            if idx_t:
                i = idx_t[0]
                ax.annotate(f'tau={tau_val}', (coverages[i], costs[i]),
                           xytext=(5, 5), textcoords='offset points', fontsize=9)

        ax.set_xlabel('Coverage', fontsize=12)
        ax.set_ylabel('Expected Cost', fontsize=12)
        ax.set_title(f'Coverage vs Cost Trade-off - {split_name.replace("_", " ").title()}', fontsize=14)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'exp2_coverage_cost_tradeoff.pdf'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'exp2_coverage_cost_tradeoff.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # =====================================================
    # Plot 3: Cost Weight Sensitivity Heatmap
    # =====================================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for idx, (split_name, sens_data) in enumerate(results['sensitivity_analysis'].items()):
        ax = axes[idx]

        config_names = [r['config_name'] for r in sens_data]
        optimal_costs = [r['optimal_cost'] for r in sens_data]
        trivial_costs = [r['trivial_baseline_cost'] for r in sens_data]
        improvements = [r['improvement_pct'] for r in sens_data]

        x = np.arange(len(config_names))
        width = 0.35

        bars1 = ax.bar(x - width/2, optimal_costs, width, label='Optimized Cost', color='steelblue')
        bars2 = ax.bar(x + width/2, trivial_costs, width, label='Trivial Baseline', color='lightcoral', alpha=0.7)

        # Add improvement percentages on top
        for i, (bar, imp) in enumerate(zip(bars1, improvements)):
            ax.annotate(f'{imp:.1f}%', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                       xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=8, color='green')

        ax.set_ylabel('Expected Cost', fontsize=12)
        ax.set_title(f'Cost Sensitivity Analysis - {split_name.replace("_", " ").title()}', fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(config_names, rotation=45, ha='right', fontsize=9)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'exp2_cost_sensitivity.pdf'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'exp2_cost_sensitivity.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # =====================================================
    # Plot 4: Optimal Tau vs Cost Configuration
    # =====================================================
    fig, ax = plt.subplots(figsize=(10, 6))

    for split_name, sens_data in results['sensitivity_analysis'].items():
        config_names = [r['config_name'] for r in sens_data]
        optimal_taus = [r['optimal_tau'] for r in sens_data]

        marker = 'o' if 'id' in split_name else 's'
        ax.plot(range(len(config_names)), optimal_taus, marker=marker, markersize=10,
                linewidth=2, label=split_name.replace('_', ' ').title())

    ax.axhline(y=0.8, color='green', linestyle='--', linewidth=2, label='tau=0.8 (paper)')
    ax.set_ylabel('Optimal Tau', fontsize=12)
    ax.set_xlabel('Cost Configuration', fontsize=12)
    ax.set_title('Optimal Tau Across Different Cost Configurations', fontsize=14)
    ax.set_xticks(range(len(config_names)))
    ax.set_xticklabels(config_names, rotation=45, ha='right', fontsize=9)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0.5, 1.0])

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'exp2_optimal_tau_variation.pdf'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'exp2_optimal_tau_variation.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Plots saved to {output_dir}")

if __name__ == "__main__":
    main()
