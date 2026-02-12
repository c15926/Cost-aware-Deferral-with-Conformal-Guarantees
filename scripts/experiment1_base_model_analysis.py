"""
Experiment 1: Comprehensive Base Model Performance Analysis

This script evaluates the base model's discriminative power by computing:
- AUROC (Area Under ROC Curve)
- AUPRC (Area Under Precision-Recall Curve)
- Sensitivity, Specificity at multiple thresholds
- F1 Score at multiple thresholds
- Comparison with trivial baseline (always predict no sepsis)
"""

import os
import sys
import yaml
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score, average_precision_score, roc_curve, precision_recall_curve,
    confusion_matrix, f1_score, accuracy_score
)
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.sepsis2019_loader import load_sepsis_splits
from src.models.tabular_mlp import MLPClassifier
from src.calibration.temperature_scaling import TemperatureScaler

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

def compute_metrics_at_threshold(y_true, y_pred_proba, threshold):
    """Compute sensitivity, specificity, F1 at a given threshold."""
    y_pred = (y_pred_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0
    accuracy = (tp + tn) / (tp + tn + fp + fn)

    return {
        'threshold': float(threshold),
        'sensitivity': float(sensitivity),
        'specificity': float(specificity),
        'ppv': float(ppv),
        'npv': float(npv),
        'f1': float(f1),
        'accuracy': float(accuracy),
        'tp': int(tp),
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn)
    }

def compute_comprehensive_metrics(y_true, y_pred_proba):
    """Compute all comprehensive metrics."""
    # AUROC and AUPRC
    auroc = roc_auc_score(y_true, y_pred_proba)
    auprc = average_precision_score(y_true, y_pred_proba)

    # ROC curve
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_pred_proba)

    # PR curve
    precision, recall, pr_thresholds = precision_recall_curve(y_true, y_pred_proba)

    # Metrics at standard thresholds
    standard_thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    metrics_at_thresholds = []
    for thr in standard_thresholds:
        metrics_at_thresholds.append(compute_metrics_at_threshold(y_true, y_pred_proba, thr))

    # Find optimal threshold (Youden's J statistic)
    j_scores = tpr - fpr
    optimal_idx = np.argmax(j_scores)
    optimal_threshold_youden = roc_thresholds[optimal_idx]

    # Find threshold for 95% sensitivity
    sens_95_idx = np.argmin(np.abs(tpr - 0.95))
    threshold_sens_95 = roc_thresholds[sens_95_idx]

    return {
        'auroc': auroc,
        'auprc': auprc,
        'metrics_at_thresholds': metrics_at_thresholds,
        'optimal_threshold_youden': float(optimal_threshold_youden),
        'optimal_metrics_youden': compute_metrics_at_threshold(y_true, y_pred_proba, optimal_threshold_youden),
        'threshold_sens_95': float(threshold_sens_95),
        'metrics_at_sens_95': compute_metrics_at_threshold(y_true, y_pred_proba, threshold_sens_95),
        'roc_curve': {'fpr': fpr.tolist(), 'tpr': tpr.tolist()},
        'pr_curve': {'precision': precision.tolist(), 'recall': recall.tolist()}
    }

def compute_trivial_baseline_metrics(y_true, prevalence):
    """Compute metrics for trivial baseline (always predict no sepsis)."""
    n = len(y_true)
    n_pos = y_true.sum()
    n_neg = n - n_pos

    # Always predict 0 (no sepsis)
    tp, fp, tn, fn = 0, 0, n_neg, n_pos

    return {
        'strategy': 'always_predict_no_sepsis',
        'prevalence': prevalence,
        'accuracy': tn / n,
        'error_rate': n_pos / n,
        'sensitivity': 0.0,
        'specificity': 1.0,
        'ppv': 0.0,
        'npv': tn / n,
        'f1': 0.0,
        'tp': int(tp),
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn)
    }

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

    # Get test predictions (with temperature scaling)
    id_logits, id_probs, id_y = infer(model, id_loader, device)
    ood_logits, ood_probs, ood_y = infer(model, ood_loader, device)

    if cfg['calibration'].get('temperature_scaling', True):
        id_logits = ts.transform(torch.from_numpy(id_logits)).cpu().numpy()
        ood_logits = ts.transform(torch.from_numpy(ood_logits)).cpu().numpy()

        id_probs = np.exp(id_logits - id_logits.max(axis=1, keepdims=True))
        id_probs = id_probs / id_probs.sum(axis=1, keepdims=True)

        ood_probs = np.exp(ood_logits - ood_logits.max(axis=1, keepdims=True))
        ood_probs = ood_probs / ood_probs.sum(axis=1, keepdims=True)

    # Compute comprehensive metrics
    results = {}

    for split_name, (probs, y_true) in [('ID Test', (id_probs, id_y)),
                                         ('OOD Test', (ood_probs, ood_y))]:
        print(f"\n=== {split_name} Results ===")

        # Get positive class probabilities
        pos_probs = probs[:, 1]

        # Compute prevalence
        prevalence = y_true.mean()
        print(f"Prevalence (sepsis rate): {prevalence:.4f} ({prevalence*100:.2f}%)")

        # Compute comprehensive metrics
        metrics = compute_comprehensive_metrics(y_true, pos_probs)

        # Compute trivial baseline
        trivial_baseline = compute_trivial_baseline_metrics(y_true, prevalence)

        # Print key results
        print(f"\n--- Discrimination Metrics ---")
        print(f"AUROC: {metrics['auroc']:.4f}")
        print(f"AUPRC: {metrics['auprc']:.4f}")

        print(f"\n--- Metrics at Standard Thresholds ---")
        print(f"{'Threshold':<10} {'Sens':<8} {'Spec':<8} {'PPV':<8} {'NPV':<8} {'F1':<8} {'Acc':<8}")
        for m in metrics['metrics_at_thresholds']:
            print(f"{m['threshold']:<10.1f} {m['sensitivity']:<8.4f} {m['specificity']:<8.4f} "
                  f"{m['ppv']:<8.4f} {m['npv']:<8.4f} {m['f1']:<8.4f} {m['accuracy']:<8.4f}")

        print(f"\n--- Optimal Threshold (Youden's J) ---")
        opt = metrics['optimal_metrics_youden']
        print(f"Threshold: {metrics['optimal_threshold_youden']:.4f}")
        print(f"Sensitivity: {opt['sensitivity']:.4f}, Specificity: {opt['specificity']:.4f}")
        print(f"F1: {opt['f1']:.4f}, Accuracy: {opt['accuracy']:.4f}")

        print(f"\n--- Threshold for 95% Sensitivity ---")
        sens95 = metrics['metrics_at_sens_95']
        print(f"Threshold: {metrics['threshold_sens_95']:.4f}")
        print(f"Sensitivity: {sens95['sensitivity']:.4f}, Specificity: {sens95['specificity']:.4f}")

        print(f"\n--- Trivial Baseline (Always Predict No Sepsis) ---")
        print(f"Error Rate: {trivial_baseline['error_rate']:.4f} ({trivial_baseline['error_rate']*100:.2f}%)")
        print(f"Accuracy: {trivial_baseline['accuracy']:.4f}")

        # Compare with model at 0.5 threshold
        model_at_05 = metrics['metrics_at_thresholds'][4]  # threshold 0.5
        print(f"\n--- Model vs Trivial Baseline Comparison ---")
        print(f"Model Error Rate (thr=0.5): {1-model_at_05['accuracy']:.4f}")
        print(f"Trivial Baseline Error Rate: {trivial_baseline['error_rate']:.4f}")
        print(f"Model Improvement: {(trivial_baseline['error_rate'] - (1-model_at_05['accuracy']))*100:.2f} percentage points")

        results[split_name.replace(' ', '_').lower()] = {
            'prevalence': float(prevalence),
            'n_samples': int(len(y_true)),
            'n_positive': int(y_true.sum()),
            'n_negative': int((1-y_true).sum()),
            'auroc': float(metrics['auroc']),
            'auprc': float(metrics['auprc']),
            'metrics_at_thresholds': metrics['metrics_at_thresholds'],
            'optimal_threshold_youden': float(metrics['optimal_threshold_youden']),
            'optimal_metrics_youden': metrics['optimal_metrics_youden'],
            'threshold_sens_95': float(metrics['threshold_sens_95']),
            'metrics_at_sens_95': metrics['metrics_at_sens_95'],
            'trivial_baseline': trivial_baseline,
            'roc_curve': metrics['roc_curve'],
            'pr_curve': metrics['pr_curve']
        }

    # Save results
    output_dir = 'experiments/ehr_sepsis2019'
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, 'experiment1_base_model_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n=== Results saved to {output_dir}/experiment1_base_model_results.json ===")

    # Create plots
    create_plots(results, output_dir)

    return results

def create_plots(results, output_dir):
    """Create ROC and PR curve plots."""

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ROC Curves
    ax1 = axes[0]
    for split_name, data in results.items():
        fpr = data['roc_curve']['fpr']
        tpr = data['roc_curve']['tpr']
        auroc = data['auroc']
        label = f"{split_name.replace('_', ' ').title()} (AUROC={auroc:.3f})"
        ax1.plot(fpr, tpr, label=label, linewidth=2)

    ax1.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)
    ax1.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
    ax1.set_ylabel('True Positive Rate (Sensitivity)', fontsize=12)
    ax1.set_title('ROC Curves: Base Model Discrimination', fontsize=14)
    ax1.legend(loc='lower right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0, 1])
    ax1.set_ylim([0, 1])

    # PR Curves
    ax2 = axes[1]
    for split_name, data in results.items():
        precision = data['pr_curve']['precision']
        recall = data['pr_curve']['recall']
        auprc = data['auprc']
        prevalence = data['prevalence']
        label = f"{split_name.replace('_', ' ').title()} (AUPRC={auprc:.3f})"
        ax2.plot(recall, precision, label=label, linewidth=2)

    # Add baseline prevalence lines
    for split_name, data in results.items():
        ax2.axhline(y=data['prevalence'], linestyle='--', alpha=0.5,
                    label=f"Random Baseline ({split_name.replace('_', ' ').title()}: {data['prevalence']:.3f})")

    ax2.set_xlabel('Recall (Sensitivity)', fontsize=12)
    ax2.set_ylabel('Precision (PPV)', fontsize=12)
    ax2.set_title('Precision-Recall Curves: Base Model Performance', fontsize=14)
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0, 1])
    ax2.set_ylim([0, 1])

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'exp1_roc_pr_curves.pdf'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'exp1_roc_pr_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Create metrics comparison bar chart
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Metrics at threshold 0.5
    metrics_names = ['Sensitivity', 'Specificity', 'PPV', 'NPV', 'F1', 'Accuracy']
    x = np.arange(len(metrics_names))
    width = 0.35

    ax = axes[0]
    for i, (split_name, data) in enumerate(results.items()):
        m = data['metrics_at_thresholds'][4]  # threshold 0.5
        values = [m['sensitivity'], m['specificity'], m['ppv'], m['npv'], m['f1'], m['accuracy']]
        offset = width/2 if i == 0 else -width/2
        bars = ax.bar(x + offset, values, width, label=split_name.replace('_', ' ').title())

        # Add value labels
        for bar, val in zip(bars, values):
            ax.annotate(f'{val:.2f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                       xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=8)

    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Metrics at Threshold = 0.5', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names, fontsize=10)
    ax.legend(fontsize=10)
    ax.set_ylim([0, 1.1])
    ax.grid(True, alpha=0.3, axis='y')

    # Model vs Trivial Baseline Comparison
    ax = axes[1]
    comparison_metrics = ['Error Rate', 'AUROC', 'AUPRC']
    x = np.arange(len(comparison_metrics))

    for i, (split_name, data) in enumerate(results.items()):
        m = data['metrics_at_thresholds'][4]
        model_error = 1 - m['accuracy']
        trivial_error = data['trivial_baseline']['error_rate']

        model_values = [model_error, data['auroc'], data['auprc']]
        trivial_values = [trivial_error, 0.5, data['prevalence']]  # Random AUROC=0.5, Random AUPRC=prevalence

        offset = width * (i - 0.5)

        ax.bar(x - 0.2 + offset, model_values, width*0.4, label=f'Model ({split_name.replace("_", " ").title()})', alpha=0.8)
        ax.bar(x + 0.2 + offset, trivial_values, width*0.4, label=f'Baseline ({split_name.replace("_", " ").title()})', alpha=0.5)

    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model vs Trivial/Random Baseline', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(comparison_metrics, fontsize=10)
    ax.legend(fontsize=8, ncol=2, loc='upper right')
    ax.set_ylim([0, 1.1])
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'exp1_metrics_comparison.pdf'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'exp1_metrics_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Plots saved to {output_dir}")

if __name__ == "__main__":
    main()
