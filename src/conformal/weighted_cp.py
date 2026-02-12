
import numpy as np
from sklearn.linear_model import LogisticRegression

def softmax_np(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def estimate_density_ratio(
    X_train: np.ndarray,
    X_test: np.ndarray,
    method: str = 'logistic'
) -> np.ndarray:
    """
    Estimate density ratio w(x) = p_test(x) / p_train(x) using binary classification.

    The idea: Train a classifier to distinguish test from train samples.
    Then w(x) ≈ P(y=test|x) / P(y=train|x) = p(x|test) / p(x|train) * constant

    Args:
        X_train: (N_train, D) features from training distribution
        X_test: (N_test, D) features from test distribution
        method: 'logistic' or 'none' (uniform weights)

    Returns:
        weights: (N_train,) importance weights for training samples
    """
    if method == 'none':
        return np.ones(len(X_train))

    # Create binary classification problem
    n_train = len(X_train)
    n_test = len(X_test)

    X_combined = np.vstack([X_train, X_test])
    y_combined = np.concatenate([np.zeros(n_train), np.ones(n_test)])

    # Train logistic regression to distinguish distributions
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_combined, y_combined)

    # Predict probability of being from test distribution
    p_test = clf.predict_proba(X_train)[:, 1]  # P(y=test|x)
    p_train = 1 - p_test  # P(y=train|x)

    # Density ratio (clip to avoid extreme weights)
    weights = np.clip(p_test / (p_train + 1e-10), 0.1, 10.0)

    # Normalize weights to sum to N (to maintain effective sample size)
    weights = weights * (len(weights) / weights.sum())

    return weights

def weighted_split_cp_calibrate(
    calib_logits: np.ndarray,
    calib_y: np.ndarray,
    calib_weights: np.ndarray,
    alpha: float
) -> float:
    """
    Weighted Conformal Prediction - use importance weights in quantile calculation.

    Args:
        calib_logits: (N, K) logits for calibration set
        calib_y: (N,) true labels
        calib_weights: (N,) importance weights
        alpha: Miscoverage level

    Returns:
        Weighted quantile threshold
    """
    probs = softmax_np(calib_logits)

    # Conformity scores: 1 - P(true class)
    true_probs = probs[np.arange(len(calib_y)), calib_y]
    nonconf = 1.0 - true_probs

    # Compute weighted quantile
    # Sort by nonconformity score
    sorted_idx = np.argsort(nonconf)
    sorted_scores = nonconf[sorted_idx]
    sorted_weights = calib_weights[sorted_idx]

    # Cumulative weighted sum
    cum_weights = np.cumsum(sorted_weights)
    total_weight = cum_weights[-1]

    # Find quantile: smallest score where cumulative weight >= (1-alpha) * total_weight
    threshold_weight = (1.0 - alpha) * total_weight
    quantile_idx = np.searchsorted(cum_weights, threshold_weight, side='right')
    quantile_idx = min(quantile_idx, len(sorted_scores) - 1)

    q = sorted_scores[quantile_idx]

    return float(q)

def weighted_split_cp_predict(
    test_logits: np.ndarray,
    quantile: float
) -> tuple:
    """
    Predict conformal sets using weighted CP quantile.

    Args:
        test_logits: (N, K) logits for test set
        quantile: Weighted quantile threshold

    Returns:
        C: (N, K) boolean prediction sets
        set_size: (N,) size of each prediction set
    """
    probs = softmax_np(test_logits)
    nonconf_all = 1.0 - probs
    C = (nonconf_all <= quantile)
    set_size = C.sum(axis=1)

    return C, set_size

def compare_vanilla_vs_weighted_coverage(
    vanilla_C: np.ndarray,
    weighted_C: np.ndarray,
    y_true: np.ndarray
) -> dict:
    """
    Compare coverage of vanilla Split CP vs Weighted CP.

    Args:
        vanilla_C: (N, K) prediction sets from vanilla Split CP
        weighted_C: (N, K) prediction sets from Weighted CP
        y_true: (N,) true labels

    Returns:
        Dictionary with coverage and set size metrics
    """
    # Coverage: % of times true label is in prediction set
    vanilla_coverage = vanilla_C[np.arange(len(y_true)), y_true].mean()
    weighted_coverage = weighted_C[np.arange(len(y_true)), y_true].mean()

    # Average set size
    vanilla_size = vanilla_C.sum(axis=1).mean()
    weighted_size = weighted_C.sum(axis=1).mean()

    return {
        'vanilla_coverage': float(vanilla_coverage),
        'weighted_coverage': float(weighted_coverage),
        'vanilla_avg_size': float(vanilla_size),
        'weighted_avg_size': float(weighted_size),
        'coverage_improvement': float(weighted_coverage - vanilla_coverage),
        'size_ratio': float(weighted_size / vanilla_size) if vanilla_size > 0 else 0.0
    }
