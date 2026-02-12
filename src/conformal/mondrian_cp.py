
import numpy as np
from typing import Dict, Callable

def softmax_np(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def mondrian_split_cp_calibrate(
    calib_logits: np.ndarray,
    calib_y: np.ndarray,
    calib_groups: np.ndarray,
    alpha: float
) -> Dict[int, float]:
    """
    Mondrian Conformal Prediction - calibrate separate quantiles per group.

    Args:
        calib_logits: (N, K) logits for calibration set
        calib_y: (N,) true labels
        calib_groups: (N,) group assignments (e.g., 0=Female, 1=Male)
        alpha: Miscoverage level (e.g., 0.1 for 90% coverage)

    Returns:
        Dictionary mapping group_id -> quantile threshold
    """
    probs = softmax_np(calib_logits)
    unique_groups = np.unique(calib_groups)
    quantiles = {}

    for g in unique_groups:
        mask = (calib_groups == g)
        if mask.sum() == 0:
            continue

        # Conformity scores: 1 - P(true class)
        true_probs = probs[mask, calib_y[mask]]
        nonconf = 1.0 - true_probs

        # Compute group-specific quantile
        q = np.quantile(nonconf, 1.0 - alpha, method="higher")
        quantiles[int(g)] = float(q)

    return quantiles

def mondrian_split_cp_predict(
    test_logits: np.ndarray,
    test_groups: np.ndarray,
    quantiles: Dict[int, float]
) -> tuple:
    """
    Predict conformal sets using Mondrian CP.

    Args:
        test_logits: (N, K) logits for test set
        test_groups: (N,) group assignments
        quantiles: Dictionary mapping group_id -> quantile

    Returns:
        C: (N, K) boolean prediction sets
        set_size: (N,) size of each prediction set
    """
    probs = softmax_np(test_logits)
    N, K = probs.shape
    C = np.zeros((N, K), dtype=bool)

    for i in range(N):
        g = int(test_groups[i])
        # Use group-specific quantile, fallback to max if group not seen
        q = quantiles.get(g, max(quantiles.values()) if quantiles else 1.0)

        # Include class k if 1 - P(k) <= q
        nonconf_all = 1.0 - probs[i]
        C[i] = (nonconf_all <= q)

    set_size = C.sum(axis=1)
    return C, set_size

def compute_coverage_by_group(
    C: np.ndarray,
    y_true: np.ndarray,
    groups: np.ndarray
) -> Dict[int, float]:
    """
    Compute coverage (% of times true label is in prediction set) per group.

    Args:
        C: (N, K) boolean prediction sets
        y_true: (N,) true labels
        groups: (N,) group assignments

    Returns:
        Dictionary mapping group_id -> coverage
    """
    unique_groups = np.unique(groups)
    coverage_per_group = {}

    for g in unique_groups:
        mask = (groups == g)
        if mask.sum() == 0:
            continue

        # Check if true label is in prediction set
        covered = C[mask, y_true[mask]].mean()
        coverage_per_group[int(g)] = float(covered)

    return coverage_per_group

def compute_set_size_by_group(
    set_size: np.ndarray,
    groups: np.ndarray
) -> Dict[int, float]:
    """
    Compute average prediction set size per group.

    Args:
        set_size: (N,) size of each prediction set
        groups: (N,) group assignments

    Returns:
        Dictionary mapping group_id -> average set size
    """
    unique_groups = np.unique(groups)
    size_per_group = {}

    for g in unique_groups:
        mask = (groups == g)
        if mask.sum() == 0:
            continue

        avg_size = set_size[mask].mean()
        size_per_group[int(g)] = float(avg_size)

    return size_per_group
