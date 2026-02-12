
import numpy as np
def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins:int=15):
    yhat = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = (yhat == labels).astype(np.float32)
    bins = np.linspace(0.0, 1.0, n_bins+1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i+1]
        mask = (conf > lo) & (conf <= hi)
        if mask.sum() == 0: continue
        acc = correct[mask].mean()
        conf_avg = conf[mask].mean()
        ece += (mask.mean()) * abs(acc - conf_avg)
    return float(ece)
