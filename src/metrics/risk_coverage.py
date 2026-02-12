
import numpy as np
def risk_coverage_curve(probs: np.ndarray, labels: np.ndarray, n_points:int=30):
    N = probs.shape[0]
    taus = np.linspace(0.0, 1.0, n_points)
    cover, risk = [], []
    yhat = probs.argmax(axis=1)
    correct = (yhat == labels).astype(np.float32)
    maxp = probs.max(axis=1)
    for tau in taus:
        keep = (maxp >= tau)
        cov = keep.mean()
        r = 0.0 if keep.sum()==0 else 1.0 - correct[keep].mean()
        cover.append(cov); risk.append(r)
    return np.array(cover), np.array(risk)
