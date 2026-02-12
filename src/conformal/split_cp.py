
import numpy as np

def softmax_np(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def multilabel_split_cp_calibrate(calib_logits: np.ndarray, calib_y: np.ndarray, alpha: float):
    M, L = calib_logits.shape
    qs = np.zeros(L, dtype=np.float32)
    probs = 1/(1+np.exp(-calib_logits))
    for l in range(L):
        y = calib_y[:, l]
        p = probs[:, l]
        nonconf = np.where(y>0.5, 1-p, p)
        qs[l] = np.quantile(nonconf, 1.0 - alpha, method="higher")
    return qs

def multilabel_split_cp_predict(test_logits: np.ndarray, qs: np.ndarray):
    probs = 1/(1+np.exp(-test_logits))
    L = probs.shape[1]
    C = np.zeros_like(probs, dtype=bool)
    for l in range(L):
        nonconf = np.maximum(1-probs[:, l], probs[:, l])
        C[:, l] = nonconf <= qs[l]
    set_size = C.sum(axis=1)
    return C, set_size

def split_cp_calibrate_multiclass(calib_logits: np.ndarray, calib_y: np.ndarray, alpha: float):
    probs = softmax_np(calib_logits)
    true_p = probs[np.arange(len(calib_y)), calib_y]
    nonconf = 1.0 - true_p
    q = np.quantile(nonconf, 1.0 - alpha, method="higher")
    return q

def split_cp_predict_set_multiclass(test_logits: np.ndarray, q: float):
    probs = softmax_np(test_logits)
    nonconf_all = 1.0 - probs
    C = nonconf_all <= q
    set_size = C.sum(axis=1)
    return C, set_size
