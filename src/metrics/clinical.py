
import numpy as np
def npv_at_sensitivity(scores: np.ndarray, labels: np.ndarray, target_sens: float):
    order = np.argsort(scores)[::-1]
    s = scores[order]; y = labels[order]
    P = y.sum(); TP=0; FP=0; TN=(y==0).sum(); FN=P
    best = {"npv":0.0,"thr":1.0,"sens":0.0,"spec":0.0}
    last=None
    for i, sc in enumerate(s):
        if last is None or sc!=last:
            sens = TP/(TP+FN+1e-12)
            if sens >= target_sens:
                npv = TN/(TN+FN+1e-12)
                spec = TN/(TN+FP+1e-12)
                if npv > best["npv"]:
                    best = {"npv":float(npv),"thr":float(sc),"sens":float(sens),"spec":float(spec)}
            last=sc
        if y[i]==1: TP+=1; FN-=1
        else: FP+=1; TN-=1
    return best
