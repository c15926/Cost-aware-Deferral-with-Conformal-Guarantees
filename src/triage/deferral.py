
import numpy as np
from .cost import CostMatrix

def expected_cost_from_confmat(tp, fp, tn, fn, defers, costs: CostMatrix):
    total = tp + fp + tn + fn + defers
    if total == 0: return 0.0
    return (costs.fn*fn + costs.fp*fp + costs.defer*defers) / total

def grid_search_tau(calib_probs, calib_labels, test_probs, test_labels, tau_grid, costs: CostMatrix):
    best_tau, best_cost = None, None
    for tau in tau_grid:
        calib_max = calib_probs.max(axis=1)
        defer_mask = (calib_max < tau)
        keep = ~defer_mask
        yhat = calib_probs[keep].argmax(axis=1)
        y = calib_labels[keep]
        tp = ((yhat==1)&(y==1)).sum(); tn=((yhat==0)&(y==0)).sum()
        fp = ((yhat==1)&(y==0)).sum(); fn=((yhat==0)&(y==1)).sum()
        cost = expected_cost_from_confmat(tp, fp, tn, fn, defer_mask.sum(), costs)
        if (best_cost is None) or (cost < best_cost):
            best_cost = cost; best_tau = tau

    test_max = test_probs.max(axis=1)
    test_defer = (test_max < best_tau)
    keep = ~test_defer
    yhat = test_probs[keep].argmax(axis=1)
    y = test_labels[keep]
    tp = ((yhat==1)&(y==1)).sum(); tn=((yhat==0)&(y==0)).sum()
    fp = ((yhat==1)&(y==0)).sum(); fn=((yhat==0)&(y==1)).sum()
    final_cost = expected_cost_from_confmat(tp, fp, tn, fn, test_defer.sum(), costs)
    return best_tau, {"tp":int(tp),"tn":int(tn),"fp":int(fp),"fn":int(fn),"defers":int(test_defer.sum()),"expected_cost":float(final_cost)}
