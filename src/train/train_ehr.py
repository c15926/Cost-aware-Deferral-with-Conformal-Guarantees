
import os, yaml, argparse, json, numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader

from src.data.sepsis2019_loader import load_sepsis_splits
from src.models.tabular_mlp import MLPClassifier
from src.calibration.temperature_scaling import TemperatureScaler
from src.metrics.calibration import expected_calibration_error
from src.metrics.risk_coverage import risk_coverage_curve
from src.metrics.clinical import npv_at_sensitivity
from src.triage.cost import CostMatrix
from src.triage.deferral import grid_search_tau

def get_device(cfg):
    if cfg.get('device','auto')=='auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return cfg['device']

def train_epoch(model, loader, device, optim, crit):
    model.train(); total=0.0
    for x,y in loader:
        x,y = x.to(device), y.to(device)
        optim.zero_grad(); logits = model(x); loss = crit(logits, y); loss.backward(); optim.step()
        total += loss.item()*x.size(0)
    return total/len(loader.dataset)

@torch.no_grad()
def infer(model, loader, device):
    model.eval(); logits_all=[]; y_all=[]
    for x,y in loader:
        x = x.to(device); logits = model(x)
        logits_all.append(logits.cpu().numpy()); y_all.append(y.numpy())
    logits = np.concatenate(logits_all,0); y = np.concatenate(y_all,0)
    ex = np.exp(logits - logits.max(axis=1, keepdims=True)); probs = ex / ex.sum(axis=1, keepdims=True)
    return logits, probs, y

def main(cfg_path):
    with open(cfg_path,'r') as f: cfg = yaml.safe_load(f)
    device = get_device(cfg)

    train_set, calib_set, id_set, ood_set = load_sepsis_splits(cfg['data'])
    in_dim = train_set[0][0].numel()

    train_loader = DataLoader(train_set, batch_size=cfg['train']['batch_size'], shuffle=True)
    calib_loader = DataLoader(calib_set, batch_size=512, shuffle=False)
    id_loader    = DataLoader(id_set, batch_size=512, shuffle=False)
    ood_loader   = DataLoader(ood_set, batch_size=512, shuffle=False)

    model = MLPClassifier(in_dim, cfg['model']['hidden_dims'], num_classes=2, dropout=cfg['model']['dropout']).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg['train']['lr'], weight_decay=cfg['train']['weight_decay'])
    crit = nn.CrossEntropyLoss()

    for ep in range(cfg['train']['epochs']):
        loss = train_epoch(model, train_loader, device, optim, crit)
        print(f"[Epoch {ep+1}] train loss = {loss:.4f}")

    calib_logits, calib_probs, calib_y = infer(model, calib_loader, device)
    ts = TemperatureScaler(device=device)
    if cfg['calibration'].get('temperature_scaling', True):
        ts.fit(torch.from_numpy(calib_logits), torch.from_numpy(calib_y), is_multilabel=False)
        calib_logits = ts.transform(torch.from_numpy(calib_logits)).cpu().numpy()
        ex = np.exp(calib_logits - calib_logits.max(axis=1, keepdims=True)); calib_probs = ex / ex.sum(axis=1, keepdims=True)

    id_logits, id_probs, id_y = infer(model, id_loader, device)
    ood_logits, ood_probs, ood_y = infer(model, ood_loader, device)
    if cfg['calibration'].get('temperature_scaling', True):
        id_logits = ts.transform(torch.from_numpy(id_logits)).cpu().numpy()
        ood_logits = ts.transform(torch.from_numpy(ood_logits)).cpu().numpy()
        id_probs = np.exp(id_logits - id_logits.max(axis=1, keepdims=True)); id_probs = id_probs/id_probs.sum(axis=1, keepdims=True)
        ood_probs = np.exp(ood_logits - ood_logits.max(axis=1, keepdims=True)); ood_probs = ood_probs/ood_probs.sum(axis=1, keepdims=True)

    tau_grid = cfg['triage']['tau_grid']; costs = CostMatrix(**cfg['triage']['costs'])
    results = {}
    for split_name, (test_probs, test_y) in {'id_test':(id_probs,id_y), 'ood_test':(ood_probs,ood_y)}.items():
        best_tau, summary = grid_search_tau(calib_probs, calib_y, test_probs, test_y, tau_grid, costs)
        pos = test_probs[:,1]
        ece = expected_calibration_error(test_probs, test_y)
        npv_res = npv_at_sensitivity(pos, test_y, cfg['metrics']['target_sensitivity'])
        cov, risk = risk_coverage_curve(test_probs, test_y)

        results[split_name] = {
            "tau": float(best_tau),
            "expected_cost": float(summary['expected_cost']),
            "ece": float(ece),
            "npv_at_sens": npv_res,
            "rc_curve": {"coverage": cov.tolist(), "risk": risk.tolist()},
        }
        print(f"[{split_name}] tau={best_tau}, ExpectedCost={summary['expected_cost']:.4f}, ECE={ece:.3f}, NPV@Sens={npv_res}")

    exp_dir = os.path.join("experiments", cfg["task_name"]); os.makedirs(exp_dir, exist_ok=True)
    with open(os.path.join(exp_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument('--config', required=True); args = ap.parse_args(); main(args.config)
