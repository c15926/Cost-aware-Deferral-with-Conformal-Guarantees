
import os, yaml, argparse, json, numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader

from src.data.abs_image_loader import AbsImageCSV
from src.models.xray_densenet import DenseNetMultiLabel
from src.calibration.temperature_scaling import TemperatureScaler
from src.conformal.split_cp import multilabel_split_cp_calibrate, multilabel_split_cp_predict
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
    logits = np.concatenate(logits_all,0); y = np.concatenate(y_all,0).astype(np.float32)
    return logits, y

def sigmoid(x): return 1/(1+np.exp(-x))

def main(cfg_path):
    with open(cfg_path,'r') as f: cfg = yaml.safe_load(f)
    device = get_device(cfg); L = cfg['data']['labels']; img_size = cfg['model']['img_size']

    train_set = AbsImageCSV(cfg['data']['train_csv'], L, img_size)
    calib_set = AbsImageCSV(cfg['data']['calib_csv'], L, img_size)
    id_set    = AbsImageCSV(cfg['data']['id_test_csv'], L, img_size)
    ood_set   = AbsImageCSV(cfg['data']['ood_test_csv'], L, img_size)

    train_loader = DataLoader(train_set, batch_size=cfg['train']['batch_size'], shuffle=True, num_workers=2)
    calib_loader = DataLoader(calib_set, batch_size=cfg['train']['batch_size'], shuffle=False, num_workers=2)
    id_loader    = DataLoader(id_set, batch_size=cfg['train']['batch_size'], shuffle=False, num_workers=2)
    ood_loader   = DataLoader(ood_set, batch_size=cfg['train']['batch_size'], shuffle=False, num_workers=2)

    model = DenseNetMultiLabel(num_labels=len(L), img_size=img_size, hidden_dim=cfg['model']['hidden_dim']).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg['train']['lr'], weight_decay=cfg['train']['weight_decay'])
    crit = nn.BCEWithLogitsLoss()

    for ep in range(cfg['train']['epochs']):
        tr_loss = train_epoch(model, train_loader, device, optim, crit)
        print(f"[Epoch {ep+1}] train loss = {tr_loss:.4f}")

    calib_logits, calib_y = infer(model, calib_loader, device)
    ts = TemperatureScaler(device=device)
    if cfg['calibration'].get('temperature_scaling', True):
        ts.fit(torch.from_numpy(calib_logits), torch.from_numpy(calib_y), is_multilabel=True)
        calib_logits = ts.transform(torch.from_numpy(calib_logits)).cpu().numpy()

    alpha = cfg['conformal']['alpha']
    qs = multilabel_split_cp_calibrate(calib_logits, calib_y, alpha=alpha)

    results = {}
    for split_name, loader in [('id_test', id_loader), ('ood_test', ood_loader)]:
        logits, y = infer(model, loader, device)
        if cfg['calibration'].get('temperature_scaling', True):
            logits = ts.transform(torch.from_numpy(logits)).cpu().numpy()
        C, set_size = multilabel_split_cp_predict(logits, qs)
        probs = sigmoid(logits)

        tau_grid = cfg['triage']['tau_grid']; costs = CostMatrix(**cfg['triage']['costs'])
        calib_probs = sigmoid(calib_logits)
        best_tau, summary = grid_search_tau(calib_probs, (calib_y.sum(axis=1)>0.5).astype(int), 
                                            probs, (y.sum(axis=1)>0.5).astype(int), tau_grid, costs)

        results[split_name] = {
            "alpha": alpha,
            "tau": float(best_tau),
            "expected_cost": float(summary['expected_cost']),
            "avg_set_size": float(set_size.mean()),
            "coverage_any": float((C.sum(axis=1) > 0).mean())
        }
        print(f"[{split_name}] alpha={alpha}, tau={best_tau}, expected_cost={summary['expected_cost']:.4f}, avg_set_size={set_size.mean():.2f}")

    exp_dir = os.path.join("experiments", cfg["task_name"]); os.makedirs(exp_dir, exist_ok=True)
    with open(os.path.join(exp_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument('--config', required=True); args = ap.parse_args(); main(args.config)
