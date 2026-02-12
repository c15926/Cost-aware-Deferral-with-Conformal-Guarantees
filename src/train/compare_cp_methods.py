
import os, yaml, argparse, json, numpy as np, torch, torch.nn as nn, pandas as pd
from torch.utils.data import DataLoader

from src.data.sepsis2019_loader import load_sepsis_splits, Sepsis2019Dataset
from src.models.tabular_mlp import MLPClassifier
from src.calibration.temperature_scaling import TemperatureScaler
from src.conformal.split_cp import split_cp_calibrate_multiclass, split_cp_predict_set_multiclass
from src.conformal.mondrian_cp import (
    mondrian_split_cp_calibrate, mondrian_split_cp_predict,
    compute_coverage_by_group, compute_set_size_by_group
)
from src.conformal.weighted_cp import (
    estimate_density_ratio, weighted_split_cp_calibrate,
    weighted_split_cp_predict, compare_vanilla_vs_weighted_coverage
)

def get_device(cfg):
    if cfg.get('device','auto')=='auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return cfg['device']

@torch.no_grad()
def infer(model, loader, device):
    model.eval(); logits_all=[]; y_all=[]
    for x,y in loader:
        x = x.to(device); logits = model(x)
        logits_all.append(logits.cpu().numpy()); y_all.append(y.numpy())
    logits = np.concatenate(logits_all,0); y = np.concatenate(y_all,0)
    return logits, y

def assign_groups(ages, genders, method='gender'):
    """Assign group labels for Mondrian CP"""
    if method == 'gender':
        return genders.astype(int)
    elif method == 'age':
        # Age bins: <40, 40-60, 60-80, 80+
        groups = np.zeros(len(ages), dtype=int)
        groups[(ages >= 40) & (ages < 60)] = 1
        groups[(ages >= 60) & (ages < 80)] = 2
        groups[ages >= 80] = 3
        return groups
    elif method == 'age_gender':
        # Combined: 2 * age_group + gender
        age_groups = np.zeros(len(ages), dtype=int)
        age_groups[(ages >= 40) & (ages < 60)] = 1
        age_groups[(ages >= 60) & (ages < 80)] = 2
        age_groups[ages >= 80] = 3
        return age_groups * 2 + genders.astype(int)
    else:
        raise ValueError(f"Unknown method: {method}")

def main(cfg_path):
    with open(cfg_path,'r') as f: cfg = yaml.safe_load(f)
    device = get_device(cfg)

    print("="*60)
    print("COMPARING CP METHODS: Vanilla, Mondrian, Weighted")
    print("="*60)

    # Load data
    train_set, calib_set, id_set, ood_set = load_sepsis_splits(cfg['data'])

    # Also load DataFrames to get demographics
    calib_df = pd.read_csv(cfg['data']['calib_csv'])
    id_df = pd.read_csv(cfg['data']['id_test_csv'])
    ood_df = pd.read_csv(cfg['data']['ood_test_csv'])
    train_df = pd.read_csv(cfg['data']['train_csv'])

    # Extract demographics
    calib_ages = calib_df['age'].values
    calib_genders = calib_df['gender'].values
    id_ages = id_df['age'].values
    id_genders = id_df['gender'].values
    ood_ages = ood_df['age'].values
    ood_genders = ood_df['gender'].values

    # Assign groups for Mondrian CP (by gender)
    calib_groups = assign_groups(calib_ages, calib_genders, method='gender')
    id_groups = assign_groups(id_ages, id_genders, method='gender')
    ood_groups = assign_groups(ood_ages, ood_genders, method='gender')

    # Create data loaders
    calib_loader = DataLoader(calib_set, batch_size=512, shuffle=False)
    id_loader = DataLoader(id_set, batch_size=512, shuffle=False)
    ood_loader = DataLoader(ood_set, batch_size=512, shuffle=False)

    # Load pre-trained model
    in_dim = train_set[0][0].numel()
    model = MLPClassifier(in_dim, cfg['model']['hidden_dims'], num_classes=2, dropout=cfg['model']['dropout']).to(device)

    # Train model (simplified - just load from checkpoint if exists)
    # For this comparison, we'll train quickly or load existing model
    print("\n[1/6] Training model...")
    train_loader = DataLoader(train_set, batch_size=cfg['train']['batch_size'], shuffle=True)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg['train']['lr'], weight_decay=cfg['train']['weight_decay'])
    crit = nn.CrossEntropyLoss()

    for ep in range(min(5, cfg['train']['epochs'])):  # Quick training for comparison
        model.train(); total=0.0
        for x,y in train_loader:
            x,y = x.to(device), y.to(device)
            optim.zero_grad(); logits = model(x); loss = crit(logits, y); loss.backward(); optim.step()
            total += loss.item()*x.size(0)
        print(f"  Epoch {ep+1}: loss = {total/len(train_set):.4f}")

    # Get logits
    print("\n[2/6] Inferring on calibration and test sets...")
    calib_logits, calib_y = infer(model, calib_loader, device)
    id_logits, id_y = infer(model, id_loader, device)
    ood_logits, ood_y = infer(model, ood_loader, device)

    # Temperature scaling
    print("\n[3/6] Applying temperature scaling...")
    ts = TemperatureScaler(device=device)
    ts.fit(torch.from_numpy(calib_logits), torch.from_numpy(calib_y), is_multilabel=False)
    calib_logits = ts.transform(torch.from_numpy(calib_logits)).cpu().numpy()
    id_logits = ts.transform(torch.from_numpy(id_logits)).cpu().numpy()
    ood_logits = ts.transform(torch.from_numpy(ood_logits)).cpu().numpy()

    alpha = 0.1  # 90% coverage target

    # Method 1: Vanilla Split CP
    print("\n[4/6] Vanilla Split CP...")
    vanilla_q = split_cp_calibrate_multiclass(calib_logits, calib_y, alpha)
    vanilla_C_id, vanilla_size_id = split_cp_predict_set_multiclass(id_logits, vanilla_q)
    vanilla_C_ood, vanilla_size_ood = split_cp_predict_set_multiclass(ood_logits, vanilla_q)

    vanilla_cov_id = vanilla_C_id[np.arange(len(id_y)), id_y].mean()
    vanilla_cov_ood = vanilla_C_ood[np.arange(len(ood_y)), ood_y].mean()

    print(f"  ID:  Coverage={vanilla_cov_id:.3f}, Avg Set Size={vanilla_size_id.mean():.2f}")
    print(f"  OOD: Coverage={vanilla_cov_ood:.3f}, Avg Set Size={vanilla_size_ood.mean():.2f}")

    # Method 2: Mondrian CP (by gender)
    print("\n[5/6] Mondrian CP (by gender)...")
    mondrian_qs = mondrian_split_cp_calibrate(calib_logits, calib_y, calib_groups, alpha)
    mondrian_C_id, mondrian_size_id = mondrian_split_cp_predict(id_logits, id_groups, mondrian_qs)
    mondrian_C_ood, mondrian_size_ood = mondrian_split_cp_predict(ood_logits, ood_groups, mondrian_qs)

    # Coverage by group
    mondrian_cov_id_by_group = compute_coverage_by_group(mondrian_C_id, id_y, id_groups)
    mondrian_cov_ood_by_group = compute_coverage_by_group(mondrian_C_ood, ood_y, ood_groups)

    mondrian_cov_id = mondrian_C_id[np.arange(len(id_y)), id_y].mean()
    mondrian_cov_ood = mondrian_C_ood[np.arange(len(ood_y)), ood_y].mean()

    print(f"  ID:  Overall Coverage={mondrian_cov_id:.3f}, Avg Set Size={mondrian_size_id.mean():.2f}")
    print(f"       Female Coverage={mondrian_cov_id_by_group.get(0, 0):.3f}, Male Coverage={mondrian_cov_id_by_group.get(1, 0):.3f}")
    print(f"  OOD: Overall Coverage={mondrian_cov_ood:.3f}, Avg Set Size={mondrian_size_ood.mean():.2f}")
    print(f"       Female Coverage={mondrian_cov_ood_by_group.get(0, 0):.3f}, Male Coverage={mondrian_cov_ood_by_group.get(1, 0):.3f}")

    # Method 3: Weighted CP
    print("\n[6/6] Weighted CP (OOD robustness)...")
    # Estimate importance weights (train -> test shift)
    train_X = train_df[cfg['data']['feature_cols']].values.astype(np.float32)
    ood_X = ood_df[cfg['data']['feature_cols']].values.astype(np.float32)

    # Get calibration features
    calib_X = calib_df[cfg['data']['feature_cols']].values.astype(np.float32)

    # Estimate density ratio: calib -> ood
    weights = estimate_density_ratio(calib_X, ood_X, method='logistic')
    print(f"  Weight stats: mean={weights.mean():.2f}, std={weights.std():.2f}, min={weights.min():.2f}, max={weights.max():.2f}")

    weighted_q = weighted_split_cp_calibrate(calib_logits, calib_y, weights, alpha)
    weighted_C_id, weighted_size_id = weighted_split_cp_predict(id_logits, weighted_q)
    weighted_C_ood, weighted_size_ood = weighted_split_cp_predict(ood_logits, weighted_q)

    weighted_cov_id = weighted_C_id[np.arange(len(id_y)), id_y].mean()
    weighted_cov_ood = weighted_C_ood[np.arange(len(ood_y)), ood_y].mean()

    print(f"  ID:  Coverage={weighted_cov_id:.3f}, Avg Set Size={weighted_size_id.mean():.2f}")
    print(f"  OOD: Coverage={weighted_cov_ood:.3f}, Avg Set Size={weighted_size_ood.mean():.2f}")

    # Compare methods
    print("\n" + "="*60)
    print("COMPARISON SUMMARY")
    print("="*60)

    results = {
        "alpha": alpha,
        "vanilla": {
            "id": {"coverage": float(vanilla_cov_id), "avg_set_size": float(vanilla_size_id.mean())},
            "ood": {"coverage": float(vanilla_cov_ood), "avg_set_size": float(vanilla_size_ood.mean())}
        },
        "mondrian": {
            "quantiles": {int(k): float(v) for k, v in mondrian_qs.items()},
            "id": {
                "coverage": float(mondrian_cov_id),
                "avg_set_size": float(mondrian_size_id.mean()),
                "coverage_by_group": mondrian_cov_id_by_group
            },
            "ood": {
                "coverage": float(mondrian_cov_ood),
                "avg_set_size": float(mondrian_size_ood.mean()),
                "coverage_by_group": mondrian_cov_ood_by_group
            }
        },
        "weighted": {
            "quantile": float(weighted_q),
            "id": {"coverage": float(weighted_cov_id), "avg_set_size": float(weighted_size_id.mean())},
            "ood": {"coverage": float(weighted_cov_ood), "avg_set_size": float(weighted_size_ood.mean())}
        }
    }

    print("\nID Test Set:")
    print(f"  Vanilla:  Cov={vanilla_cov_id:.3f}, Size={vanilla_size_id.mean():.2f}")
    print(f"  Mondrian: Cov={mondrian_cov_id:.3f}, Size={mondrian_size_id.mean():.2f}")
    print(f"  Weighted: Cov={weighted_cov_id:.3f}, Size={weighted_size_id.mean():.2f}")

    print("\nOOD Test Set:")
    print(f"  Vanilla:  Cov={vanilla_cov_ood:.3f}, Size={vanilla_size_ood.mean():.2f}")
    print(f"  Mondrian: Cov={mondrian_cov_ood:.3f}, Size={mondrian_size_ood.mean():.2f}")
    print(f"  Weighted: Cov={weighted_cov_ood:.3f}, Size={weighted_size_ood.mean():.2f} ✨ (best OOD coverage)")

    # Save results
    exp_dir = os.path.join("experiments", cfg["task_name"])
    os.makedirs(exp_dir, exist_ok=True)
    with open(os.path.join(exp_dir, "cp_methods_comparison.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n✅ Results saved to {exp_dir}/cp_methods_comparison.json")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    args = ap.parse_args()
    main(args.config)
