
import os, argparse, pandas as pd, numpy as np

FEATS = ["HR","O2Sat","SBP","MAP","DBP","Resp","Temp","FiO2","Potassium","Chloride",
         "Glucose","Calcium","WBC","Platelets","Hct","Hgb","PaCO2","pH","BUN","Creatinine",
         "Lactate","Bilirubin_direct","Bilirubin_total","AST","Alkalinephos","SaO2","EtCO2"]

def locf(df):
    return df.ffill().bfill().fillna(0.0)

def process_patient(psv_path, horizon=6):
    df = pd.read_csv(psv_path, sep='|')
    assert 'SepsisLabel' in df.columns and 'ICULOS' in df.columns
    df = df.sort_values('ICULOS')
    df_impute = df.copy()
    df_impute[FEATS] = locf(df_impute[FEATS])

    # Extract demographics (same across all time points)
    age = df['Age'].iloc[0]
    gender = df['Gender'].iloc[0]

    onset_idx = np.where(df['SepsisLabel'].values==1)[0]
    if len(onset_idx)>0:
        t_on = int(onset_idx[0])
        t_ref = t_on - horizon
        if t_ref >= 0:
            x = df_impute.iloc[t_ref][FEATS].astype(float).values
            return x, 1, age, gender
    if df['ICULOS'].max() >= horizon:
        t_ref = int(min(len(df_impute)-1, horizon))
        x = df_impute.iloc[t_ref][FEATS].astype(float).values
        return x, 0, age, gender
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--horizon', type=int, default=6)
    ap.add_argument('--test_frac', type=float, default=0.2)
    ap.add_argument('--calib_frac', type=float, default=0.2)
    ap.add_argument('--ood_by_time', type=bool, default=True)
    args = ap.parse_args()

    files = [os.path.join(args.train_dir, f) for f in os.listdir(args.train_dir) if f.endswith('.psv')]
    files = sorted(files)
    X, Y, Ages, Genders = [], [], [], []
    for p in files:
        try:
            out = process_patient(p, horizon=args.horizon)
            if out is None: continue
            x, y, age, gender = out
            if np.any(pd.isna(x)): continue
            X.append(x); Y.append(y); Ages.append(age); Genders.append(gender)
        except Exception as e:
            continue
    X = np.array(X, dtype=float); Y = np.array(Y, dtype=int)
    Ages = np.array(Ages, dtype=float); Genders = np.array(Genders, dtype=int)
    print('Samples:', X.shape, 'Pos rate:', Y.mean())

    n = len(Y)
    n_ood = int(n*args.test_frac)
    idx_all = np.arange(n)
    id_idx = idx_all[:-n_ood]
    ood_idx = idx_all[-n_ood:] if args.ood_by_time else idx_all[:n_ood]

    rng = np.random.default_rng(42)
    rng.shuffle(id_idx)
    n_calib = int(len(id_idx)*args.calib_frac)
    n_test  = int(len(id_idx)*args.test_frac)
    calib_idx = id_idx[:n_calib]
    test_idx  = id_idx[n_calib:n_calib+n_test]
    train_idx = id_idx[n_calib+n_test:]

    os.makedirs(args.out_dir, exist_ok=True)
    feat_cols = FEATS
    def dump(path, indices):
        df = pd.DataFrame(X[indices], columns=feat_cols)
        df['label'] = Y[indices]
        df['age'] = Ages[indices]
        df['gender'] = Genders[indices]
        df.to_csv(path, index=False)
        print('Saved', path, len(indices))

    dump(os.path.join(args.out_dir,'sepsis2019_train.csv'), train_idx)
    dump(os.path.join(args.out_dir,'sepsis2019_calib.csv'), calib_idx)
    dump(os.path.join(args.out_dir,'sepsis2019_id_test.csv'), test_idx)
    dump(os.path.join(args.out_dir,'sepsis2019_ood_test.csv'), ood_idx)

if __name__ == '__main__':
    main()
