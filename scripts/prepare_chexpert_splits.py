
import os, argparse, pandas as pd, numpy as np

def make_abs(csv_path, root, labels):
    df = pd.read_csv(csv_path)
    assert 'Path' in df.columns, f"'Path' column not in {csv_path}"
    for c in labels:
        if c not in df.columns:
            df[c] = 0
    keep_cols = ['Path'] + labels
    df = df[keep_cols].copy()
    df['path'] = df['Path'].apply(lambda p: os.path.abspath(os.path.join(root, p)))
    df.drop(columns=['Path'], inplace=True)
    df[labels] = df[labels].fillna(0).replace(-1, 0)
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--chexpert_root', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--labels', nargs='+', default=['Atelectasis','Cardiomegaly','Consolidation','Edema','Pleural_Effusion'])
    ap.add_argument('--calib_frac', type=float, default=0.1)
    args = ap.parse_args()

    train_csv = os.path.join(args.chexpert_root, 'train.csv')
    valid_csv = os.path.join(args.chexpert_root, 'valid.csv')
    assert os.path.exists(train_csv) and os.path.exists(valid_csv), "train.csv/valid.csv not found"

    os.makedirs(args.out_dir, exist_ok=True)
    train_df = make_abs(train_csv, args.chexpert_root, args.labels)
    valid_df = make_abs(valid_csv, args.chexpert_root, args.labels)

    rng = np.random.default_rng(42)
    idx = np.arange(len(train_df)); rng.shuffle(idx)
    n_calib = int(len(idx) * args.calib_frac)
    calib_df = train_df.iloc[idx[:n_calib]].reset_index(drop=True)
    tr_df    = train_df.iloc[idx[n_calib:]].reset_index(drop=True)

    tr_df.to_csv(os.path.join(args.out_dir, 'chexpert_train_abs.csv'), index=False)
    calib_df.to_csv(os.path.join(args.out_dir, 'chexpert_calib_abs.csv'), index=False)
    valid_df.to_csv(os.path.join(args.out_dir, 'chexpert_valid_abs.csv'), index=False)
    print('Saved CSVs to', args.out_dir)

if __name__ == '__main__':
    main()
