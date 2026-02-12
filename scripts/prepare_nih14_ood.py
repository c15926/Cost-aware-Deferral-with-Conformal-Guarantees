
import os, argparse, pandas as pd, numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nih_images_root', required=True)
    ap.add_argument('--nih_labels_csv', required=True)
    ap.add_argument('--out_csv', required=True)
    ap.add_argument('--labels', nargs='+', default=['Atelectasis','Cardiomegaly','Consolidation','Edema','Pleural Effusion'])
    ap.add_argument('--max_per_label', type=int, default=8000)
    args = ap.parse_args()

    df = pd.read_csv(args.nih_labels_csv)
    assert 'Image Index' in df.columns and 'Finding Labels' in df.columns

    rename_map = {'Pleural Effusion':'Pleural_Effusion'}
    want = [rename_map.get(l,l) for l in args.labels]
    for l in want: df[l] = 0

    def parse_labels(s):
        return [x.strip() for x in str(s).split('|') if x.strip()]

    for i,row in df.iterrows():
        labs = parse_labels(row['Finding Labels'])
        labs = [rename_map.get(x,x) for x in labs]
        for l in labs:
            if l in want: df.at[i,l] = 1

    df['path'] = df['Image Index'].apply(lambda fn: os.path.abspath(os.path.join(args.nih_images_root, fn)))

    if args.max_per_label > 0:
        frames = []
        for l in want:
            pos = df[df[l]==1]
            pos = pos.sample(n=min(len(pos), args.max_per_label), random_state=42)
            frames.append(pos)
        df = pd.concat(frames).drop_duplicates(subset=['Image Index'])

    keep = ['path'] + want
    df[keep].to_csv(args.out_csv, index=False)
    print('Saved OOD CSV:', args.out_csv)

if __name__ == '__main__':
    main()
