
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset

class Sepsis2019Dataset(Dataset):
    def __init__(self, csv_path, feature_cols, label_col='label'):
        df = pd.read_csv(csv_path)
        self.X = df[feature_cols].astype(np.float32).values
        self.y = df[label_col].astype(int).values
        self.mu = self.X.mean(axis=0, keepdims=True)
        self.sd = self.X.std(axis=0, keepdims=True) + 1e-8
        self.X = (self.X - self.mu)/self.sd

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return torch.from_numpy(self.X[idx]), torch.tensor(self.y[idx], dtype=torch.long)

def load_sepsis_splits(cfg_data):
    cols = cfg_data['feature_cols']
    label = cfg_data['label_col']
    train = Sepsis2019Dataset(cfg_data['train_csv'], cols, label)
    calib = Sepsis2019Dataset(cfg_data['calib_csv'], cols, label)
    idt   = Sepsis2019Dataset(cfg_data['id_test_csv'], cols, label)
    ood   = Sepsis2019Dataset(cfg_data['ood_test_csv'], cols, label)
    return train, calib, idt, ood
