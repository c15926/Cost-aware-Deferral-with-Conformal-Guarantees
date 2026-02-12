
import os, pandas as pd, numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

class AbsImageCSV(Dataset):
    """
    Expects CSV with columns: path (absolute), plus label columns in {0,1}.
    """
    def __init__(self, csv_path, label_names, img_size=320):
        self.df = pd.read_csv(csv_path)
        self.labels = label_names
        self.img_size = img_size
        self.tf = T.Compose([T.Resize((img_size, img_size)), T.ToTensor()])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row['path']).convert('L')
        x = self.tf(img)
        y = torch.tensor(row[self.labels].values.astype(np.float32))
        return x, y
