
import torch
import torch.nn as nn
from typing import List

class MLPClassifier(nn.Module):
    def __init__(self, in_dim:int, hidden_dims:List[int], num_classes:int=2, dropout:float=0.1):
        super().__init__()
        layers = []
        d = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers += [nn.Linear(d, num_classes)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
