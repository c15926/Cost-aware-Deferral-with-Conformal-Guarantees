
import torch
import torch.nn as nn
import torch.optim as optim

class _TempScaleModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_t = nn.Parameter(torch.zeros(1))

    def forward(self, logits):
        T = torch.exp(self.log_t)
        return logits / T

class TemperatureScaler:
    def __init__(self, device="cpu"):
        self.module = _TempScaleModule().to(device)
        self.device = device
        self.fitted = False

    def fit(self, logits, labels, is_multilabel=False):
        self.module.train()
        opt = optim.LBFGS(self.module.parameters(), lr=0.1, max_iter=50)
        nll = nn.CrossEntropyLoss() if not is_multilabel else nn.BCEWithLogitsLoss()
        logits = logits.detach().to(self.device)
        labels = labels.detach().to(self.device)
        def closure():
            opt.zero_grad()
            scaled = self.module(logits)
            loss = nll(scaled, labels)
            loss.backward()
            return loss
        opt.step(closure)
        self.fitted = True

    def transform(self, logits):
        if not self.fitted:
            return logits
        with torch.no_grad():
            logits = logits.to(self.device)
            return self.module(logits)
