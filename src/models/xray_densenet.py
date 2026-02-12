
import torch
import torch.nn as nn
import torchvision.models as models

class DenseNetMultiLabel(nn.Module):
    def __init__(self, num_labels:int=5, img_size:int=320, hidden_dim:int=512):
        super().__init__()
        self.backbone = models.densenet121(weights=None)
        in_f = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Identity()
        self.head = nn.Sequential(
            nn.Linear(in_f, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_labels)
        )

    def forward(self, x):
        feats = self.backbone(x.repeat(1,3,1,1))
        logits = self.head(feats)
        return logits
