import torch
import torch.nn as nn
from torchvision.models import resnet18


class SimCLR(nn.Module):

    def __init__(self, projection_dim=128):
        super().__init__()

        self.backbone = resnet18(weights=None)
        self.backbone.fc = nn.Identity()

        self.projector = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, projection_dim)
        )

    def forward(self, x):

        features = self.backbone(x)
        projections = self.projector(features)

        return projections