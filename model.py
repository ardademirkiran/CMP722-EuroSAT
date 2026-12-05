import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class EuroSATClassifier(nn.Module):

    def __init__(self, pretrained=False, num_classes=10):
        super().__init__()

        weights = ResNet18_Weights.DEFAULT if pretrained else None

        self.backbone = resnet18(weights=weights)

        self.backbone.fc = nn.Identity()

        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):

        features = self.backbone(x)
        logits = self.classifier(features)

        return logits