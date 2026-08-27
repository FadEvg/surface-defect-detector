"""Модель: предобученный backbone из torchvision + новая голова классификатора."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models

SUPPORTED = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
    "resnet34": (models.resnet34, models.ResNet34_Weights.DEFAULT),
    "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
}


def build_model(
    backbone: str, num_classes: int, pretrained: bool = True, freeze: bool = False
) -> nn.Module:
    if backbone not in SUPPORTED:
        raise ValueError(f"backbone='{backbone}' не поддержан, доступны: {sorted(SUPPORTED)}")
    factory, weights = SUPPORTED[backbone]
    model = factory(weights=weights if pretrained else None)

    if freeze:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def resolve_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # Apple Silicon
        return torch.device("mps")
    return torch.device("cpu")
