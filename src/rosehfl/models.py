"""Models of Section VII-A: LeNet-5 for Fashion-MNIST, MobileNetV2 for CIFAR-10.

Layers are built and initialised in a fixed order, so a given torch seed gives the same initial model.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .weights import Weights


class LeNet5(nn.Module):
    """LeNet-5 for 1x28x28 inputs (about 62 k parameters)."""

    head = "fc3"

    def __init__(self, num_classes: int = 10, in_channels: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 6, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)
        self.pool = nn.MaxPool2d(2, 2)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class InvertedResidual(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, expand_ratio: int):
        super().__init__()
        self.use_residual = stride == 1 and in_channels == out_channels
        hidden = in_channels * expand_ratio
        layers: list[nn.Module] = []
        if expand_ratio != 1:
            layers += [nn.Conv2d(in_channels, hidden, 1, bias=False), nn.BatchNorm2d(hidden), nn.ReLU6(inplace=True)]
        layers += [nn.Conv2d(hidden, hidden, 3, stride=stride, padding=1, groups=hidden, bias=False),
                   nn.BatchNorm2d(hidden), nn.ReLU6(inplace=True),
                   nn.Conv2d(hidden, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels)]
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv(x) if self.use_residual else self.conv(x)


class MobileNetV2(nn.Module):
    """MobileNetV2 (Sandler et al.) adapted to 32x32 inputs: stride 1 in the stem and the second stage."""

    head = "classifier"
    # expansion t, output channels c, repeats n, first stride s
    stages = ((1, 16, 1, 1), (6, 24, 2, 1), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1))

    def __init__(self, num_classes: int = 10, in_channels: int = 3):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(in_channels, 32, 3, stride=1, padding=1, bias=False),
                                      nn.BatchNorm2d(32), nn.ReLU6(inplace=True))
        blocks, channels = [], 32
        for t, c, n, s in self.stages:
            for i in range(n):
                blocks.append(InvertedResidual(channels, c, s if i == 0 else 1, t))
                channels = c
        self.blocks = nn.Sequential(*blocks)
        self.last_conv = nn.Sequential(nn.Conv2d(channels, 1280, 1, bias=False), nn.BatchNorm2d(1280),
                                       nn.ReLU6(inplace=True))
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(1280, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.last_conv(self.blocks(self.features(x)))
        return self.classifier(self.avgpool(x).flatten(1))


MODELS = {"lenet5": LeNet5, "mobilenetv2": MobileNetV2}


def build_model(name: str, num_classes: int, in_channels: int) -> nn.Module:
    return MODELS[name](num_classes, in_channels)


def get_weights(model: nn.Module) -> Weights:
    """All state-dict entries (parameters and BatchNorm buffers) as numpy arrays, in state-dict order."""
    return [v.detach().cpu().numpy().copy() for v in model.state_dict().values()]


def set_weights(model: nn.Module, weights: Weights) -> None:
    state = {k: torch.from_numpy(np.asarray(w).copy()) for k, w in zip(model.state_dict(), weights)}
    model.load_state_dict(state, strict=True)


def uncompressed_layers(model: nn.Module) -> set[int]:
    """State-dict positions sent dense: BatchNorm entries and the classification head (Section III-C)."""
    bn = [name for name, m in model.named_modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    return {i for i, key in enumerate(model.state_dict())
            if key == model.head or key.startswith(model.head + ".")
            or any(key == p or key.startswith(p + ".") for p in bn)}
