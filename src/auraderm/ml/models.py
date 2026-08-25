"""模型定义：EfficientNet-B0 / ResNet18（迁移学习）与小 CNN（从零基线）。"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class SmallCNN(nn.Module):
    """小型 CNN（从零训练，无预训练），用于基线/CI smoke。"""

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_model(name: str, num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """构建模型；EfficientNet/ResNet 输入统一为 224×224（由 transform 负责）。"""
    name = name.lower()
    if name == "small_cnn":
        return SmallCNN(num_classes=num_classes)
    try:
        import torchvision.models as tvm  # noqa: PLC0415
    except ImportError as e:  # noqa: F841
        raise RuntimeError("缺少 torchvision，请先安装依赖") from e

    if name == "efficientnet_b0":
        weights = tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = tvm.efficientnet_b0(weights=weights)
        in_f = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_f, num_classes)
    elif name == "resnet18":
        weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = tvm.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"未知模型: {name}（可选 efficientnet_b0/resnet18/small_cnn）")

    if pretrained:
        logger.info("使用 %s 预训练权重初始化", name)
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
