"""模型定义与权重加载（训练/推理共用，避免结构漂移）。"""
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.models as models

from config import CLASSES


class WeatherModel(nn.Module):
    """EfficientNet-B3 + 自定义分类头。结构与训练脚本完全一致。"""

    def __init__(self, num_classes: int = len(CLASSES), pretrained: bool = False):
        super().__init__()
        weights = models.EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.efficientnet_b3(weights=weights)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)


def build_model(num_classes: int = len(CLASSES), pretrained: bool = False,
                device: str | torch.device = "cpu") -> WeatherModel:
    return WeatherModel(num_classes=num_classes, pretrained=pretrained).to(device)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu"):
    """加载权重，兼容两种格式：
    1. 新格式 dict: {'model_state_dict', 'classes', 'class_to_idx', ...}
    2. 旧格式：纯 state_dict（当前 results/model_best.pth）
    返回 (model, meta)，meta 至少含 classes / class_to_idx。
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
        meta = dict(ckpt)
    else:
        state_dict = ckpt
        meta = {}

    classes = meta.get("classes", CLASSES)
    class_to_idx = meta.get("class_to_idx", {c: i for i, c in enumerate(classes)})
    model = build_model(num_classes=len(classes), pretrained=False, device=device)
    model.load_state_dict(state_dict)
    model.eval()
    meta["classes"] = list(classes)
    meta["class_to_idx"] = class_to_idx
    return model, meta
