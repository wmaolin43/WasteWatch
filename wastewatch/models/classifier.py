from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn


@dataclass
class ClassifierOutput:
    """Model output container.

    English: logits are raw (unnormalized) scores.
    日本語: logits は softmax 前のスコアです。
    """

    logits: torch.Tensor


class WasteClassifier(nn.Module):
    """A thin wrapper around a backbone + classification head.

    English:
        - backbone: feature extractor (CNN/Transformer) from timm
        - head: linear layer to num_classes
    日本語:
        - backbone: timm の特徴抽出器 (CNN/Transformer)
        - head: num_classes への線形層
    """

    def __init__(self, backbone: nn.Module, feat_dim: int, num_classes: int, dropout: float = 0.0):
        super().__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(p=float(dropout))
        self.head = nn.Linear(feat_dim, num_classes)

    def forward(self, x: torch.Tensor) -> ClassifierOutput:
        # English: Many timm models support forward_features().
        # 日本語: 多くの timm モデルは forward_features() を持ちます。
        if hasattr(self.backbone, "forward_features"):
            feats = self.backbone.forward_features(x)
        else:
            feats = self.backbone(x)

        # English: Normalize feature shapes to [B, D].
        # 日本語: 特徴量の形を [B, D] に統一します。
        if feats.ndim == 4:
            feats = feats.mean(dim=(-2, -1))  # Global average pooling
        elif feats.ndim == 3:
            feats = feats.mean(dim=1)  # Token average (ViT-like)

        feats = self.dropout(feats)
        logits = self.head(feats)
        return ClassifierOutput(logits=logits)
