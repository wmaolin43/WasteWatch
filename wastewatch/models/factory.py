from __future__ import annotations

from dataclasses import asdict
from typing import Tuple

import timm
import torch
import torch.nn as nn

from .classifier import WasteClassifier


def create_classifier(backbone_name: str, num_classes: int, dropout: float = 0.0) -> WasteClassifier:
    """Create a classifier using a timm backbone.

    English:
        We create the backbone with `num_classes=0` to get a feature extractor.
    日本語:
        特徴抽出器として使うため、`num_classes=0` で backbone を生成します。
    """

    backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0, global_pool="")

    # English: timm models usually expose `num_features`.
    # 日本語: timm モデルは通常 `num_features` を持ちます。
    feat_dim = getattr(backbone, "num_features", None)
    if feat_dim is None:
        raise ValueError(f"Backbone {backbone_name} does not expose num_features; please choose another.")

    return WasteClassifier(backbone=backbone, feat_dim=int(feat_dim), num_classes=int(num_classes), dropout=float(dropout))


def load_checkpoint(model: nn.Module, ckpt_path: str, map_location: str | torch.device = "cpu") -> nn.Module:
    """Load model weights.

    English: Expects a dict with key 'state_dict' or raw state dict.
    日本語: 'state_dict' を含む dict か、生の state dict を想定します。
    """

    payload = torch.load(ckpt_path, map_location=map_location)
    state = payload.get("state_dict", payload)
    model.load_state_dict(state, strict=True)
    return model
