from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import torch
from PIL import Image

from wastewatch.vision import build_eval_transform


@dataclass
class Prediction:
    """Single-image prediction result.

    English: class_id is an integer index.
    日本語: class_id は整数のクラスIDです。
    """

    class_id: int
    class_name: str
    confidence: float


def build_infer_transform(image_size: int):
    """Inference transform.

    English: Deterministic transform for monitoring.
    日本語: モニタリング用途のため、決定的な変換にします。
    """
    return build_eval_transform(image_size)


@torch.inference_mode()
def predict_image(
    model: torch.nn.Module,
    image_path: str | Path,
    class_names: Tuple[str, ...],
    image_size: int,
    device: torch.device,
) -> Prediction:
    """Predict a single image.

    English: Returns the top-1 prediction.
    日本語: top-1 予測結果を返します。
    """

    img = Image.open(image_path).convert("RGB")
    tf = build_infer_transform(image_size)
    x = tf(img).unsqueeze(0).to(device)

    out = model(x)
    logits = out.logits if hasattr(out, "logits") else out
    probs = torch.softmax(logits, dim=-1).squeeze(0)
    conf, idx = torch.max(probs, dim=-1)

    idx_i = int(idx.item())
    return Prediction(
        class_id=idx_i,
        class_name=class_names[idx_i] if idx_i < len(class_names) else str(idx_i),
        confidence=float(conf.item()),
    )
