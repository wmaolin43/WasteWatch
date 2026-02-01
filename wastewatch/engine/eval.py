from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


@torch.inference_mode()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    """Evaluate the model.

    English: Computes top-1 accuracy.
    日本語: top-1 精度を計算します。
    """

    model.eval()
    total = 0
    correct = 0
    for images, labels in tqdm(loader, desc="test", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        out = model(images)
        preds = torch.argmax(out.logits, dim=-1)
        correct += int((preds == labels).sum().item())
        total += int(labels.numel())

    acc = correct / max(1, total)
    return {"top1_acc": acc, "n_samples": float(total)}
