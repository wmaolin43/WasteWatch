from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np
import torch
from PIL import Image

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    """Convert PIL RGB image to float tensor [C,H,W] in [0,1].

    English: Avoid torchvision dependency for better portability.
    日本語: torchvision に依存しない実装（環境差のエラー回避）です。
    """
    arr = np.asarray(img, dtype=np.float32) / 255.0  # [H,W,C]
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB image array [H,W,3], got {arr.shape}")
    t = torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # [C,H,W]
    return t


def normalize(t: torch.Tensor, mean: Tuple[float, float, float] = _MEAN, std: Tuple[float, float, float] = _STD) -> torch.Tensor:
    """Normalize a [C,H,W] tensor."""
    m = torch.tensor(mean, dtype=t.dtype, device=t.device).view(3, 1, 1)
    s = torch.tensor(std, dtype=t.dtype, device=t.device).view(3, 1, 1)
    return (t - m) / s


def resize_shorter(img: Image.Image, shorter: int) -> Image.Image:
    """Resize keeping aspect ratio so that shorter side == shorter."""
    w, h = img.size
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image size: {img.size}")
    if w < h:
        new_w = shorter
        new_h = int(round(h * (shorter / w)))
    else:
        new_h = shorter
        new_w = int(round(w * (shorter / h)))
    return img.resize((new_w, new_h), Image.BILINEAR)


def center_crop(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    if w < size or h < size:
        # English: If image is smaller, upscale the shorter side first.
        # 日本語: 小さい場合は先にリサイズしてからクロップします。
        img = resize_shorter(img, size)
        w, h = img.size
    left = int(round((w - size) / 2))
    top = int(round((h - size) / 2))
    return img.crop((left, top, left + size, top + size))


def random_crop(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    if w < size or h < size:
        img = resize_shorter(img, size)
        w, h = img.size
    left = random.randint(0, max(0, w - size))
    top = random.randint(0, max(0, h - size))
    return img.crop((left, top, left + size, top + size))


def horizontal_flip(img: Image.Image, p: float = 0.5) -> Image.Image:
    if random.random() < p:
        return img.transpose(Image.FLIP_LEFT_RIGHT)
    return img


def build_train_transform(image_size: int) -> Callable[[Image.Image], torch.Tensor]:
    """Train transform.

    English: Light augmentations for small/medium datasets.
    日本語: 小〜中規模データ向けの軽量オーグメンテーションです。
    """

    def _tf(img: Image.Image) -> torch.Tensor:
        # Randomly choose a slightly larger resize, then random crop.
        target_shorter = int(round(image_size * random.uniform(1.00, 1.35)))
        x = resize_shorter(img, target_shorter)
        x = random_crop(x, image_size)
        x = horizontal_flip(x, p=0.5)
        t = pil_to_tensor(x)
        t = normalize(t)
        return t

    return _tf


def build_eval_transform(image_size: int) -> Callable[[Image.Image], torch.Tensor]:
    """Evaluation / inference transform."""

    def _tf(img: Image.Image) -> torch.Tensor:
        x = resize_shorter(img, int(round(image_size * 1.15)))
        x = center_crop(x, image_size)
        t = pil_to_tensor(x)
        t = normalize(t)
        return t

    return _tf
