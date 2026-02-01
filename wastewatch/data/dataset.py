from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset

from wastewatch.vision import build_eval_transform, build_train_transform


_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class SimpleImageFolder(Dataset):
    """A minimal ImageFolder-style dataset (no torchvision dependency).

    English:
      - Scans `root/<class_name>/*` for images.
      - Class indices are assigned in alphabetical order (stable & reproducible).
    日本語:
      - `root/<class_name>/*` を走査して画像を集めます。
      - クラスIDはアルファベット順（再現性のため）に割り当てます。
    """

    def __init__(self, root: str | Path, transform: Callable[[Image.Image], torch.Tensor]):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.root}")

        self.transform = transform
        self.classes = sorted([p.name for p in self.root.iterdir() if p.is_dir()])
        if not self.classes:
            raise RuntimeError(f"No class folders found under: {self.root}")

        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.samples: List[Tuple[Path, int]] = []

        for c in self.classes:
            cls_dir = self.root / c
            for p in cls_dir.rglob("*"):
                if p.is_file() and p.suffix.lower() in _IMG_EXTS:
                    self.samples.append((p, self.class_to_idx[c]))

        if not self.samples:
            raise RuntimeError(f"No images found under: {self.root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, y = self.samples[idx]
        img = Image.open(path).convert("RGB")
        x = self.transform(img)
        return x, y


@dataclass
class DataBundle:
    """A small container for datasets and class names.

    English: Wraps train/val/test datasets and class labels.
    日本語: train/val/test データセットとクラス名をまとめます。
    """

    train_set: Dataset
    val_set: Dataset
    test_set: Dataset
    class_names: Tuple[str, ...]


def load_imagefolder_splits(root_dir: str | Path, image_size: int) -> DataBundle:
    """Load data from ImageFolder-style directories.

    English:
        Expected layout:
            data/
              train/<class_name>/*.jpg
              val/<class_name>/*.jpg
              test/<class_name>/*.jpg
    日本語:
        想定ディレクトリ:
            data/
              train/<class_name>/*.jpg
              val/<class_name>/*.jpg
              test/<class_name>/*.jpg
    """

    root = Path(root_dir)

    train_dir = root / "train"
    val_dir = root / "val"
    test_dir = root / "test"

    train_tf = build_train_transform(image_size)
    eval_tf = build_eval_transform(image_size)

    train_set = SimpleImageFolder(train_dir, transform=train_tf)
    val_set = SimpleImageFolder(val_dir, transform=eval_tf)
    test_set = SimpleImageFolder(test_dir, transform=eval_tf)

    # English: Keep the class order consistent with train split.
    # 日本語: train のクラス順を基準にします。
    class_names = tuple(train_set.classes)

    return DataBundle(train_set=train_set, val_set=val_set, test_set=test_set, class_names=class_names)
