from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from wastewatch.config import load_config
from wastewatch.data.dataset import load_imagefolder_splits
from wastewatch.engine.eval import evaluate
from wastewatch.models.factory import create_classifier, load_checkpoint


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a WasteWatch checkpoint")
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--ckpt", type=str, required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_imagefolder_splits(cfg.data.root_dir, image_size=cfg.data.image_size)

    test_loader = DataLoader(
        bundle.test_set,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = create_classifier(cfg.model.backbone, num_classes=len(bundle.class_names), dropout=cfg.model.dropout)
    load_checkpoint(model, args.ckpt, map_location=device)
    model.to(device)

    metrics = evaluate(model, test_loader, device=device)
    print(metrics)


if __name__ == "__main__":
    main()
