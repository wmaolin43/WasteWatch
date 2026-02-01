from __future__ import annotations

import argparse
from pathlib import Path

import torch

from wastewatch.config import load_config
from wastewatch.data.dataset import load_imagefolder_splits
from wastewatch.infer import predict_image
from wastewatch.models.factory import create_classifier, load_checkpoint


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Predict a single image")
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--image", type=str, required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_imagefolder_splits(cfg.data.root_dir, image_size=cfg.data.image_size)

    model = create_classifier(cfg.model.backbone, num_classes=len(bundle.class_names), dropout=cfg.model.dropout)
    load_checkpoint(model, args.ckpt, map_location=device)
    model.to(device)

    pred = predict_image(
        model=model,
        image_path=args.image,
        class_names=bundle.class_names,
        image_size=cfg.data.image_size,
        device=device,
    )
    print({"class": pred.class_name, "confidence": pred.confidence})


if __name__ == "__main__":
    main()
