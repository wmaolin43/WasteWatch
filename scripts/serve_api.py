from __future__ import annotations

import argparse

import torch
import uvicorn

from wastewatch.api.app import create_app
from wastewatch.config import load_config
from wastewatch.data.dataset import load_imagefolder_splits
from wastewatch.models.factory import create_classifier, load_checkpoint


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Serve FastAPI for WasteWatch")
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--host", type=str, default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_imagefolder_splits(cfg.data.root_dir, image_size=cfg.data.image_size)

    model = create_classifier(cfg.model.backbone, num_classes=len(bundle.class_names), dropout=cfg.model.dropout)
    load_checkpoint(model, args.ckpt, map_location=device)
    model.to(device)
    model.eval()

    app = create_app(model=model, class_names=bundle.class_names, image_size=cfg.data.image_size, device=device)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
