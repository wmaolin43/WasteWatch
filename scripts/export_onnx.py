from __future__ import annotations

import argparse
from pathlib import Path

import torch

from wastewatch.config import load_config
from wastewatch.data.dataset import load_imagefolder_splits
from wastewatch.models.factory import create_classifier, load_checkpoint


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export checkpoint to ONNX")
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out", type=str, default="checkpoints/model.onnx")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    device = torch.device("cpu")  # ONNX export is usually done on CPU
    bundle = load_imagefolder_splits(cfg.data.root_dir, image_size=cfg.data.image_size)

    model = create_classifier(cfg.model.backbone, num_classes=len(bundle.class_names), dropout=cfg.model.dropout)
    load_checkpoint(model, args.ckpt, map_location=device)
    model.to(device)
    model.eval()

    dummy = torch.randn(1, 3, cfg.data.image_size, cfg.data.image_size, device=device)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )

    print(f"Exported ONNX to: {out_path}")


if __name__ == "__main__":
    main()
