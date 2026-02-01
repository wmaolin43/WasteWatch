from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from wastewatch.config import load_config
from wastewatch.data.dataset import load_imagefolder_splits
from wastewatch.engine.train import fit
from wastewatch.engine.utils import ensure_dir, set_global_seed, dump_run_metadata
from wastewatch.models.factory import create_classifier


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train WasteWatch classifier")
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--data_root", type=str, default=None, help="Override data.root_dir")
    p.add_argument("--backbone", type=str, default=None, help="Override model.backbone")
    p.add_argument("--epochs", type=int, default=None, help="Override train.epochs")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.data_root:
        cfg.data.root_dir = args.data_root
    if args.backbone:
        cfg.model.backbone = args.backbone
    if args.epochs is not None:
        cfg.train.epochs = args.epochs

    set_global_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_imagefolder_splits(cfg.data.root_dir, image_size=cfg.data.image_size)

    train_loader = DataLoader(
        bundle.train_set,
        batch_size=cfg.data.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        bundle.val_set,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = create_classifier(cfg.model.backbone, num_classes=len(bundle.class_names), dropout=cfg.model.dropout)
    model.to(device)

    ckpt_path = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=cfg.train.epochs,
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
        amp=cfg.train.amp,
        save_dir=cfg.train.save_dir,
        device=device,
    )

    # Save metadata for reproducibility
    meta_path = Path(cfg.train.save_dir) / "run.txt"
    dump_run_metadata(
        meta_path,
        {
            "config": args.config,
            "data_root": cfg.data.root_dir,
            "backbone": cfg.model.backbone,
            "num_classes": len(bundle.class_names),
            "best_checkpoint": str(ckpt_path),
        },
    )

    print(f"Saved best checkpoint to: {ckpt_path}")


if __name__ == "__main__":
    main()
