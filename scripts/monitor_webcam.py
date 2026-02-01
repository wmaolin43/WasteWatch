from __future__ import annotations

import argparse

import torch

from wastewatch.config import load_config
from wastewatch.data.dataset import load_imagefolder_splits
from wastewatch.models.factory import create_classifier, load_checkpoint
from wastewatch.monitor.webcam import MonitorSettings, run_webcam_monitor


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run webcam monitoring")
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--ckpt", type=str, required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_imagefolder_splits(cfg.data.root_dir, image_size=cfg.data.image_size)

    model = create_classifier(cfg.model.backbone, num_classes=len(bundle.class_names), dropout=cfg.model.dropout)
    load_checkpoint(model, args.ckpt, map_location=device)
    model.to(device)

    settings = MonitorSettings(
        camera_index=cfg.monitor.camera_index,
        every_n_frames=cfg.monitor.every_n_frames,
        confidence_threshold=cfg.monitor.confidence_threshold,
        save_csv=cfg.monitor.save_csv,
        csv_path=cfg.monitor.csv_path,
    )

    run_webcam_monitor(
        model=model,
        class_names=bundle.class_names,
        image_size=cfg.data.image_size,
        device=device,
        settings=settings,
    )


if __name__ == "__main__":
    main()
