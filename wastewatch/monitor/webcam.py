from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch


@dataclass
class MonitorSettings:
    """Runtime settings for webcam monitoring.

    English: every_n_frames trades accuracy for speed.
    日本語: every_n_frames は速度と精度のトレードオフです。
    """

    camera_index: int = 0
    every_n_frames: int = 5
    confidence_threshold: float = 0.5
    save_csv: bool = True
    csv_path: str = "runs/monitor_log.csv"


def _ensure_parent(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)


def _frame_to_tensor(frame_bgr: np.ndarray, image_size: int, device: torch.device) -> torch.Tensor:
    """Convert OpenCV BGR frame to normalized tensor.

    English: We do basic resize + center crop for stable behavior.
    日本語: 安定動作のため、リサイズ＋センタークロップを行います。
    """

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w = frame_rgb.shape[:2]

    # Resize keeping aspect ratio
    scale = (image_size * 1.15) / min(h, w)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    resized = cv2.resize(frame_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Center crop
    start_x = (new_w - image_size) // 2
    start_y = (new_h - image_size) // 2
    crop = resized[start_y : start_y + image_size, start_x : start_x + image_size]

    x = crop.astype(np.float32) / 255.0
    x = (x - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    x = np.transpose(x, (2, 0, 1))  # HWC -> CHW
    t = torch.from_numpy(x).unsqueeze(0).to(device)
    return t


@torch.inference_mode()
def run_webcam_monitor(
    model: torch.nn.Module,
    class_names: Tuple[str, ...],
    image_size: int,
    device: torch.device,
    settings: MonitorSettings,
) -> None:
    """Run real-time webcam monitoring.

    English: Press 'q' to quit.
    日本語: 'q' キーで終了します。
    """

    cap = cv2.VideoCapture(settings.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index={settings.camera_index}")

    log_writer = None
    csv_file = None
    if settings.save_csv:
        csv_path = Path(settings.csv_path)
        _ensure_parent(csv_path)
        csv_file = open(csv_path, "a", newline="", encoding="utf-8")
        log_writer = csv.writer(csv_file)
        if csv_path.stat().st_size == 0:
            log_writer.writerow(["timestamp", "class", "confidence"])

    frame_idx = 0
    last_pred = ("N/A", 0.0)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % max(1, settings.every_n_frames) == 0:
                x = _frame_to_tensor(frame, image_size=image_size, device=device)
                out = model(x)
                probs = torch.softmax(out.logits, dim=-1).squeeze(0)
                conf, idx = torch.max(probs, dim=-1)
                conf_f = float(conf.item())
                cls = class_names[int(idx.item())] if int(idx.item()) < len(class_names) else str(int(idx.item()))

                if conf_f >= settings.confidence_threshold:
                    last_pred = (cls, conf_f)
                    if log_writer is not None:
                        log_writer.writerow([time.time(), cls, conf_f])

            cls, conf_f = last_pred
            cv2.putText(
                frame,
                f"{cls} ({conf_f:.2f})",
                (12, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("WasteWatch Monitor", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            frame_idx += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if csv_file is not None:
            csv_file.close()
