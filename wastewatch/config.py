from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class DataConfig:
    """Dataset configuration.

    English: Controls how images are loaded.
    日本語: 画像データの読み込み設定を管理します。
    """

    root_dir: str = "data"
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 4


@dataclass
class ModelConfig:
    """Model configuration.

    English: backbone is a `timm` model name.
    日本語: backbone は `timm` のモデル名です。
    """

    backbone: str = "tf_efficientnetv2_s.in21k"
    num_classes: int = 6
    dropout: float = 0.2


@dataclass
class TrainConfig:
    """Training configuration.

    English: Typical optimizer and logging options.
    日本語: 最適化とログの基本設定です。
    """

    epochs: int = 15
    lr: float = 3e-4
    weight_decay: float = 1e-2
    amp: bool = True
    log_every: int = 20
    save_dir: str = "checkpoints"


@dataclass
class MonitorConfig:
    """Webcam monitoring configuration.

    English: Controls runtime inference frequency and logging.
    日本語: 推論頻度やログ保存を制御します。
    """

    camera_index: int = 0
    every_n_frames: int = 5
    confidence_threshold: float = 0.5
    save_csv: bool = True
    csv_path: str = "runs/monitor_log.csv"


@dataclass
class AppConfig:
    """Top-level configuration.

    English: This mirrors `configs/default.yaml`.
    日本語: `configs/default.yaml` と同じ構造です。
    """

    seed: int = 42
    data: DataConfig = dataclasses.field(default_factory=DataConfig)
    model: ModelConfig = dataclasses.field(default_factory=ModelConfig)
    train: TrainConfig = dataclasses.field(default_factory=TrainConfig)
    monitor: MonitorConfig = dataclasses.field(default_factory=MonitorConfig)


def load_config(path: str | Path) -> AppConfig:
    """Load YAML config file.

    English: Returns a validated dataclass config.
    日本語: YAML を読み込み、dataclass 設定として返します。
    """

    with open(path, "r", encoding="utf-8") as f:
        raw: Dict[str, Any] = yaml.safe_load(f)

    cfg = AppConfig(
        seed=int(raw.get("seed", 42)),
        data=DataConfig(**raw.get("data", {})),
        model=ModelConfig(**raw.get("model", {})),
        train=TrainConfig(**raw.get("train", {})),
        monitor=MonitorConfig(**raw.get("monitor", {})),
    )
    return cfg
