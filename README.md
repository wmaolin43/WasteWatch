# WasteWatch: Real-Time Waste Classification & Monitoring (with Web UI)

An interview-ready repository for **waste (garbage) image classification** and **real-time monitoring**.

- **Task**: single-image classification (e.g., paper / plastic / metal / glass / cardboard / other)
- **Demo**: **Web UI (browser)** + REST API (FastAPI) + optional OpenCV webcam monitor
- **Model**: modern pretrained backbones via `timm` (default: **EfficientNetV2-S**) + lightweight classification head

> Goal: clean engineering + reproducible ML pipeline + easy-to-run demo.

---

## Table of Contents

- [Project Highlights](#project-highlights)
- [Background](#background)
- [Method](#method)
- [Inputs & Outputs](#inputs--outputs)
- [Repository Structure](#repository-structure)
- [Dataset Format](#dataset-format)
- [Quick Start (Recommended Demo Flow)](#quick-start-recommended-demo-flow)
- [Training](#training)
- [Evaluation](#evaluation)
- [Inference](#inference)
- [Webcam Monitoring (OpenCV)](#webcam-monitoring-opencv)
- [Web UI + REST API](#web-ui--rest-api)
- [Export (ONNX)](#export-onnx)
- [Configuration](#configuration)
- [Reproducibility](#reproducibility)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## Project Highlights

- **One-command Web demo**: start a server and open a browser UI (upload image + webcam).
- **Modern backbone, easy swap**: EfficientNetV2 / ConvNeXt / MobileNet / ViT / Swin via `timm`.
- **No torchvision dependency**: PIL + NumPy + PyTorch transforms for fewer environment issues.
- **Reproducible pipeline**: train → eval → export (ONNX) → deploy/demo.
- **Clean structure**: `wastewatch/` as a real Python package + `scripts/` as entry points.

---

## Background

Smart waste sorting/monitoring typically needs:

1. **Accurate classification** under changing illumination and viewpoints.
2. **Real-time inference** for cameras in bins / kiosks.
3. **Deployment-friendly artifacts** (checkpoints, ONNX) and clear I/O contracts.

This repository focuses on the **core ML pipeline** and provides a practical **monitoring demo**.

---

## Method

### Model

We use a **pretrained image encoder** from `timm` as the backbone and attach a lightweight head:

- Backbone (feature extractor): CNN or Transformer (EfficientNetV2 / ConvNeXt / MobileNet / ViT / Swin ...)
- Head: dropout + linear classifier

**Why transfer learning?**

- Strong baseline on small/medium datasets
- Fast convergence and better generalization
- Backbone can be swapped without rewriting training logic

### Training recipe (default)

- Loss: cross-entropy
- Optimizer: AdamW
- Scheduler: cosine decay
- Mixed precision: AMP (if CUDA available)
- Augmentation (lightweight, implemented without torchvision):
  - random resize (shorter side scale) → random crop → horizontal flip
- Normalization: ImageNet mean/std

---

## Inputs & Outputs

### Core inference I/O

| Component | Input | Output |
|---|---|---|
| CLI predict (`scripts/predict.py`) | image path (`.jpg/.png/...`) | top-1 class + confidence (and optional top-k) |
| REST API `/predict` | multipart file upload | JSON: `{label, confidence, topk: [...]}` |
| Web UI `/` | upload or webcam frames | live prediction + history list |

### Monitoring logs

- OpenCV monitor saves CSV: `runs/monitor_log.csv` (timestamp, source, label, confidence)
- Web UI keeps a **recent in-memory history** and can export as CSV via `/history.csv`

---

## Repository Structure

```
.
├── configs/
│   └── default.yaml
├── scripts/
│   ├── train.py
│   ├── eval.py
│   ├── predict.py
│   ├── monitor_webcam.py
│   ├── export_onnx.py
│   └── serve_api.py
├── wastewatch/
│   ├── api/            # FastAPI app (UI + REST)
│   ├── data/           # dataset + loaders (ImageFolder-like, no torchvision)
│   ├── engine/         # training/eval loops
│   ├── models/         # backbone factory + classifier head
│   ├── monitor/        # OpenCV monitor utilities
│   ├── infer.py        # inference helper
│   └── vision.py       # transforms (PIL/NumPy/PyTorch)
└── tests/
    └── test_imports.py
```

---

## Dataset Format

Create `data/` like this:

```
data/
  train/
    cardboard/ ...
    glass/ ...
  val/
    cardboard/ ...
    glass/ ...
  test/
    cardboard/ ...
    glass/ ...
```

Tips:

- Keep class folder names stable (they become labels).
- Ensure train/val/test are disjoint.
- Start with **224×224** input size; increase if your objects are small.

---

## Quick Start (Recommended Demo Flow)

### 1) Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### 2) Train a baseline model

```bash
python scripts/train.py --config configs/default.yaml
```

Artifacts:

- `checkpoints/best.pt` (best validation checkpoint)
- `checkpoints/last.pt` (latest checkpoint)
- `checkpoints/run.txt` (run metadata)

### 3) Start Web UI (best for interviews)

```bash
python scripts/serve_api.py --ckpt checkpoints/best.pt --host 0.0.0.0 --port 8000
```

Open:

- `http://localhost:8000/`  (Web UI: upload + webcam)
- `http://localhost:8000/docs` (API docs)

---

## Training

Override fields via CLI:

```bash
python scripts/train.py   --data_root data   --backbone tf_efficientnetv2_s.in21k   --epochs 20   --batch_size 32   --image_size 224
```

Suggested backbones (examples):

| Category | timm backbone name (example) | When to use |
|---|---|---|
| EfficientNetV2 | `tf_efficientnetv2_s.in21k` | strong baseline, small datasets |
| ConvNeXt | `convnext_tiny.fb_in22k` | robust CNN baseline |
| Mobile | `mobilenetv3_large_100` | low-latency edge demo |
| ViT/Swin | `vit_base_patch16_224.augreg_in21k` / `swin_tiny_patch4_window7_224.ms_in22k` | higher accuracy, more compute |

---

## Evaluation

```bash
python scripts/eval.py --ckpt checkpoints/best.pt
```

Output example:

```text
{'top1_acc': 0.91, 'n_samples': 500.0}
```

---

## Inference

Single image:

```bash
python scripts/predict.py --ckpt checkpoints/best.pt --image demo.jpg
```

---

## Webcam Monitoring (OpenCV)

```bash
python scripts/monitor_webcam.py --ckpt checkpoints/best.pt
```

- Press **q** to exit.
- Logs saved to `runs/monitor_log.csv` by default.

---

## Web UI + REST API

Start server:

```bash
python scripts/serve_api.py --ckpt checkpoints/best.pt --host 0.0.0.0 --port 8000
```

### Endpoints

Health:

```bash
curl http://localhost:8000/health
```

Predict (image upload):

```bash
curl -X POST "http://localhost:8000/predict" -F "file=@demo.jpg"
```

Predict (webcam frame upload):

```bash
curl -X POST "http://localhost:8000/predict_frame" -F "file=@frame.jpg"
```

Recent history (JSON):

```bash
curl "http://localhost:8000/history?limit=20"
```

Download history (CSV):

```bash
curl -L "http://localhost:8000/history.csv" -o history.csv
```

---

## Export (ONNX)

```bash
python scripts/export_onnx.py --ckpt checkpoints/best.pt --out checkpoints/model.onnx
```

---

## Configuration

Edit: `configs/default.yaml`

Key parameters:

- `data.image_size`: input resolution
- `data.batch_size`: batch size
- `model.backbone`: timm backbone name
- `train.epochs`, `train.lr`: training schedule
- `monitor.every_n_frames`: inference frequency for webcam

---

## Reproducibility

- Seed controlled by `seed` in config.
- We save `checkpoints/run.txt` metadata after training.

---

## Troubleshooting

- **Camera permission blocked**: use `http://localhost:8000/` (not file://) and allow camera access.
- **OpenCV camera not found**: try another camera index (`--camera_index 1`).
- **CUDA mismatch**: install the correct PyTorch build for your CUDA.
- **Small dataset**: start with a smaller backbone (e.g., MobileNet) and fewer epochs.

---

## License

MIT
