from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from wastewatch.engine.utils import ensure_dir, topk_from_logits


def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Compute top-1 accuracy.

    English: Returns accuracy in [0, 1].
    日本語: [0, 1] の精度を返します。
    """

    preds = torch.argmax(logits, dim=-1)
    correct = (preds == targets).float().sum().item()
    return correct / max(1, targets.numel())


def run_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.cuda.amp.GradScaler | None,
    device: torch.device,
    train_mode: bool,
) -> Tuple[float, float]:
    """Train or evaluate for one epoch.

    English: If optimizer is None, runs evaluation.
    日本語: optimizer が None の場合は評価のみ行います。
    """

    model.train(train_mode)
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0

    pbar = tqdm(loader, desc="train" if train_mode else "eval", leave=False)
    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.set_grad_enabled(train_mode):
            with torch.cuda.amp.autocast(enabled=(scaler is not None)):
                out = model(images)
                loss = criterion(out.logits, labels)

            if train_mode:
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        acc = accuracy_from_logits(out.logits.detach(), labels)
        total_loss += float(loss.detach().cpu().item())
        total_acc += float(acc)
        n_batches += 1
        pbar.set_postfix(loss=total_loss / n_batches, acc=total_acc / n_batches)

    return total_loss / max(1, n_batches), total_acc / max(1, n_batches)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
    weight_decay: float,
    amp: bool,
    save_dir: str | Path,
    device: torch.device,
) -> Path:
    """Train the model and save the best checkpoint.

    English: Selection criterion = highest validation accuracy.
    日本語: 最良モデルは validation accuracy の最大で選びます。
    """

    save_dir = ensure_dir(save_dir)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=amp and device.type == "cuda")

    best_acc = -1.0
    best_path = save_dir / "best.pt"

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler if scaler.is_enabled() else None,
            device=device,
            train_mode=True,
        )
        val_loss, val_acc = run_one_epoch(
            model=model,
            loader=val_loader,
            optimizer=None,
            scaler=None,
            device=device,
            train_mode=False,
        )

        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"state_dict": model.state_dict(), "val_acc": best_acc, "epoch": epoch}, best_path)

    return best_path
