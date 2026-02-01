from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch


def set_global_seed(seed: int) -> None:
    """Set random seed for reproducibility.

    English: Sets Python / NumPy / PyTorch RNG seeds.
    日本語: Python / NumPy / PyTorch の乱数シードを揃えます。
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str | Path) -> Path:
    """Create directory if it doesn't exist.

    English: Returns the normalized Path.
    日本語: ディレクトリが無ければ作成し、Path を返します。
    """

    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


@torch.inference_mode()
def topk_from_logits(logits: torch.Tensor, k: int = 5) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute top-k predictions.

    English: logits shape = [B, C]. Returns (probs, indices).
    日本語: logits の形は [B, C]。 (確率, クラスID) を返します。
    """

    probs = torch.softmax(logits, dim=-1)
    return torch.topk(probs, k=min(k, probs.shape[-1]), dim=-1)


def dump_run_metadata(path: str | Path, payload: Dict[str, Any]) -> None:
    """Save a dict as a readable text file.

    English: Writes a simple key-value list to keep dependencies minimal.
    日本語: 依存を増やさないため、key-value 形式で保存します。
    """

    p = Path(path)
    ensure_dir(p.parent)
    lines = [f"{k}: {v}" for k, v in payload.items()]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
