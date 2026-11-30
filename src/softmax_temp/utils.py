from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def git_hash() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except Exception:
        return None


def make_run_id(
    temperature: float, seed: int, lr_mode: str, lr: float, loss: str = "ce", tau: float | None = None
) -> str:
    """Unique, human-readable run folder name. LogitNorm runs are tagged by tau, not T."""
    head = f"T{temperature:g}" if loss == "ce" else f"LN{tau:g}"
    return f"{head}_s{seed}_{lr_mode}_lr{lr:g}"


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
