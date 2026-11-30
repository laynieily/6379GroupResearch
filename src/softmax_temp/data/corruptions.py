"""Distribution-shift test sets for image data.

Two sources:

1. `CorruptedDataset`: CIFAR-10-C-*style* corruptions generated in code (no
   download), severities 1-5. These are our own implementations with parameters
   modelled on Hendrycks & Dietterich's CIFAR-10-C; they are NOT bit-identical to
   the official files, so report them as "CIFAR-10-C-style (generated)".
2. `Cifar10CDataset`: reads the official CIFAR-10-C .npy files if you have
   downloaded them (set `data.shift.cifar10c_root`). Layout: <corruption>.npy with
   shape (50000, 32, 32, 3) uint8 (5 severities stacked in blocks of 10000) and
   labels.npy. Untested against the real files from this workspace (no network).

All corruptions act on [0, 1] float tensors BEFORE normalisation. Noise is seeded
per image index, so every run sees exactly the same shifted test set.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset

# parameter per severity 1..5
CORRUPTIONS: dict[str, list[float]] = {
    "gaussian_noise": [0.04, 0.06, 0.08, 0.09, 0.10],  # noise std
    "gaussian_blur": [0.4, 0.6, 0.7, 0.8, 1.0],        # blur sigma (pixels)
    "contrast": [0.75, 0.5, 0.4, 0.3, 0.15],           # contrast factor (lower = flatter)
    "brightness": [0.05, 0.1, 0.15, 0.2, 0.3],         # additive brightness
    "pixelate": [0.95, 0.9, 0.85, 0.75, 0.65],         # down-sampling ratio
}
DEFAULT_CORRUPTIONS = list(CORRUPTIONS)


def apply_corruption(
    x: torch.Tensor, name: str, severity: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Apply one corruption to a (C, H, W) float tensor in [0, 1]."""
    if name not in CORRUPTIONS:
        raise ValueError(f"unknown corruption '{name}' (choose from {list(CORRUPTIONS)})")
    if not 1 <= severity <= 5:
        raise ValueError(f"severity must be in 1..5, got {severity}")
    c = CORRUPTIONS[name][severity - 1]

    if name == "gaussian_noise":
        out = x + torch.randn(x.shape, generator=generator) * c
    elif name == "gaussian_blur":
        k = int(2 * math.ceil(3 * c) + 1)
        out = TF.gaussian_blur(x, [k, k], [c, c])
    elif name == "contrast":
        mean = x.mean(dim=(-2, -1), keepdim=True)
        out = (x - mean) * c + mean
    elif name == "brightness":
        out = x + c
    else:  # pixelate
        size = max(1, int(round(x.shape[-1] * c)))
        small = F.interpolate(x[None], size=(size, size), mode="area")
        out = F.interpolate(small, size=x.shape[-2:], mode="nearest")[0]
    return out.clamp(0.0, 1.0)


class CorruptedDataset(Dataset):
    """Wraps a dataset that returns ([0,1] image tensor, label) with a corruption."""

    def __init__(self, base: Dataset, name: str, severity: int, normalize=None):
        self.base, self.name, self.severity, self.normalize = base, name, severity, normalize

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int):
        x, y = self.base[i]
        gen = None
        if self.name == "gaussian_noise":
            gen = torch.Generator().manual_seed(1_000_003 * self.severity + i)
        x = apply_corruption(x, self.name, self.severity, gen)
        return (self.normalize(x) if self.normalize is not None else x), y


class Cifar10CDataset(Dataset):
    """Official CIFAR-10-C files (see module docstring)."""

    def __init__(self, root: str | Path, corruption: str, severity: int, normalize=None):
        root = Path(root)
        images = np.load(root / f"{corruption}.npy", mmap_mode="r")
        labels = np.load(root / "labels.npy")
        lo, hi = (severity - 1) * 10_000, severity * 10_000
        self.images, self.labels, self.normalize = images[lo:hi], labels[lo:hi], normalize

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        x = torch.from_numpy(np.array(self.images[i])).permute(2, 0, 1).float() / 255.0
        return (self.normalize(x) if self.normalize is not None else x), int(self.labels[i])
