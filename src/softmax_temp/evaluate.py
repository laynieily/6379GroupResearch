"""Evaluation helpers: accuracy / NLL / ECE during training, and logit collection.

During training we report NLL and ECE at two temperatures:
  *_trainT : the temperature the model was trained with
  *_T1     : the raw logits (T = 1)
Accuracy is invariant to temperature (argmax does not change).

The richer confidence-quality analysis (failure prediction, risk-coverage,
shift detection, post-hoc temperature scaling) is NOT computed here: training
saves per-example logits (`logits.npz`) and `softmax_temp.analysis` computes
everything from those afterwards, so new metrics never require retraining.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def ece(probs: torch.Tensor, targets: torch.Tensor, n_bins: int = 15) -> float:
    """Expected calibration error with equal-width confidence bins."""
    conf, pred = probs.max(dim=1)
    correct = pred.eq(targets).float()
    edges = torch.linspace(0, 1, n_bins + 1)
    total = torch.zeros(())
    n = targets.numel()
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            total += mask.float().sum() / n * (correct[mask].mean() - conf[mask].mean()).abs()
    return float(total)


def compute_metrics(logits: torch.Tensor, targets: torch.Tensor, temperature: float) -> dict:
    out = {"acc": float(logits.argmax(1).eq(targets).float().mean())}
    for tag, temp in (("trainT", temperature), ("T1", 1.0)):
        log_p = F.log_softmax(logits / temp, dim=-1)
        out[f"nll_{tag}"] = float(F.nll_loss(log_p, targets))
        out[f"ece_{tag}"] = ece(log_p.exp(), targets)
    return out


@torch.no_grad()
def collect_logits(model, loader, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw logits and labels for a whole loader (CPU float32)."""
    model.eval()
    all_logits, all_targets = [], []
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True))
        all_logits.append(logits.float().cpu())
        all_targets.append(torch.as_tensor(y))
    return torch.cat(all_logits), torch.cat(all_targets)


def evaluate(model, loader, device, temperature: float) -> dict:
    logits, targets = collect_logits(model, loader, device)
    return compute_metrics(logits, targets, temperature)


def save_logits(path, model, device, loaders: dict, dtype: str = "float32") -> list[str]:
    """Save logits + labels for every named loader into one compressed .npz.

    Keys are `<set>__logits` and `<set>__labels`. Returns the set names.
    """
    arrays = {}
    for name, loader in loaders.items():
        logits, labels = collect_logits(model, loader, device)
        arrays[f"{name}__logits"] = logits.numpy().astype(dtype)
        arrays[f"{name}__labels"] = labels.numpy().astype(np.int64)
    np.savez_compressed(path, **arrays)
    return list(loaders)
