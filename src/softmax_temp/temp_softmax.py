"""The one place where softmax temperature is applied.

Every model / dataset goes through this module so the temperature is handled
identically everywhere. Convention: p = softmax(logits / T), i.e. T < 1 sharpens
the distribution and T > 1 flattens it (inverse temperature beta = 1 / T).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemperatureSoftmax(nn.Module):
    """Softmax with a fixed temperature. T = 1 is exactly the plain softmax."""

    def __init__(self, temperature: float = 1.0):
        super().__init__()
        if not temperature > 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.temperature = float(temperature)

    def scale(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature

    def forward(self, logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
        return F.softmax(self.scale(logits), dim=dim)

    def log_probs(self, logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
        return F.log_softmax(self.scale(logits), dim=dim)

    def loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Cross-entropy on temperature-scaled logits (training-time temperature)."""
        return F.cross_entropy(self.scale(logits), targets)


class LogitNormLoss(nn.Module):
    """LogitNorm baseline (Wei et al., ICML 2022).

    Cross-entropy on logits divided by tau * ||logits||, so only the *direction*
    of the logit vector is trained and its norm is decoupled from the loss. It is
    an input-dependent training temperature, T(x) = tau * ||f(x)||, which makes it
    the natural control for the question "is logit norm the mechanism by which
    training temperature changes confidence quality?". At evaluation time the raw
    (un-normalised) logits are used, as in the original paper.
    """

    def __init__(self, tau: float = 0.04, eps: float = 1e-7):
        super().__init__()
        if not tau > 0:
            raise ValueError(f"tau must be > 0, got {tau}")
        self.tau = float(tau)
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        norms = torch.norm(logits, p=2, dim=-1, keepdim=True) + self.eps
        return F.cross_entropy(logits / (norms * self.tau), targets)


LR_MODES = ("fixed", "compensated", "tuned")


def scaled_lr(base_lr: float, temperature: float, lr_mode: str, optimizer: str = "sgd") -> float:
    """Learning rate for a given temperature.

    Dividing logits by T rescales the gradient w.r.t. the logits by ~1/T, so with
    plain SGD, changing T also changes the effective step size. To separate the
    effect of temperature from the effect of step size there are three LR conditions:

      fixed        -> lr = base_lr for every T.
      tuned        -> lr = base_lr, where base_lr was chosen *per temperature* on
                      validation data (scripts/run_sweep.py --stage tune, then
                      --stage final). This is the condition reviewers will expect:
                      every temperature gets its own best step size.
      compensated  -> lr = base_lr * T, a first-order cancellation of the 1/T
                      gradient scale (SGD only). It is a heuristic, not an optimum,
                      and it breaks down at large T (T=100 means a 100x LR), so use
                      it as a diagnostic, not as the main LR condition.

    Adaptive optimizers (Adam/AdamW) normalise gradient magnitude, so the 1/T
    scale largely cancels on its own and `compensated` falls back to `fixed`.
    """
    if lr_mode in ("fixed", "tuned"):
        return base_lr
    if lr_mode == "compensated":
        return base_lr * temperature if optimizer.lower() == "sgd" else base_lr
    raise ValueError(f"unknown lr_mode '{lr_mode}' (expected one of {LR_MODES})")
