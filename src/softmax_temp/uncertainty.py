"""Confidence-quality metrics computed from saved logits (numpy, no torch needed).

Conventions
-----------
* A *score* is "higher = more confident the prediction is right".
* Ranking scores use `log_msp` (log max-softmax-probability) instead of the raw
  probability, so very confident models don't collapse into float ties at 1.0.
* "Failure prediction" = telling correct predictions from incorrect ones.
* AURC = area under the risk-coverage curve (lower is better). Because AURC is
  dominated by raw accuracy, we also report E-AURC = AURC - AURC of an oracle
  ranking at the same accuracy, so a model is not credited for simply being
  more accurate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _logsumexp(z: np.ndarray, axis: int = -1) -> np.ndarray:
    m = z.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(z - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def log_softmax(z: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64) / T
    return z - _logsumexp(z)[..., None]


def log_msp(z: np.ndarray, T: float = 1.0) -> np.ndarray:
    """log of the maximum softmax probability, computed so it does not saturate."""
    z = np.asarray(z, dtype=np.float64) / T
    zmax = z.max(axis=-1, keepdims=True)
    e = np.exp(z - zmax)
    e[np.arange(len(e)), z.argmax(axis=-1)] = 0.0  # remove the arg-max term
    return -np.log1p(e.sum(axis=-1))


def energy_score(z: np.ndarray, T: float = 1.0) -> np.ndarray:
    """Negative free energy, T * logsumexp(z / T) (Liu et al. 2020). Higher = more ID-like."""
    z = np.asarray(z, dtype=np.float64)
    return T * _logsumexp(z / T)


def nll(z: np.ndarray, y: np.ndarray, T: float = 1.0) -> float:
    return float(-log_softmax(z, T)[np.arange(len(y)), y].mean())


def ece(z: np.ndarray, y: np.ndarray, T: float = 1.0, n_bins: int = 15) -> float:
    """Expected calibration error, equal-width confidence bins."""
    probs = np.exp(log_softmax(z, T))
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(total)


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(random positive scores higher than random negative); ties count 1/2."""
    pos, neg = np.asarray(pos, dtype=float), np.asarray(neg, dtype=float)
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(np.concatenate([pos, neg])).rank(method="average").to_numpy()
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def failure_auroc(scores: np.ndarray, correct: np.ndarray) -> float:
    """AUROC for separating correct (positive) from incorrect predictions."""
    correct = np.asarray(correct, dtype=bool)
    return auroc(scores[correct], scores[~correct])


def _sorted_correct(scores: np.ndarray, correct: np.ndarray) -> np.ndarray:
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    return np.asarray(correct, dtype=bool)[order]


def aurc(scores: np.ndarray, correct: np.ndarray) -> float:
    """Area under the risk-coverage curve (mean error among the top-k most confident, over k)."""
    c = _sorted_correct(scores, correct)
    errors = np.cumsum(~c)
    k = np.arange(1, len(c) + 1)
    return float((errors / k).mean())


def optimal_aurc(correct: np.ndarray) -> float:
    """AURC of an oracle that ranks every correct prediction above every error."""
    n, n_correct = len(correct), int(np.asarray(correct, dtype=bool).sum())
    k = np.arange(1, n + 1)
    return float((np.maximum(0, k - n_correct) / k).mean())


def e_aurc(scores: np.ndarray, correct: np.ndarray) -> float:
    return aurc(scores, correct) - optimal_aurc(correct)


def selective_accuracy(scores: np.ndarray, correct: np.ndarray, coverage: float) -> float:
    """Accuracy on the `coverage` fraction of inputs the model is most confident about."""
    c = _sorted_correct(scores, correct)
    k = max(1, int(np.ceil(coverage * len(c))))
    return float(c[:k].mean())


def fit_temperature(
    z: np.ndarray, y: np.ndarray, lo: float = 0.01, hi: float = 100.0, rounds: int = 4, points: int = 25
) -> float:
    """Post-hoc temperature scaling (Guo et al. 2017): the T minimising NLL on (z, y).

    Coarse-to-fine search over log T; NLL is well-behaved in T so this is enough.
    """
    log_lo, log_hi = np.log(lo), np.log(hi)
    best = 0.0
    for _ in range(rounds):
        grid = np.linspace(log_lo, log_hi, points)
        losses = [nll(z, y, float(np.exp(g))) for g in grid]
        i = int(np.argmin(losses))
        best = grid[i]
        log_lo, log_hi = grid[max(i - 1, 0)], grid[min(i + 1, points - 1)]
    return float(np.exp(best))
