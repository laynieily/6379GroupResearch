"""Confidence-quality analysis from saved logits (no retraining needed).

For every finished run with a `logits.npz`, and for the in-distribution test set
plus every shifted test set, compute for each *confidence score variant*:

  raw     : max softmax probability on the raw logits (T = 1). Same score for every model.
  trainT  : max softmax probability at the temperature the model was trained with.
  ts      : post-hoc temperature scaling. T is fit on in-distribution VALIDATION logits
            (Guo et al. 2017), then applied everywhere, including the shifted sets.
  energy  : logsumexp of the logits (Liu et al. 2020), a probability-free score.

Metrics: acc, ECE, NLL (probability variants only), failure-prediction AUROC
(correct vs incorrect), AURC, E-AURC (AURC minus the oracle AURC at the same accuracy),
selective accuracy at 90% / 80% coverage, mean logit norm, and, for shifted sets,
AUROC for telling the shifted set from the in-distribution test set.

Per-run rows are averaged over eval sets within a group ("id" or "shift"), then
mean/std are taken across seeds.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import uncertainty as U
from .selection import apply_selection, load_runs, lr_selection

VARIANTS = ("raw", "trainT", "ts", "energy")
METRIC_COLS = [
    "acc", "ece", "nll", "auroc_fail", "aurc", "e_aurc",
    "sel_acc_90", "sel_acc_80", "auroc_shift_vs_id", "mean_logit_norm",
]


def _score(z: np.ndarray, variant: str, t_train: float, t_ts: float) -> np.ndarray:
    if variant == "raw":
        return U.log_msp(z, 1.0)
    if variant == "trainT":
        return U.log_msp(z, t_train)
    if variant == "ts":
        return U.log_msp(z, t_ts)
    if variant == "energy":
        return U.energy_score(z)
    raise ValueError(variant)


def _prob_temperature(variant: str, t_train: float, t_ts: float) -> float | None:
    return {"raw": 1.0, "trainT": t_train, "ts": t_ts}.get(variant)


def analyze_run(run_dir: str | Path) -> list[dict]:
    run_dir = Path(run_dir)
    with open(run_dir / "metrics.json") as f:
        m = json.load(f)
    npz = np.load(run_dir / "logits.npz")
    sets = sorted({k.rsplit("__", 1)[0] for k in npz.files})
    logits = {s: npz[f"{s}__logits"].astype(np.float64) for s in sets}
    labels = {s: npz[f"{s}__labels"] for s in sets}

    t_ts = U.fit_temperature(logits["val"], labels["val"])
    t_train = float(m["temperature"]) if m.get("loss", "ce") == "ce" else 1.0
    eval_sets = [s for s in sets if s != "val"]  # id_test + shift.*
    info = {k: m.get(k) for k in ("run_id", "dataset", "model", "loss", "tau", "lr_mode", "base_lr", "temperature", "seed")}

    rows = []
    for variant in VARIANTS:
        id_scores = _score(logits["id_test"], variant, t_train, t_ts)
        pt = _prob_temperature(variant, t_train, t_ts)
        for s in eval_sets:
            z, y = logits[s], labels[s]
            sc = id_scores if s == "id_test" else _score(z, variant, t_train, t_ts)
            correct = z.argmax(axis=1) == y
            rows.append({
                **info,
                "variant": variant,
                "eval_set": s,
                "eval_group": "id" if s == "id_test" else "shift",
                "n": len(y),
                "T_ts": t_ts,
                "acc": float(correct.mean()),
                "ece": U.ece(z, y, pt) if pt is not None else np.nan,
                "nll": U.nll(z, y, pt) if pt is not None else np.nan,
                "auroc_fail": U.failure_auroc(sc, correct),
                "aurc": U.aurc(sc, correct),
                "e_aurc": U.e_aurc(sc, correct),
                "sel_acc_90": U.selective_accuracy(sc, correct, 0.9),
                "sel_acc_80": U.selective_accuracy(sc, correct, 0.8),
                "auroc_shift_vs_id": U.auroc(id_scores, sc) if s != "id_test" else np.nan,
                "mean_logit_norm": float(np.linalg.norm(z, axis=1).mean()),
            })
    return rows


def analyze_results(results_dir: str | Path, select: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (long table: one row per run x eval set x variant, summary across seeds)."""
    runs = load_runs(results_dir)
    if len(runs) == 0:
        raise SystemExit(f"no metrics.json found under {results_dir}/<dataset>/<run_id>/")
    if select:
        runs = apply_selection(runs, lr_selection(runs))
    rows = []
    for _, r in runs.iterrows():
        if bool(r.get("diverged")) or not (Path(r["run_dir"]) / "logits.npz").exists():
            continue
        rows.extend(analyze_run(r["run_dir"]))
    if not rows:
        raise SystemExit("no runs with logits.npz found (was output.save_logits disabled?)")
    long = pd.DataFrame(rows)
    return long, summarize(long)


def summarize(long: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "model", "loss", "tau", "lr_mode", "base_lr", "temperature", "variant", "eval_group"]
    per_run = long.groupby(keys + ["seed", "run_id"], dropna=False)[METRIC_COLS].mean().reset_index()
    g = per_run.groupby(keys, dropna=False)
    out = g[METRIC_COLS].agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out["n_seeds"] = g["seed"].nunique()
    return out.reset_index()


def plot_summary(summary: pd.DataFrame, out_dir: str | Path, variant: str = "raw") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    panels = [("auroc_fail", "failure-prediction AUROC"), ("e_aurc", "E-AURC (lower better)"), ("ece", "ECE")]
    s = summary[(summary["variant"] == variant) & (summary["loss"] == "ce")]
    for (dataset, group), d in s.groupby(["dataset", "eval_group"]):
        fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.4))
        for ax, (col, title) in zip(axes, panels):
            for lr_mode, dd in d.groupby("lr_mode"):
                dd = dd.sort_values("temperature")
                ax.errorbar(dd["temperature"], dd[f"{col}_mean"], yerr=dd[f"{col}_std"].fillna(0),
                            marker="o", capsize=3, label=lr_mode)
            ax.set_xscale("log")
            temps = sorted(d["temperature"].unique())
            ax.set_xticks(temps)
            ax.set_xticklabels([f"{t:g}" for t in temps], rotation=45)
            ax.minorticks_off()
            ax.set_xlabel("training temperature T")
            ax.set_title(title)
        axes[0].legend(title="LR condition")
        fig.suptitle(f"{dataset} ({group}), score = {variant}")
        fig.tight_layout()
        fig.savefig(out_dir / f"conf_quality_{dataset}_{group}_{variant}.png", dpi=150)
        plt.close(fig)
