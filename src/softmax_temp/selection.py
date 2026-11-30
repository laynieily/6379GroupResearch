"""Load run results and pick the per-temperature learning rate for the `tuned` condition.

Selection uses VALIDATION accuracy only (mean over the tuning seeds), never the test
set. Diverged runs score -inf, so an LR that blows up is never selected.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

KEYS = ["dataset", "model", "loss", "tau", "temperature"]


def load_runs(results_dir: str | Path) -> pd.DataFrame:
    rows = []
    for p in sorted(Path(results_dir).glob("*/*/metrics.json")):
        with open(p) as f:
            m = json.load(f)
        m["run_dir"] = str(p.parent)
        m.setdefault("loss", "ce")
        m.setdefault("tau", None)
        rows.append(m)
    df = pd.DataFrame(rows)
    if len(df):
        # tau is None for cross-entropy runs; keep it numeric (NaN) so group/merge keys have one dtype
        df["tau"] = pd.to_numeric(df["tau"], errors="coerce")
    return df


def lr_selection(df: pd.DataFrame, criterion: str = "final_val_acc") -> pd.DataFrame:
    """Best base LR per (dataset, model, loss, tau, temperature) among `tuned` runs."""
    cols = KEYS + ["base_lr", "score", "n_runs"]
    tuned = df[df["lr_mode"] == "tuned"].copy() if len(df) else df
    if len(tuned) == 0:
        return pd.DataFrame(columns=cols)
    diverged = tuned["diverged"].astype(bool)
    tuned["_score"] = tuned[criterion].astype(float).where(~diverged, float("-inf")).fillna(float("-inf"))
    g = (
        tuned.groupby(KEYS + ["base_lr"], dropna=False)
        .agg(score=("_score", "mean"), n_runs=("seed", "count"))
        .reset_index()
    )
    idx = g.groupby(KEYS, dropna=False)["score"].idxmax()
    return g.loc[idx, cols].reset_index(drop=True)


def apply_selection(df: pd.DataFrame, sel: pd.DataFrame) -> pd.DataFrame:
    """Keep non-tuned runs, and only the selected-LR runs for the tuned condition."""
    if len(df) == 0:
        return df
    others = df[df["lr_mode"] != "tuned"]
    tuned = df[df["lr_mode"] == "tuned"]
    if len(tuned) and len(sel):
        tuned = tuned.merge(sel[KEYS + ["base_lr"]], on=KEYS + ["base_lr"], how="inner")
    elif len(tuned):
        tuned = tuned.iloc[0:0]
    return pd.concat([others, tuned], ignore_index=True)
