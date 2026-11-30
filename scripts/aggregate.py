#!/usr/bin/env python
"""Training-level summary: results/*/*/metrics.json -> mean/std over seeds.

    python scripts/aggregate.py                 # writes results/summary/summary.csv
    python scripts/aggregate.py --plot          # also plots test accuracy vs T

For the `tuned` LR condition only the validation-selected LR per temperature is kept.
For confidence-quality metrics (failure prediction, shift, post-hoc scaling) use
scripts/analyze.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from softmax_temp.selection import apply_selection, load_runs, lr_selection

METRICS = ["test_acc", "test_nll_T1", "test_ece_T1", "test_nll_trainT", "test_ece_trainT"]
KEYS = ["dataset", "model", "loss", "tau", "lr_mode", "base_lr", "temperature"]


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(KEYS, dropna=False)
    out = g.agg(n_runs=("seed", "count"), n_diverged=("diverged", "sum"),
                frac_reached_target=("epochs_to_target", lambda s: s.notna().mean()),
                epochs_to_target_mean=("epochs_to_target", "mean"))
    for m in METRICS:
        if m in df:
            out[f"{m}_mean"] = g[m].mean()
            out[f"{m}_std"] = g[m].std()
    return out.reset_index()


def plot(summary: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for dataset, d in summary[summary["loss"] == "ce"].groupby("dataset"):
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for lr_mode, s in d.groupby("lr_mode"):
            s = s.sort_values("temperature")
            ax.errorbar(s["temperature"], s["test_acc_mean"], yerr=s["test_acc_std"].fillna(0),
                        marker="o", capsize=3, label=lr_mode)
        ax.set_xscale("log")
        temps = sorted(d["temperature"].unique())
        ax.set_xticks(temps)
        ax.set_xticklabels([f"{t:g}" for t in temps], rotation=45)
        ax.minorticks_off()
        ax.set_xlabel("temperature T")
        ax.set_ylabel("test accuracy")
        ax.set_title(dataset)
        ax.legend(title="LR condition")
        fig.tight_layout()
        fig.savefig(out_dir / f"acc_vs_temp_{dataset}.png", dpi=150)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--plot", action="store_true")
    p.add_argument("--no-select", action="store_true", help="keep every tuned run, not just the selected LR")
    args = p.parse_args()

    results = Path(args.results)
    out_dir = results / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(results)
    if len(runs) == 0:
        raise SystemExit(f"no metrics.json found under {results}/<dataset>/<run_id>/")
    sel = lr_selection(runs)
    sel.to_csv(out_dir / "lr_selection.csv", index=False)
    if not args.no_select:
        runs = apply_selection(runs, sel)
    summary = summarize(runs)
    summary.to_csv(out_dir / "summary.csv", index=False)
    print(summary.to_string(index=False))
    if args.plot:
        plot(summary, out_dir)


if __name__ == "__main__":
    main()
