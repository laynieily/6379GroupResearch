#!/usr/bin/env python
"""Confidence-quality analysis from saved logits.

    python scripts/analyze.py                 # -> results/summary/analysis_long.csv, analysis_summary.csv
    python scripts/analyze.py --plot          # also plots AUROC / E-AURC / ECE vs training temperature

For the `tuned` LR condition only the validation-selected LR per temperature is analysed
(see results/summary/lr_selection.csv). Use --no-select to analyse every run.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from softmax_temp.analysis import analyze_results, plot_summary
from softmax_temp.selection import load_runs, lr_selection


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results")
    p.add_argument("--plot", action="store_true")
    p.add_argument("--variant", default="raw", help="score variant to plot: raw | trainT | ts | energy")
    p.add_argument("--no-select", action="store_true", help="analyse all tuned runs, not just the selected LR")
    args = p.parse_args()

    out_dir = Path(args.results) / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    long, summary = analyze_results(args.results, select=not args.no_select)
    long.to_csv(out_dir / "analysis_long.csv", index=False)
    summary.to_csv(out_dir / "analysis_summary.csv", index=False)
    lr_selection(load_runs(args.results)).to_csv(out_dir / "lr_selection.csv", index=False)
    print(f"wrote {out_dir}/analysis_long.csv ({len(long)} rows), analysis_summary.csv ({len(summary)} rows)")
    if args.plot:
        plot_summary(summary, out_dir, args.variant)


if __name__ == "__main__":
    main()
