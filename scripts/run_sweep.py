#!/usr/bin/env python
"""Expand the sweep into runs. Each run is the same CLI call as a manual run:
    python -m softmax_temp.train --config ... --temp T --seed S --lr-mode M [--set ...]

Stages (run them in this order; each can be re-run safely, finished runs are skipped):

  main   Temperatures x seeds under the fixed-LR conditions in `sweep.lr_modes`
         (default: fixed), plus the LogitNorm baseline runs for each `sweep.logitnorm_taus`.
  tune   The `tuned` condition, step 1: for every temperature, try every LR in
         `sweep.lr_grid` with ONE seed (`sweep.tune_seed`). Picks nothing yet.
  final  The `tuned` condition, step 2: read the per-temperature LR selected on
         VALIDATION accuracy from the tune runs, then run all `sweep.seeds` at that LR.

Examples
    python scripts/run_sweep.py --config configs/cifar10_resnet.yaml --stage main --dry-run
    python scripts/run_sweep.py --config configs/cifar10_resnet.yaml --stage tune
    python scripts/run_sweep.py --config configs/cifar10_resnet.yaml --stage final
    python scripts/run_sweep.py --config configs/cifar10_resnet.yaml --stage main --shard 0/4   # job 0 of 4
"""
from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
from pathlib import Path

from softmax_temp.config import load_config
from softmax_temp.selection import load_runs, lr_selection


def main_jobs(sw: dict):
    """(label, extra CLI args) for the fixed-LR conditions and the LogitNorm baselines."""
    jobs = []
    for lr_mode, temp, seed in itertools.product(sw.get("lr_modes", ["fixed"]), sw["temperatures"], sw["seeds"]):
        jobs.append((f"CE T={temp:g} seed={seed} {lr_mode}",
                     ["--temp", str(temp), "--seed", str(seed), "--lr-mode", lr_mode]))
    for tau, seed in itertools.product(sw.get("logitnorm_taus") or [], sw["seeds"]):
        jobs.append((f"LogitNorm tau={tau:g} seed={seed}",
                     ["--temp", "1.0", "--seed", str(seed), "--lr-mode", "fixed",
                      "--set", "loss.name=logitnorm", "--set", f"loss.tau={tau}"]))
    return jobs


def tune_jobs(sw: dict):
    seed = sw.get("tune_seed", 0)
    return [(f"tune T={temp:g} lr={lr:g} seed={seed}",
             ["--temp", str(temp), "--seed", str(seed), "--lr-mode", "tuned", "--set", f"optim.lr={lr}"])
            for temp, lr in itertools.product(sw["temperatures"], sw["lr_grid"])]


def final_jobs(sw: dict, cfg: dict):
    runs = load_runs(Path(cfg["output"]["dir"]))
    sel = lr_selection(runs[runs["dataset"] == cfg["data"]["name"]]) if len(runs) else runs
    if len(sel) == 0:
        raise SystemExit("no tune runs found: run `--stage tune` first")
    sel = sel[(sel["loss"] == "ce") & (sel["model"] == cfg["model"]["name"])]
    jobs = []
    for temp in sw["temperatures"]:
        row = sel[sel["temperature"] == float(temp)]
        if len(row) == 0:
            print(f"[warn] no tuned LR for T={temp:g}; skipping")
            continue
        lr = float(row.iloc[0]["base_lr"])
        for seed in sw["seeds"]:
            jobs.append((f"final T={temp:g} lr={lr:g} seed={seed}",
                         ["--temp", str(temp), "--seed", str(seed), "--lr-mode", "tuned", "--set", f"optim.lr={lr}"]))
    return jobs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--stage", choices=["main", "tune", "final"], default="main")
    p.add_argument("--shard", default="0/1", help="i/n: run every n-th job starting at i")
    p.add_argument("--dry-run", action="store_true", help="print commands without running them")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VAL",
                   help="dotted override passed to every run, e.g. --set train.epochs=2")
    args = p.parse_args()

    cfg = load_config(args.config, args.overrides)
    sw = cfg["sweep"]
    jobs = {"main": lambda: main_jobs(sw), "tune": lambda: tune_jobs(sw), "final": lambda: final_jobs(sw, cfg)}[args.stage]()
    i, n = (int(x) for x in args.shard.split("/"))
    jobs = jobs[i::n]
    print(f"stage={args.stage}: {len(jobs)} runs in this shard ({args.shard})")

    for label, extra in jobs:
        cmd = [sys.executable, "-m", "softmax_temp.train", "--config", args.config, *extra]
        for o in args.overrides:
            cmd += ["--set", o]
        print(f"# {label}\n" + " ".join(cmd))
        if not args.dry_run:
            subprocess.run(cmd, check=False)  # keep going if one run fails


if __name__ == "__main__":
    main()
