"""End-to-end on synthetic data: train -> outputs + logits -> analysis -> summaries."""
import json
from pathlib import Path

import numpy as np
import pytest

from softmax_temp.analysis import analyze_results, analyze_run
from softmax_temp.config import load_config
from softmax_temp.train import run

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml"


def test_smoke_run_writes_outputs_and_resumes(tmp_path):
    cfg = load_config(CONFIG, [f"output.dir={tmp_path}", "temperature=2.0", "lr_mode=compensated", "seed=1"])
    metrics = run(cfg)
    assert metrics is not None and not metrics["diverged"]
    assert metrics["effective_lr"] == cfg["optim"]["lr"] * 2.0

    run_dirs = list((tmp_path / "synthetic").iterdir())
    assert len(run_dirs) == 1
    for name in ("config.json", "history.csv", "metrics.json", "logits.npz"):
        assert (run_dirs[0] / name).exists()
    assert 0.0 <= json.load(open(run_dirs[0] / "metrics.json"))["test_acc"] <= 1.0

    assert run(cfg) is None  # finished runs are skipped


def test_logits_file_contents(tmp_path):
    cfg = load_config(CONFIG, [f"output.dir={tmp_path}"])
    m = run(cfg)
    z = np.load(next((tmp_path / "synthetic").iterdir()) / "logits.npz")
    assert {"val", "id_test", "shift.noise-s1", "shift.noise-s5"} <= set(m["eval_sets"])
    assert z["val__logits"].shape == (64, 10) and z["id_test__labels"].shape == (64,)
    assert z["shift.noise-s3__logits"].shape == (64, 10)


def test_analysis_rows_and_summary(tmp_path):
    for t, seed in [(1.0, 0), (4.0, 0), (4.0, 1)]:
        run(load_config(CONFIG, [f"output.dir={tmp_path}", f"temperature={t}", f"seed={seed}"]))
    d = next(p for p in (tmp_path / "synthetic").iterdir() if p.name.startswith("T4_s0"))
    rows = analyze_run(d)
    variants = {r["variant"] for r in rows}
    assert variants == {"raw", "trainT", "ts", "energy"}
    id_raw = next(r for r in rows if r["variant"] == "raw" and r["eval_group"] == "id")
    assert 0 <= id_raw["acc"] <= 1
    assert np.isnan(id_raw["auroc_fail"]) or 0 <= id_raw["auroc_fail"] <= 1
    shift_rows = [r for r in rows if r["eval_group"] == "shift" and r["variant"] == "raw"]
    assert len(shift_rows) == 3 and all(0 <= r["auroc_shift_vs_id"] <= 1 for r in shift_rows)
    assert np.isnan(next(r for r in rows if r["variant"] == "energy")["ece"])  # score without probabilities

    long, summary = analyze_results(tmp_path)
    assert len(long) == 3 * 4 * 4          # 3 runs x 4 variants x (id_test + 3 shift sets)
    t4 = summary[(summary["temperature"] == 4.0) & (summary["variant"] == "raw") & (summary["eval_group"] == "id")]
    assert int(t4["n_seeds"].iloc[0]) == 2


def test_logitnorm_run(tmp_path):
    cfg = load_config(CONFIG, [f"output.dir={tmp_path}", "loss.name=logitnorm", "loss.tau=0.05"])
    m = run(cfg)
    assert m["loss"] == "logitnorm" and m["tau"] == 0.05
    assert next((tmp_path / "synthetic").iterdir()).name.startswith("LN0.05_")
    bad = load_config(CONFIG, [f"output.dir={tmp_path}", "loss.name=logitnorm", "temperature=2.0"])
    with pytest.raises(ValueError):
        run(bad)
