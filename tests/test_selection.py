import json

import pandas as pd

from softmax_temp.selection import apply_selection, load_runs, lr_selection


def _write(root, run_id, **kw):
    d = root / "synthetic" / run_id
    d.mkdir(parents=True)
    base = dict(run_id=run_id, dataset="synthetic", model="m", loss="ce", tau=None, temperature=1.0,
                seed=0, lr_mode="tuned", base_lr=0.1, diverged=False, final_val_acc=0.5)
    base.update(kw)
    json.dump(base, open(d / "metrics.json", "w"))


def test_selects_best_validation_lr_per_temperature_and_ignores_diverged(tmp_path):
    _write(tmp_path, "a", temperature=1.0, base_lr=0.1, final_val_acc=0.70)
    _write(tmp_path, "b", temperature=1.0, base_lr=0.3, final_val_acc=0.80)
    _write(tmp_path, "c", temperature=1.0, base_lr=3.0, diverged=True, final_val_acc=None)
    _write(tmp_path, "d", temperature=10.0, base_lr=0.1, final_val_acc=0.60)
    _write(tmp_path, "e", temperature=10.0, base_lr=1.0, final_val_acc=0.65)
    _write(tmp_path, "f", temperature=10.0, base_lr=0.1, seed=1, lr_mode="fixed", final_val_acc=0.99)
    sel = lr_selection(load_runs(tmp_path)).set_index("temperature")
    assert sel.loc[1.0, "base_lr"] == 0.3
    assert sel.loc[10.0, "base_lr"] == 1.0  # fixed-LR runs never influence tuned selection


def test_apply_selection_keeps_other_modes_and_only_selected_tuned(tmp_path):
    _write(tmp_path, "a", base_lr=0.1, final_val_acc=0.7)
    _write(tmp_path, "b", base_lr=0.3, final_val_acc=0.8)
    _write(tmp_path, "c", lr_mode="fixed", base_lr=0.1)
    runs = load_runs(tmp_path)
    kept = apply_selection(runs, lr_selection(runs))
    assert sorted(zip(kept["lr_mode"], kept["base_lr"])) == [("fixed", 0.1), ("tuned", 0.3)]


def test_no_tuned_runs_is_fine(tmp_path):
    _write(tmp_path, "c", lr_mode="fixed")
    runs = load_runs(tmp_path)
    assert len(lr_selection(runs)) == 0
    assert len(apply_selection(runs, lr_selection(runs))) == 1
    assert isinstance(lr_selection(pd.DataFrame()), pd.DataFrame)
