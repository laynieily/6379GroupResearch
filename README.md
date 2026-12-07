# 6379GroupResearch
Studying how softmax temperature affects learning efficiency, accuracy, and calibration in ResNets and GRUs on CIFAR-10, ImageNet, and IMDB.

A controlled, reproducible study of how softmax temperature affects learning efficiency,
accuracy, and calibration in neural networks. We train ResNets on CIFAR-10 and ImageNet and
GRUs on IMDB across a range of temperatures, with `p = softmax(logits / T)`.

**Working research question (proposed):** does the temperature used to *train* a classifier change how
well its confidence separates correct from incorrect predictions, in-distribution and under distribution
shift, beyond what post-hoc temperature scaling and per-temperature learning-rate tuning achieve, and is
logit norm the mechanism? The full design, hypotheses, controls and open decisions are in
[`docs/decisions.md`](docs/decisions.md).

Because dividing the logits by `T` rescales gradients (it can act like a learning-rate change), every
temperature is trained under a fixed LR and under its own validation-tuned LR, so a temperature effect is
not just a step-size effect.

## Status

| Piece | State |
|---|---|
| Temperature layer, LogitNorm baseline, metrics (acc / NLL / ECE), config system | Done, unit-tested |
| Training loop, sweep runner (`main` / `tune` / `final` stages), per-run logit saving | Done, tested on synthetic data |
| Confidence-quality analysis (failure prediction, risk-coverage, shift detection, post-hoc scaling) | Done, tested on synthetic data |
| CIFAR-10 + ResNet-18 | Implemented; a real T=1 run has been done. Shift sets are generated CIFAR-10-C-*style* corruptions |
| ImageNet + ResNet-50 | Implemented, **untested** (needs a local ImageNet copy) |
| IMDB + GRU | Implemented; downloads the Stanford IMDB dataset on first run. A second review domain for the shift set is still to do (see `docs/decisions.md`) |
| Team decisions (grid, optimizer, epochs, ...) | **Placeholders**: see `docs/decisions.md` |

## Setup

Requires **Python 3.10+** and git. All commands are run from the repo root.

### 1. Clone

```bash
git clone <repo-url>
cd 6379GroupResearch
```

### 2. Create the virtual environment (first time only)

```bash
python -m venv .venv
```

(On macOS/Linux you may need `python3` instead of `python`.)

### 3. Activate it (every new terminal)

| Shell | Command |
|---|---|
| Windows PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows cmd | `.venv\Scripts\activate.bat` |
| Windows Git Bash | `source .venv/Scripts/activate` |
| macOS / Linux | `source .venv/bin/activate` |

Your prompt should now start with `(.venv)`. Run `deactivate` to leave it.

> **PowerShell says "running scripts is disabled"?** Run this once, then activate again:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

> **VS Code:** `Ctrl+Shift+P` → *Python: Select Interpreter* → pick `.venv`. New terminals
> will then activate it automatically.

### 4. Install the project and dependencies (first time only)

```bash
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

This installs PyTorch, torchvision, numpy, pandas, pyyaml, matplotlib, and pytest, and installs
this repo in editable mode so code changes take effect without reinstalling.

> **GPU:** the default `pip install torch` may give you a CPU-only build on Windows. For CUDA,
> install torch first using the command from <https://pytorch.org/get-started/locally/>, then
> run `pip install -e ".[dev]"`. Check with
> `python -c "import torch; print(torch.cuda.is_available())"`.

### 5. Verify

```bash
pytest -q                      # about a minute on CPU, no downloads needed
```

Datasets are downloaded into `data/` (gitignored) the first time a real run needs them.

### Google Colab (IMDB)

Open [`notebooks/imdb_colab.ipynb`](notebooks/imdb_colab.ipynb) in Colab (or upload it from
GitHub), choose a GPU runtime, and run the cells in order. The notebook clones this repository,
installs the project without replacing Colab's preinstalled PyTorch, downloads the IMDB dataset,
and supports either a single training run or a configurable sweep using `scripts/run_sweep.py`.
It can also aggregate metrics, create plots, download the results as a ZIP, and shut down the
Colab runtime. Training outputs are stored under the Colab runtime's
`/content/6379GroupResearch/results` directory; change `OUTPUT_DIR` in the notebook if you want
to save results to mounted Google Drive.

## Run

Make sure the virtual environment is activated first (step 3 above).

```bash
# 0) sanity check the whole pipeline in seconds (synthetic data, no download)
python -m softmax_temp.train --config configs/smoke.yaml --temp 1.0 --seed 0

# 1) one real run
python -m softmax_temp.train --config configs/cifar10_resnet.yaml \
    --temp 0.5 --seed 1 --lr-mode fixed

# 2) the sweep, in three stages (each is resumable; finished runs are skipped)
python scripts/run_sweep.py --config configs/cifar10_resnet.yaml --stage main --dry-run  # preview
python scripts/run_sweep.py --config configs/cifar10_resnet.yaml --stage main   # fixed LR + LogitNorm baseline
python scripts/run_sweep.py --config configs/cifar10_resnet.yaml --stage tune   # LR grid per T, 1 seed
python scripts/run_sweep.py --config configs/cifar10_resnet.yaml --stage final  # all seeds at each T's best LR
python scripts/run_sweep.py --config configs/cifar10_resnet.yaml --stage main --shard 0/4   # job 0 of 4 (cluster)

# 3) summarise
python scripts/aggregate.py --plot   # training-level summary -> results/summary/summary.csv (+ lr_selection.csv)
python scripts/analyze.py --plot     # confidence quality (failure prediction, shift, post-hoc scaling)
                                     #   -> results/summary/analysis_summary.csv + plots
```

`tune` picks each temperature's learning rate on **validation** accuracy only; `final` then runs every seed at
that LR. LogitNorm baseline: `--set loss.name=logitnorm --set loss.tau=0.04` (leave `temperature` at 1).

Any config value can be overridden from the command line: `--set optim.lr=0.05 --set train.epochs=50`.
Finished runs are skipped, so re-running a sweep resumes where it stopped.

## Layout

```
configs/        base.yaml + one config per dataset (+ smoke.yaml)
src/softmax_temp/
  temp_softmax.py   the ONE place temperature is applied (+ LR conditions, LogitNorm loss)
  train.py          single entry point: config in, results folder out (also saves logits.npz)
  evaluate.py       accuracy, NLL, ECE during training; logit collection
  uncertainty.py    failure-prediction AUROC, AURC / E-AURC, selective accuracy, post-hoc T fit
  analysis.py       confidence-quality analysis from saved logits (id + shifted test sets)
  selection.py      loads runs and picks the per-temperature LR on validation data
  data/  models/    one module per dataset / architecture (data/corruptions.py = shift sets)
scripts/        run_sweep.py (stages -> runs), aggregate.py, analyze.py (runs -> summary tables)
results/        raw per-run outputs (gitignored); results/summary/ is committed
docs/           decisions.md: the choices the team still has to settle
tests/          unit tests + an end-to-end smoke test
```

Each run writes `results/<dataset>/<run_id>/` containing `config.json` (resolved config),
`history.csv` (per-epoch curves), `metrics.json` (final test metrics, epochs-to-target,
divergence flag, git commit), and `logits.npz` (per-example logits and labels for the validation set, the test
set and every shifted test set; `scripts/analyze.py` reads these, so new metrics never need retraining).

## Metrics

- **Accuracy**: invariant to temperature (argmax does not change), so any accuracy effect is
  an effect on *training*.
- **Epochs to target**: first epoch at which validation accuracy reaches `target_acc`.
- **NLL / ECE**: reported at the training temperature (`*_trainT`) and at raw logits (`*_T1`).
- The test set is evaluated once per run, at the end.
- **Confidence quality** (computed by `scripts/analyze.py`): failure-prediction AUROC (correct vs incorrect),
  AURC and **E-AURC** (excess over an oracle at the same accuracy, so a model is not credited for being more
  accurate), selective accuracy at 90% / 80% coverage, ECE, and shift-detection AUROC, for the
  in-distribution test set and the shifted sets, under four confidence scores (`raw`, `trainT`, post-hoc `ts`,
  `energy`). Definitions and caveats: `docs/decisions.md`.

## Related work

Agarwala et al., *Temperature Check*; Masarczyk et al., *Unpacking Softmax*; Guo et al.,
*On Calibration of Modern Neural Networks* (post-hoc temperature scaling).

Closest to the proposed question: Wei et al., *Mitigating Neural Network Overconfidence with Logit
Normalization* (LogitNorm); *Exploring the Impact of Temperature Scaling in Softmax for Classification and
Adversarial Robustness* (arXiv 2502.20604); Zhu et al., *Rethinking Confidence Calibration for Failure
Prediction* (ECCV 2022); Galil et al., *What can we learn from the selective prediction and uncertainty
estimation performance of 523 ImageNet classifiers?* (ICLR 2023); Ovadia et al., *Can You Trust Your Model's
Uncertainty?* (NeurIPS 2019).
