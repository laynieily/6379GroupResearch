# Research design and decisions

Status key: **Proposed** = written by the pair that drafted it, not yet agreed by the team.
"Default" values in `configs/` are placeholders until a row below says **Decided**.

## Research question (Proposed)

> **Does the temperature used to train a classifier change how well its confidence separates
> correct from incorrect predictions, in-distribution and under distribution shift, beyond what
> post-hoc temperature scaling and per-temperature learning-rate tuning achieve, and is logit norm
> the mechanism?**

Sub-questions

| # | Question | How it is answered in this repo |
|---|---|---|
| RQ1 | Does training temperature T change failure-prediction quality at matched accuracy? | `analysis_summary.csv`: `auroc_fail`, `e_aurc`, `sel_acc_90/80` vs T, `eval_group=id` |
| RQ2 | Does that effect survive distribution shift? | Same metrics, `eval_group=shift`; plus `auroc_shift_vs_id` |
| RQ3 | Is it more than step size, and more than post-hoc scaling? | LR conditions `fixed` / `tuned`; score variants `raw` vs `ts` (post-hoc T fit on validation) |
| RQ4 | Is logit norm the mediator? | `mean_logit_norm` vs T, and the LogitNorm baseline (`loss.name=logitnorm`) |
| RQ5 | Does the pattern hold in vision and text? | CIFAR-10 (+ImageNet scale check) and IMDB with a second review domain as the shift |

Hypotheses (each can be falsified; a null result is still a result)

- **H1** Training T changes failure-prediction AUROC / E-AURC at matched accuracy, in a way post-hoc
  scaling does not reproduce.
- **H2** Under shift, low-T models make more confident errors: selective risk at fixed coverage rises
  faster for small T.
- **H3** The T-dependence of confidence quality tracks logit norm. If fixing the norm (LogitNorm)
  reproduces the effect, norm is the mediator; if not, something else is.
- **H4** The qualitative pattern is the same for CIFAR-10 and IMDB.

### Why this question (literature position, as of Nov 2026)

Covered elsewhere, so not claimed as novel: training temperature affects dynamics and generalization
(Agarwala et al.), logit norm / rank / OOD performance (Masarczyk et al.), accuracy, corruption and
adversarial robustness of training-time tau on image models (arXiv 2502.20604), adaptive training
temperature for OOD detection and calibration (LogitNorm, ELogitNorm), post-hoc scaling degrading
under shift (Ovadia et al.; Salvador et al.). Conflicting results on whether post-hoc scaling helps
failure prediction (Zhu et al. 2022: negligible; Galil et al. 2023: large). **Not found** (search is
not exhaustive): a controlled study of *constant* training-time T on failure prediction / selective
classification, in-distribution and under shift, across vision and text, with the LR confound handled.
Re-run the literature check before submission.

## Experimental protocol

| Item | Value | Status |
|---|---|---|
| Independent variable | training temperature T, `p = softmax(z / T)` | Proposed |
| Temperature grid | `[0.1, 0.5, 1, 2, 5, 10, 30, 100]` (T=1 is the control). Widened from the earlier 0.1-10 because arXiv 2502.20604 reports gains at tau = 30-70 | Proposed |
| LR conditions | `fixed` (one LR for all T) and `tuned` (best LR per T on validation). `compensated` (LR x T) is a diagnostic only: it breaks at large T | Proposed |
| LR selection | `run_sweep.py --stage tune` (1 seed, `lr_grid`), then `--stage final` at the validation-selected LR. Selection uses validation accuracy only, never the test set | Proposed |
| Seeds | `[0, 1, 2]` (tuning uses seed 0, whose runs are reused) | Proposed |
| Mechanism control | LogitNorm baseline, `tau in [0.02, 0.04, 0.1]` | Proposed |
| Architectures | ResNet-18 (CIFAR stem), ResNet-50 (ImageNet), 1-layer GRU (IMDB) | Placeholder |
| Optimizer | SGD + Nesterov 0.9, wd 5e-4 (AdamW for GRU) | Placeholder |
| Epochs | 30 CIFAR-10 / 90 ImageNet / 10 IMDB | Placeholder |
| Augmentation | crop(4)+flip CIFAR-10; random-resized-crop ImageNet; none IMDB | Placeholder |
| LR schedule | 1 warmup epoch, then cosine | Placeholder |
| Rough cost | about 100 runs per dataset (24 main + 9 LogitNorm + 48 tune + 16 final) | Estimate |

### Data splits

- Train / validation: fixed split (`val_fraction`, `split_seed`) shared by every run. Validation is used for
  curves, epochs-to-target, LR selection, and fitting post-hoc T. It is never used to select anything
  on the test or shifted sets.
- In-distribution test (`id_test`): evaluated once for headline numbers.
- Shifted test sets (`shift.*`): never used for training or selection.
  - CIFAR-10: five generated corruptions (gaussian noise, gaussian blur, contrast, brightness, pixelate)
    at severities 1, 3, 5. These are **CIFAR-10-C-style, our own implementation**, not the official files.
    Optional: set `data.shift.cifar10c_root` to also evaluate the official CIFAR-10-C `.npy` files
    (loader written to the published layout, not yet tested on the real files).
  - ImageNet: no shift sets (ImageNet-C style generation is expensive). ImageNet is the in-distribution scale check.
  - IMDB: a second review domain, supplied by the IMDB loader (contract below).

### IMDB loader contract (for whoever owns `feat/imdb-dataset-loader`)

`src/softmax_temp/data/imdb.py::build(cfg)` returns `(train_ds, val_ds, test_ds, info)`. To enable the
shift evaluation, `info` should also contain

```python
info["shift_sets"] = {"yelp": <Dataset of (LongTensor token_ids, int label)>}   # same vocab, same label meaning
```

built with the same vocabulary and the same tokenization as IMDB (so the GRU sees valid ids), binary
sentiment labels, and no label leakage from IMDB. If `shift_sets` is missing, the pipeline simply skips shift
evaluation for text. Nothing else in `data/__init__.py` or `train.py` needs to change.

## Metrics (all computed from saved logits by `scripts/analyze.py`)

| Metric | Meaning |
|---|---|
| `acc`, `ece`, `nll` | accuracy and calibration (probability score variants only) |
| `auroc_fail` | AUROC for separating correct from incorrect predictions using the confidence score |
| `aurc`, `e_aurc` | area under the risk-coverage curve, and its excess over an oracle at the same accuracy. **Report E-AURC, not raw AURC**: AURC mostly tracks accuracy |
| `sel_acc_90`, `sel_acc_80` | accuracy on the 90% / 80% most confident inputs |
| `auroc_shift_vs_id` | AUROC for telling a shifted set from the in-distribution test set |
| `mean_logit_norm` | mean L2 norm of the raw logits (mechanism, RQ4) |

Score variants: `raw` (max softmax prob, T=1, the same score for every model), `trainT` (at the training
temperature), `ts` (post-hoc scaling fit on validation logits), `energy` (logsumexp). Use `raw` as the main
comparison and `ts` as the post-hoc control.

## Known limitations and open decisions

- **Post-hoc scaling premise.** The literature disagrees on whether post-hoc scaling changes failure
  prediction (see above). Do not claim it "cannot" change the ranking; the `ts` variant measures it directly.
- **LogitNorm logits are scale-free.** Its loss ignores the logit norm, so raw-logit confidence can be badly
  scaled (the `ts` variant fixes the scale). Report both, as the original paper evaluates on raw logits.
- **Calibration vs failure prediction can diverge** (Zhu et al.). Report both; do not use ECE alone.
- **Matched accuracy.** Compare E-AURC / AUROC, and check accuracy per condition before claiming a temperature effect.
- **LR grid edges.** If the selected LR sits on the edge of `lr_grid`, extend the grid and re-tune for that T.
- **Test-set discipline.** Never tune anything on `id_test` or `shift.*`.
- **Statistics.** 3 seeds is minimal. Consider more seeds for the headline comparison and report intervals, not just means.
- **Divergence.** Diverged runs are recorded (`diverged: true`) and excluded from analysis; report how many occurred per T.

## Decision log

| Item | Decision | Owner / date |
|---|---|---|
| Research question and hypotheses | Proposed above | TBD |
| Temperature grid | TBD | |
| Datasets / shift sets | TBD | |
| Architectures, optimizer, epochs, augmentation, schedule | TBD (placeholders in `configs/`) | |
| Number of seeds | TBD | |
