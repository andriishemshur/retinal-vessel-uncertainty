# Retinal vessel segmentation under label scarcity — a 2026 re-evaluation

In 2024 I wrote a bachelor's thesis asking how to segment retinal vessels when
almost no annotated data is available. The answer at the time was
semi-supervised learning: pseudo-labeling and denoising pretraining on top of a
U-Net, reaching a reported Dice of 0.819.

Two years later that answer deserves a re-examination, and the thesis deserves
an audit. This repository asks three questions:

1. **Does the 2024 result hold up?** The original code is reviewed for the
   defects that inflate student segmentation results — above all leakage of the
   test set into model selection, and patch-level splitting. Findings are
   written up in [`docs/audit-2024.md`](docs/audit-2024.md).
2. **Is the 2024 method still the right one?** Pseudo-labeling is compared
   against consistency regularisation and self-supervised encoders, and against
   segmentation foundation models (SAM 2, MedSAM) that did not exist in usable
   form when the thesis was written.
3. **Could any of it be deployed?** A segmentation model that is accurate on
   average but silently confident when it is wrong is not usable in a clinical
   pipeline. The study measures calibration, derives conformal prediction sets
   with guaranteed coverage, and reports a referral curve: how much of the
   workload can be automated at a given quality, and how much must go to a
   human.

Question 3 is the point of the project. Questions 1 and 2 exist to give it
something honest to measure.

## Method notes

- **Data.** DRIVE for training and in-distribution testing. CHASE_DB1 and STARE
  are held out entirely as out-of-distribution test sets — a model's confidence
  should rise on data it has seen the like of and fall on data it has not, and
  that claim is only testable if the OOD data is never trained on.
- **Metrics.** Dice, clDice and AUC-PR, computed per image and aggregated with
  bootstrap confidence intervals. Accuracy is deliberately absent: with roughly
  10% vessel pixels, predicting "background" everywhere already scores ~90%.
- **Comparisons.** Model differences are reported through a paired bootstrap on
  per-image scores. With 20 test images, a one-point Dice difference is not
  evidence of anything, and the study says so where that is the case.
- **Splitting.** Always at image level, before patching, with a recorded seed.
  Enforced by `assert_disjoint` and by the tests in `tests/test_splits.py`.

## Status

| Phase | | Status |
|---|---|---|
| 0 | Audit of the 2024 code | pending |
| 1 | Repository foundation | in progress |
| 2 | Reproduced baseline (U-Net, ResNet34-U-Net) | pending |
| 3 | Semi-supervised methods, label-efficiency curve | pending |
| 4 | Foundation models: SAM 2, MedSAM, LoRA fine-tune | pending |
| 5 | Uncertainty, calibration, conformal prediction, referral | pending |
| 6 | Model card, demo, packaging | pending |

Results tables will be filled in as phases complete. Nothing is reported here
before it has been run.

## Layout

```
src/rvu/
  data/        splits and dataset loading
  models/      architectures
  metrics/     per-image segmentation metrics, bootstrap inference
  training/    training loops
  uncertainty/ ensembles, calibration, conformal prediction, referral
tests/         the split and metric code is tested; it is what every number rests on
docs/          audit and write-ups
configs/       experiment configuration
```

## Running it

```bash
uv sync --extra dev --extra torch
uv run pytest
uv run ruff check .
uv run mypy
```

Training targets a single RTX 3060 Ti (8 GB); the foundation-model fine-tunes
use LoRA with gradient accumulation to fit that budget.
