# Project rules

Read this before changing anything. These rules exist because the 2024 version of
this study broke most of them; `docs/audit-2024.md` is the evidence.

## What this project is

A re-evaluation of retinal vessel segmentation under label scarcity. The point is
not to win a Dice contest -- it is to produce numbers that can be trusted, and to
say honestly how much of the work could be automated at a given quality level.
Phase 5 (uncertainty, calibration, referral) is the core; everything before it
exists to give Phase 5 something real to measure.

## Non-negotiables

1. **Split at image level, before patching, with a recorded seed.** Never split
   patches. `rvu.data.splits.assert_disjoint` exists to enforce this and is
   covered by tests. (2024 finding: this was the one thing the old code got right
   -- do not regress it.)
2. **Evaluate on whole images within the field-of-view mask.** Never on random
   crops. Patches are a training-time device only. (Finding S2-1.)
3. **Never report accuracy** as a quality metric. ~9% of in-FOV pixels are vessel,
   so predicting background everywhere scores ~0.91. Use Dice, clDice, AUC-PR.
   (Finding S2-3.)
4. **Metrics are computed per image**, then aggregated with a bootstrap CI. Never
   pool all pixels of all images into one confusion matrix. (Finding S2-5.)
5. **Compare models with a paired bootstrap** on per-image scores. If the interval
   contains zero, report the models as indistinguishable. Do not declare a winner
   on a difference the data cannot support.
6. **Change one thing at a time.** Any comparison must hold loss, learning rate,
   epoch budget, validation split and seed constant. (Finding S1-3: the 2024
   semi-supervised result changed four things at once and had no control arm.)
7. **Seed everything**: python, numpy, torch, CUDA and DataLoader workers.
   (Finding S2-4.)
8. **Every run writes a manifest** to `runs/<run-id>/manifest.json` with the git
   commit SHA, the full config, the seed and the resulting metrics. A result that
   cannot be traced to a commit does not go in the write-up. (Finding S3-7.)
9. **No configuration by editing source.** Everything goes through a config file
   or a CLI flag. If you find yourself commenting a line in or out to switch
   models, stop and add a config field.

## Datasets

- **HRF** (45 images) -- primary. Train and in-distribution test. Chosen over
  DRIVE so results stay comparable to the 2024 thesis.
- **RFMiD** -- unlabeled pool for the semi-supervised arms. A *different* imaging
  distribution from HRF; treat that as a deliberate shift axis, not an accident.
- **DRIVE, CHASE_DB1, STARE** -- out-of-distribution test only. Never trained on,
  never used for model selection. They exist to test whether uncertainty rises on
  data the model has not seen the like of.

## Layout

```
src/rvu/
  data/        splits, dataset loading, patch sampling
  models/      architectures
  metrics/     per-image metrics, bootstrap inference
  training/    training loops
  uncertainty/ ensembles, calibration, conformal prediction, referral
tests/         splits and metrics are tested; everything rests on them
docs/          audit and write-ups
configs/       experiment configuration
runs/          run manifests and metrics (gitignored except manifests)
```

## Never commit

Datasets, model checkpoints (`*.pt`, `*.pth`, `*.ckpt`), virtual environments.
Metrics, plots and manifests **do** get committed -- they are the results.

## Two machines

Code is written on the MacBook. The PC (RTX 3060 Ti, 8 GB) only trains. Code
travels Mac -> GitHub -> PC; results travel back the same way. Do not edit the
same file on both machines. If a fix is needed on the PC, make it on a branch.

## Environment

- `uv` for everything. Python 3.11.
- On the MacBook the repo sits on a FUSE mount, which breaks `uv`'s default venv
  location and mypy's sqlite cache. Export before running:
  `UV_LINK_MODE=copy`, `UV_PROJECT_ENVIRONMENT=$HOME/.venvs/rvu`,
  `MYPY_CACHE_DIR=$HOME/.mypy_cache_rvu`.
- `torch` is an optional extra (`--extra torch`) so the Mac can run ruff and the
  torch-free tests without a 2 GB download. Note that **mypy needs torch
  installed to be meaningful**: without it `nn.Module` resolves to `Any` and
  mypy reports spurious "cannot subclass" and "untyped decorator" errors. CI
  installs the torch extra, so CI is the authoritative type check.

## Running an experiment

```bash
uv run rvu splits   --config configs/<name>.yaml   # verify the data before training
uv run rvu train    --config configs/<name>.yaml
```

`configs/smoke.yaml` runs the whole pipeline in a couple of minutes on three
images. Use it to prove a change works before starting a real run. Its numbers
are meaningless and are never reported.

For an unattended batch:

```bash
uv run rvu queue configs/queue/       # runs every arm, continues past failures
uv run rvu compare                    # every finished arm, side by side
uv run rvu report runs/<id>/manifest.json
```

`queue` skips arms that already have test metrics, so re-running it after a
crash resumes rather than starting over.

Phase 3 (semi-supervised) is one command, because the pseudo-labels depend on a
trained teacher and the ensemble teacher depends on four more runs:

```bash
uv run rvu phase3          # eleven runs, dependencies handled, resumable
```

The control arm (12 labeled images, no unlabeled data) doubles as the teacher.
Any claim about pseudo-labeling is a comparison against it, never against the
27-image arm.

Teachers must all be trained on the same labeled subset. `rvu pseudo-labels`
refuses members trained on more images, because their predictions would carry
the unlabeled images' real annotations into the pseudo-labels.

Phase 5, once an arm with dropout has trained:

```bash
uv run rvu uncertainty runs/<mc-dropout-run>/            # MC Dropout
uv run rvu uncertainty runs/<a>/ --member runs/<b>/      # deep ensemble
```

Writes calibration.png, referral.png and uncertainty.json into the run
directory. Temperature and the conformal band are fitted on validation; the
test images are predicted once, afterwards.

## Before committing

```bash
uv run ruff check . && uv run mypy && uv run pytest
```
