# Retinal vessel segmentation under label scarcity — a 2026 re-evaluation

**In short:** an audit of my own 2024 bachelor's thesis code, and the study
rebuilt from scratch on the HRF fundus dataset. The pipeline covers U-Net and
ResNet34 encoders, pseudo-label semi-supervised training with a control arm,
MC Dropout and deep ensembles, temperature scaling, split conformal prediction
and pixel-level referral to a human reviewer. Every comparison is paired across
seeds and reported with its uncertainty. Research code, not for clinical use.

In 2024 I wrote a bachelor's thesis on segmenting retinal vessels when almost no
annotated data is available. It concluded that transfer learning from ImageNet
gave a notable improvement — Dice 0.776 to 0.819 — and that semi-supervised
pseudo-labeling was similarly effective.

Two years later I went back and audited my own code before trusting any of it.
The audit is [`docs/audit-2024.md`](docs/audit-2024.md); this repository is the
study rebuilt on top of it.

**The headline result is what did not survive.** I reviewed this work
critically together with an AI model, then ran three diagnostics in response;
together they retired most of its conclusions:

| claim | status after the checks |
|---|---|
| a plain U-Net beats an ImageNet-pretrained encoder | **withdrawn** — the ranking reverses under an equally defensible annotation |
| the model is worse on diseased retinas because disease is harder | **withdrawn** — healthy retinas simply have 35% wider vessels |
| AUC-PR corroborates that gap independently of the threshold | **withdrawn** — AUC-PR's baseline *is* the positive rate |
| uncertainty tells you where the model errs | **reduced** — 94% of that is "errors are at boundaries" |
| more labels help; unlabeled data helps | **survives in direction**, magnitude not meaningful |
| calibration is fixable by one scalar | **survives** |

What is left is worth more than the table it replaced, and the method that
produced it is described below.

## What the audit found

The defect I expected — patch-level leakage between training and test — is not
there. The 2024 split was at image level with a fixed seed, and the test set was
physically separate. What I found instead:

- **Every reported precision and recall measured nothing.** One line called
  `argmax` over a length-1 channel axis, so both metrics were computed against
  an all-zero prediction. The reported bands match the dataset's vessel density
  under that hypothesis, and they barely move while Dice spans 0.707 to 0.819.
- **The semi-supervised arm trained in evaluation mode.** `model.train()` sat
  outside the epoch loop and `model.eval()` inside it, so 49 of 50 epochs ran
  with BatchNorm frozen — in the experiment that was the thesis's contribution.
- **Its comparison changed four things at once** — pseudo-labels, loss function,
  learning rate and validation split — and resumed from the baseline checkpoint,
  with no control arm.
- **Evaluation ran on unseeded random 128×128 crops**, not whole images, so no
  number was reproducible or comparable to published work. An empty crop scores
  accuracy 1.0 and Dice 0.0 simultaneously, which means the reported Dice may
  have been *pessimistic* rather than inflated.

Fourteen findings across three severity levels, two verified numerically rather
than asserted (`docs/audit-verification/`).

## Results

Whole-image Dice inside the field of view, 12 held-out test images, five seeds
per architecture:

| arm | Dice | note |
|---|---|---|
| custom U-Net | **0.8065 ± 0.0013** | no pretraining |
| ResNet34 encoder + ImageNet | 0.8052 ± 0.0016 | p = 0.21 vs the U-Net |
| ResNet34 encoder from scratch | 0.7964 | significantly worse |
| 12 labeled images (of 27) | 0.7895 | significantly worse |
| 6 labeled images | 0.7712 | |
| 3 labeled images | 0.7578 | |

### The thesis's main claim does not reproduce

Transfer learning does not beat a plain U-Net here: 0.8052 against 0.8065, exact
permutation test over all 252 arrangements, p = 0.21. Pretraining does help the
ResNet34 encoder (0.8052 against 0.7964 from scratch) — but the ResNet34 encoder
does not help over a plain U-Net, so the two effects cancel.

The pretrained arm also peaks at epoch 9–14 against the custom net's 34 and
drives training loss to 0.025 against 0.087. It memorises 27 images far faster.

### Every difference in this study is smaller than the annotation itself

HRF ships one annotator, so inter-observer agreement cannot be measured. As a
substitute, the ground truth was perturbed by one pixel and re-scored against
itself:

| perturbation of the ground truth | Dice against the original |
|---|---|
| grown by 1 px | 0.9028 |
| shrunk by 1 px | 0.8790 |
| shifted 1 px diagonally | 0.8924 |

**One pixel of annotation ambiguity is worth about 0.12 Dice. The entire spread
between every arm in this study is 0.010** — a factor of twelve. Published
inter-observer agreement on retinal vessels sits around 0.80, which is where all
of these models sit too.

This does not make the comparisons meaningless on its own: every arm is scored
against the same target, so a systematic bias in that target largely cancels.
What it does mean is that the *ranking* has to be shown to survive an equally
defensible annotation rather than assumed to — which `rvu robustness` tests
directly. But no absolute number here should be read as a measurement of
segmentation quality. They are measurements of agreement with one annotator's
hand.

### Which comparisons survive a plausible annotation

`rvu robustness` re-scores each arm against the ground truth grown and shrunk by
one pixel — two annotations a second expert could equally have drawn:

| comparison | as-is | grown | shrunk | verdict |
|---|---|---|---|---|
| U-Net vs ResNet34+ImageNet | +0.0039 | +0.0093 | −0.0025 | **sign reverses** |
| 27 vs 12 labels | +0.0104 | +0.0163 | +0.0021 | sign holds, shrinks 5× |
| pseudo-labelling vs control | +0.0069 | +0.0116 | +0.0011 | sign holds, shrinks 6× |

The architecture comparison is not reportable. The ImageNet arm draws slightly
thinner vessels than the custom U-Net, so it wins whenever the annotator drew
thin ones and loses when they drew thick — the ordering is a property of the
annotation, not of the models.

The two comparisons about *how much data* keep their direction under every
annotation, so their signs are defensible. Their magnitudes are not: a
5–6× swing means no number attached to them means anything.

### The model is worse on pathological retinas, and it is not the disease

This is the one headline reading in the project that survived every check aimed
at it. Five seeds, twelve test images, four per group:

| group | Dice | 95% CI | AUC-PR | 95% CI |
|---|---|---|---|---|
| healthy | **0.8603** | [0.8512, 0.8694] | **0.9435** | [0.9352, 0.9518] |
| diabetic retinopathy | 0.7795 | [0.7485, 0.8047] | 0.8640 | [0.8325, 0.8900] |
| glaucoma | 0.7796 | [0.7613, 0.8017] | 0.8660 | [0.8466, 0.8895] |

Healthy minus the rest: **+0.0807 Dice, 95% CI [+0.0606, +0.1013]**. Every
healthy image scores above every pathological one, so the exact permutation test
returns the smallest value it can, p = 1/495 = 0.002. Across the five seeds the
gap moves between +0.0762 and +0.0839 — an order of magnitude smaller than the
gap itself, which is what distinguishes this from the three readings in this
project that did not survive replication.

Diabetic retinopathy and glaucoma are indistinguishable from each other (0.7795
vs 0.7796), so the axis is pathology in general and not a specific disease. The
model is worst exactly where the task exists: these images are taken to diagnose
diabetic retinopathy.

**But the gap is mostly vessel width, not difficulty.**

| group | vessel pixels | centreline pixels | mean vessel width |
|---|---|---|---|
| healthy | 10.55% | 0.948% | 11.1 px |
| diabetic retinopathy | 9.21% | 1.098% | 8.4 px |
| glaucoma | 8.50% | 1.057% | 8.0 px |

Healthy retinas carry vessels 35% wider than pathological ones, and Dice on a
thin structure is dominated by boundary error — a fixed boundary error costs
proportionally more on a narrow vessel than a wide one. The Dice ordering follows
the width ordering exactly.

An earlier version of this README argued that AUC-PR corroborated the gap
"independently of the threshold". Half of that was wrong. What holds: AUC-PR is
threshold-free and shows a gap of the same size, so **no choice of operating
point closes it**. What does not hold: that this is evidence against the width
explanation. AUC-PR's baseline *is* the positive rate, and the groups differ in
prevalence, so it is sensitive to exactly the same confound Dice is. It cannot
serve as independent corroboration, and the claim that it did is withdrawn.

What survives: the model performs worse on pathological retinas, by a margin
this data can locate. What does not: the explanation that it does so because
disease makes segmentation harder.

### Unlabeled data helps — and filtering it destroys the benefit

Twelve labeled images, with the annotations of fifteen more withheld, five seeds
per arm:

| arm | Dice | vs control |
|---|---|---|
| control — 12 labels, no unlabeled data | 0.7962 ± 0.0041 | — |
| pseudo-labeling, no filtering | **0.8021 ± 0.0019** | +0.0059, p = 0.008 |
| pseudo-labeling, 90% confidence filter, ensemble teacher | 0.7988 ± 0.0049 | +0.0026, p = 0.39 |
| ceiling — all 27 labels | 0.8065 ± 0.0013 | +0.0103 |

The 2024 thesis's conclusion that unlabeled data helps is **confirmed**: every one
of the five pseudo-labeled runs beat every one of the five controls, which is the
smallest p an exact permutation test can return. The effect closes **57% of the
gap** between 12 and 27 labeled images.

Two corrections to how it was reported, though. The improvement is +0.6 Dice
points, not the +4 the thesis implies. And **filtering the pseudo-labels removes
the benefit** — the arm that trains on every pixel beats the arm that keeps only
the confident 90%, and the effect is monotone across filter strengths. The 2024
pipeline filtered heavily, by vessel density against a hand-picked reference set.

That last result is counter-intuitive enough to deserve a mechanism rather than a
story, so `rvu filter-diagnosis` measures what the filter actually discards, on
the fifteen images the teacher labels:

| pixels kept | of kept pixels, vessel | of discarded, vessel | vessel kept | centreline kept |
|---|---|---|---|---|
| 90% | 5.1% | 43.3% | **51.3%** | 55.7% |
| 70% | 1.2% | 27.0% | **9.0%** | 12.9% |
| 50% | 0.8% | 17.0% | **4.1%** | 6.3% |

Vessel is ~9% of the pixels inside the FOV, so a filter that discards a tenth of
the image and takes 43% vessel with it is running at roughly five times chance.
Read along the "vessel kept" column instead: **keeping the 70% most confident
pixels keeps 9% of the vessel.** What is left is pseudo-labels that are nearly
pure background, and a student trained on them is being taught the majority class
it already predicts correctly. The filter is not cleaning the labels, it is
deleting the class.

This is close to what U2PL (CVPR 2022) and CSL (ICCV 2025) report — discarding
low-confidence predictions costs more than the noise it removes — but their
stated mechanism is that the uncertain pixels are the boundaries and the thin
branches specifically. On this data that is not quite what happens: the vessel
*centreline* survives slightly better than vessel overall at every threshold
(55.7% vs 51.3%, 12.9% vs 9.0%, 6.3% vs 4.1%), so the filter is not selectively
shaving edges. It removes vessel more or less wholesale. The blunter reading fits
better: on a task with one easy class and one hard one, confidence ranks pixels
by *class*, and filtering by confidence approximates filtering out the foreground.

A secondary effect worth more than it looks: unlabeled data **halved the seed
variance**, from 0.0041 to 0.0019. Even where the mean gain is modest, a model
that lands in the same place run to run is worth having.

### Calibration is cheap; knowing which images are hard is not

A five-member deep ensemble, with the temperature and the conformal band both
fitted on validation:

- temperature 1.42 — the model is overconfident, as segmentation models trained
  with a Dice loss usually are
- expected calibration error 0.0156 → 0.0073, from a single scalar
- conformal prediction at α = 0.05: measured coverage 0.9481 against a target of
  0.950, with 3.0% of in-FOV pixels flagged as needing review

**Image-level referral could not be measured on this data.** With twelve test
images the metric has a null standard deviation of 32%, so every estimator
tested — MC Dropout, deep ensemble, entropy, disagreement — sits within one
standard deviation of ordering the images at random. Reported as unresolved
rather than as a result.

**Pixel-level referral resolves — but mostly reproduces geometry.** The original
version of this section compared uncertainty-guided review against *random*
review, which is the weakest possible comparator. Adding a baseline that reviews
the pixels nearest the predicted outline, consulting no probabilities at all:

| reviewed | guided by uncertainty | nearest the outline | random | geometry explains |
|---|---|---|---|---|
| 1% | 0.8371 | 0.8332 | 0.8143 | 83% |
| 5% | 0.9116 | 0.9061 | 0.8217 | **94%** |
| 10% | 0.9622 | 0.9490 | 0.8310 | 90% |

Reviewing 5% of the image really does raise Dice from 0.81 to 0.91. But 94% of
that is achieved by looking near the predicted boundary, which needs no
uncertainty estimate — segmentation error concentrates at edges, and finding
edges is free. The model's confidence adds +0.0055 on top, growing to +0.0132 at
10% review.

So the honest claim is narrower than "the model knows where it errs": it knows
slightly more than the outline of its own prediction already reveals. That
margin is real and consistent, and it is a tenth of what the original
formulation implied.

**This construction is not new.** Köhler et al. (MIDL 2024, PMLR 250:841-856)
already published uncertainty-guided referral for retinal vessel segmentation,
on this task, reporting the same qualitative finding at the patch level. This
work differs in two respects, neither of which is a claim of novelty in the
method: it refers individual pixels rather than patches, and it adds the
geometric baseline above. That second difference is the substantive one --
without a comparator that consults no probabilities, a referral curve of this
shape reads as evidence that the model knows where it errs, and on this data 90%
of it is not.

## What makes these numbers trustworthy

Each of these is a response to something the audit found.

- **Whole images inside the FOV**, never crops, with metrics computed per image
  and aggregated with bootstrap intervals.
- **No accuracy.** Roughly 9% of in-FOV pixels are vessel, so predicting
  background everywhere scores ~0.91.
- **clDice alongside Dice**, because Dice is blind to a vessel broken into
  fragments. The gap between them turned out to be diagnostic: on healthy
  retinas clDice runs *above* Dice, on pathological ones it does not.
- **One variable per comparison.** Loss, learning rate, epoch budget, validation
  split and seed are identical across every arm.
- **Every fitted parameter comes from validation** — the decision threshold, the
  temperature, the conformal quantile. The test set is touched once, at the end,
  by code that can no longer change anything.
- **Every run writes a manifest** with the commit, the full config, the seed and
  the image ids of each split.

### Three tests, three answers

The most useful thing this project produced is not a number but a correction.
Asked whether ImageNet pretraining beats the custom U-Net:

| test | what it accounts for | verdict |
|---|---|---|
| overlap of marginal 95% intervals | test-set sampling | indistinguishable |
| paired bootstrap, one run per arm | test-set sampling, paired | **differs**, −0.0039 |
| five seeds per arm | test-set *and* training variation | indistinguishable, p = 0.21 |

The paired bootstrap was not wrong about what it measured: those two particular
trained models really did differ on those twelve images. The single ImageNet run
it used simply happened to be the weakest of its five. A test answers the
question it is given, and "did these two runs differ" is not "is this
architecture better".

The same correction happened twice more. A single-seed reading of the ensemble
teacher put it at 0.8050 and closing 85% of the label gap; five seeds put it at
0.7988 and closing 26%, indistinguishable from the control. Each time the first
number came with a mechanism that sounded convincing. **Every claim in this
README about one arm beating another rests on five seeds per arm**, because
three separate single-run readings turned out to be luck.

Applying the same scepticism to this project's own headline finding is the
reason the clinical gap above is reported with an interval and a per-seed range.
It is the one reading that came through unchanged: +0.0807, moving by less than
0.008 across five initialisations. A check is only worth anything if it was
allowed to come back either way.

## Limitations

- **Twelve test images.** Bootstrap intervals are roughly ±2.4 Dice points wide.
  Differences smaller than that are not resolvable here, and the image-level
  referral experiment is not resolvable at all.
- **One dataset.** Out-of-distribution evaluation on DRIVE, CHASE_DB1 and STARE
  is planned but not done, so nothing here speaks to generalisation across
  cameras or populations.
- **The unlabeled images are not really unlabeled.** The semi-supervised arms
  hold out the annotations of 15 HRF images rather than using an external pool.
  That is the standard protocol and it buys a known ceiling -- the same images
  with their real labels reach 0.8072 -- but it is the easiest case there is:
  identical camera, clinic and population. An external pool (RFMiD, as the 2024
  thesis used) is the harder and more realistic test and has not been run.
- **Bitwise GPU determinism is not established.** Two runs of one config agreed
  to four decimals; a third with an identical config did not. Deterministic
  algorithms have since been enabled and the claim is pending re-test. The
  experiment is fully specified and re-runnable; that is a weaker claim than
  determinism and the audit says so.
- **Preprocessing is per-image standardisation for every arm**, including the
  ImageNet-pretrained one, which expects ImageNet channel statistics. This
  slightly disadvantages that arm. Changing preprocessing along with the
  architecture would have reintroduced the confound the arm exists to remove.
- **Conformal coverage assumes exchangeability**, which pixels within one image
  clearly violate. The guarantee is therefore measured on test data rather than
  trusted from theory — it came out at 0.9481 against a target of 0.950.
- **The conformal guarantee is pixel-level and cannot be made image-level here.**
  Split conformal needs the ⌈(n+1)(1−α)⌉-th order statistic; with 6 calibration
  images and α = 0.05 that is the 7th of 6, which does not exist. An image-level
  95% guarantee is unreachable on this calibration set by any method.
- **The temperature and the conformal quantile are fitted on the same pixels**,
  breaking split conformal's requirement that the calibration set be independent
  of the scoring function. Not yet fixed.
- **The significance tests measure the wrong variance component.** Permutation
  over seeds holds the test set fixed and answers "does initialisation matter".
  The dominant uncertainty is which 12 of 45 images landed in the test set, and
  this design does not address it. Both "significant" results also sit at the
  resolution floor of their tests — 2/252 and 1/495 are the smallest values
  those tests can return — so what they establish is complete rank separation,
  not an effect size. No correction for multiple comparisons was applied.
- **The label budget is 18 images, not 12.** The semi-supervised arms tune the
  threshold, the temperature and the conformal quantile on 6 fully annotated
  validation images. Comparisons within the table are fair because every arm
  uses them, but "works with 12 labeled images" overstates it.
- **The semi-supervised gain is not separated from simply seeing more input.**
  The pseudo-label arm sees pixels from 27 images and the control from 12; no
  arm isolates the pseudo-labels from the extra input diversity.

## Running it

```bash
uv sync --extra dev --extra torch
uv run rvu splits  --config configs/baseline.yaml   # verify the data first
uv run rvu queue   configs/queue/                   # every arm, unattended
uv run rvu compare --against supervised-unet        # paired comparison
uv run rvu seeds                                    # across seed replicates
uv run rvu uncertainty runs/<run>/ --member runs/<other>/
uv run rvu phase4 --smoke                            # can the Phase 4 arms start at all
uv run rvu phase4                                   # nnU-Net, SAM 2, MedSAM, unattended
uv run rvu group-gap supervised-unet                 # the clinical gap, with an interval
uv run rvu diagnose                                 # can the measurement bear the claims
uv run rvu filter-diagnosis teacher12-seed-1        # what the confidence filter discards
```

Data: **HRF** (45 fundus images, 15 healthy / 15 diabetic retinopathy / 15
glaucoma), split 27 / 6 / 12 by a stratified, seeded function rather than by
moving files into folders.

Training targets a single RTX 3060 Ti (8 GB); foundation-model fine-tunes use
LoRA with gradient accumulation to fit.

## Status

| Phase | | |
|---|---|---|
| 0 | Audit of the 2024 code | done |
| 1 | Repository, splits, metrics, manifests | done |
| 2 | Supervised arms, seed replicates, per-group analysis | done |
| 3 | Semi-supervised, with the control arm that never existed | done |
| 4 | nnU-Net baseline, SAM 2 zero-shot, MedSAM LoRA | code in place, no results reported yet |
| 5 | Calibration, conformal, referral | core done |
| 6 | Model card, demo, packaging | in progress |
