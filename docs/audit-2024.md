# Audit of the 2024 bachelor's thesis code

A review of the code behind *"Using Unlabeled Data for Retinal Segmentation"*
(VUT Brno, 2024), carried out in 2026 before rebuilding the study. The purpose
is to establish which of the reported results can be trusted, which cannot, and
what the rebuild has to do differently.

Reviewed: 15 Python files, 1313 lines, in four directories corresponding to the
four experimental arms. Dataset: **HRF** (45 high-resolution fundus images),
with **RFMiD** as the unlabeled pool.

## Reported results under review

| Arm | Dice | IoU | Accuracy | Precision | Recall |
|---|---|---|---|---|---|
| Custom U-Net, Dice loss, 100 ep | 0.776 | 0.634 | 0.960 | 0.832 | 0.912 |
| ResNet34/ImageNet transfer | 0.819 | 0.693 | 0.967 | 0.849 | 0.921 |
| Pseudo-labeling (semi-supervised) | 0.817 | 0.691 | 0.959 | 0.814 | 0.902 |
| Denoising pretraining | — | — | — | — | — |

## Verdict

The defect I expected to find is **not** there. The train/validation split is
performed at image level with a fixed seed, the held-out test set lives in a
separate directory, and the field-of-view mask is correctly applied when test
metrics are computed. There is no evidence of test-set leakage, and the headline
Dice figures are not inflated by it.

What the audit did find is different, and in one respect worse: the study's
**central contribution — that pseudo-labeling improves segmentation — is not
supported by the code that produced it.** Two independent defects (S1-2, S1-3)
each suffice to break the causal claim. Separately, every precision and recall
number in the thesis is an artifact of a one-line bug and measures nothing about
any model (S1-1).

The Dice and IoU figures themselves are probably honest, but they are not
reproducible and not comparable to published HRF results, because evaluation was
performed on unseeded random 128x128 crops rather than whole images (S2-1).

## Severity 1 — invalidates a reported result

### S1-1. Every reported precision and recall measures class balance, not the model

`tools.py:146` — `calculate_additional_metrics`:

```python
preds_flat = binarize_tensor(preds.argmax(1)).view(-1)
```

The model emits one channel, so `preds` has shape `(B, 1, H, W)`. `argmax` over
axis 1 — an axis of length 1 — returns index 0 for every pixel, always. The
prediction handed to `precision_score` and `recall_score` is therefore an
all-zero array, whatever the model produced.

With `average='weighted'` and an all-zero prediction, the two scores collapse to
a function of the positive-class fraction alone. Simulated at HRF-like vessel
densities:

| vessel fraction | precision | recall |
|---|---|---|
| 6% | 0.884 | 0.940 |
| **8%** | **0.847** | **0.920** |
| 10% | 0.810 | 0.900 |
| 12% | 0.775 | 0.880 |

The thesis reports precision 0.827-0.849 and recall 0.902-0.921 across four
models — matching the ~8-9% row, which is the vessel density of HRF. The
signature is unmistakable: **Dice varies by 11 points across these models while
precision varies by 2 and recall by 1.** Metrics that barely move while the
model changes substantially are not measuring the model.

*Impact:* all precision and recall values in Tables 3.1-3.6 must be withdrawn.
Dice, IoU and accuracy come from `calculate_metrics1`, which is correct, and are
unaffected by this defect.

### S1-2. The pseudo-label model was trained almost entirely in evaluation mode

`3/train-with-pseudo.py` — `model.train()` is called once at line 101, *before*
the epoch loop. `model.eval()` is called inside the loop at line 114 for
validation, and is never switched back:

```python
model.train()                    # line 101 — once, outside the loop
for epoch in range(50):
    for batch in combined_loader:
        ...                      # epochs 1-49 run here in eval mode
    model.eval()                 # line 114 — never reverted
```

From epoch 1 onward, all 49 remaining epochs of training ran with BatchNorm in
inference mode: running statistics frozen and used in place of batch statistics,
and no update to those statistics from the pseudo-labeled data.

*Impact:* the semi-supervised arm did not run the procedure the thesis
describes. The other two arms (`1/train.py`, `4/finetune-segmentation.py`)
correctly call `model.train()` inside the loop, so this affects only the
pseudo-labeling experiment — which is the thesis's contribution.

### S1-3. The pseudo-label improvement is confounded with four other changes

The thesis (p. 44) attributes the move from Dice 0.776 to 0.817 to pseudo-labeling.
Comparing `1/train.py` against `3/train-with-pseudo.py`, the pseudo-label arm also:

1. **starts from the baseline's trained checkpoint** (line 92) and trains 50
   further epochs, so it received ~150 epochs of training against the baseline's 100;
2. **changes the loss function** from `DiceLoss(mode='binary')` to `BCEWithLogitsLoss`;
3. **changes the learning rate** from 1e-2 to 1e-3;
4. **changes the validation split** from `test_size=0.15` to `test_size=0.2`, so
   the two arms select their best checkpoint against different data.

There is no control arm — the baseline continued for 50 more epochs under the
same loss, learning rate and schedule but *without* pseudo-labels. Without it,
none of the improvement can be assigned to pseudo-labels rather than to simply
training longer with a better-conditioned loss.

A further consequence of (2) and (4): "best validation loss" means Dice loss on
one validation set in the baseline and BCE loss on a different validation set in
the pseudo-label arm. The checkpoint-selection criterion is not comparable
between the arms being compared.

## Severity 2 — results are not reproducible or not comparable

### S2-1. Evaluation is on unseeded random 128x128 crops, not whole images

`test.py:70` constructs the test dataset with `augment_val=True`, which triggers
`RandomCrop((128, 128))` in `dataset.py:117`. Combined with
`__len__ = len(images) * 10`, each test image contributes 10 random crops, and
the crop coordinates are drawn from an unseeded global RNG.

Three consequences:

- **Not reproducible.** Two runs of `test.py` on the same checkpoint produce
  different numbers. No reported figure can be regenerated exactly.
- **Not comparable.** Published HRF results report Dice over the whole image
  within the field of view. A crop-averaged figure is a different quantity.
- **Systematically distorted, in both directions at once.** For a crop
  containing no vessel, `accuracy_score` returns 1.000 while
  `f1_score(average='binary')` returns 0.000 — a perfect score and a total
  failure for the same crop. Simulating HRF geometry after
  `AspectRatioPreservingResize(1024)`: 3.5% of random crops fall entirely
  outside the field of view and 32.7% are partly outside it, before counting
  in-FOV crops that happen to contain no vessel.

This means the reported accuracy is inflated and the reported Dice is likely
**pessimistic** — empty crops are scored as complete failures. The rebuild may
well produce a *higher* Dice than 0.819 under a correct protocol.

### S2-2. The validation set is re-randomised every epoch

The validation dataset uses the same `augment_val=True` random-crop path, so it
returns different crops on every pass. Checkpoint selection by "best validation
loss" is therefore performed against a target that moves each epoch; part of what
is being selected is a favourable draw of crops.

### S2-3. Accuracy is reported as a headline metric on a ~9% positive class

Predicting "background" everywhere scores roughly 0.91 on this data. The reported
0.960-0.967 conveys almost no information about vessel segmentation quality, yet
it appears in the abstract as evidence of performance.

### S2-4. No seeding outside the split

`train_test_split(random_state=42)` is seeded — the only seeded call in the
codebase. Weight initialisation, augmentation, crop coordinates and DataLoader
worker RNGs are all unseeded, so no run of any arm can be reproduced.

### S2-5. Metrics are averaged per batch, not per image

`test.py:30-43` accumulates per-batch means and divides by the batch count. With
`batch_size=16` and a partial final batch, images in the smaller batch carry more
weight. It also makes per-image variance — and therefore any confidence interval
— impossible to recover.

### S2-6. Thesis text and code disagree

The thesis (p. 43) specifies MultiStepLR milestones at 20, 40 and 60 epochs;
`3/train-with-pseudo.py:97` uses `milestones=[20, 30, 40]`. Whichever is correct,
the written method does not describe the executed one.

### S2-7. The thesis reports the final epoch; the code selects the best one

The thesis (p. 36) states that "the model's performance was rigorously evaluated
upon completion of the 100th epoch", and Table 3.1 is labelled *Performance
metrics at the 100th epoch*. The code does something else: `test.py` loads
`best_model_full_dice_ownmodel_new.pt`, the checkpoint saved at the lowest
validation loss, which is almost never the last epoch.

Unlike the other text-versus-code discrepancies, this one has a measured price.
The 2026 rebuild trained the same architecture on the same data for the same 100
epochs and logged whole-image validation Dice throughout:

| epoch | train loss | val Dice |
|---|---|---|
| 34 | 0.1729 | **0.8144** |
| 99 | 0.0873 | 0.7945 |

Over those 65 epochs the training loss halved while validation Dice fell two
points -- ordinary overfitting, caught only by checkpoint selection. So the two
descriptions of the same experiment differ by roughly **2 points of Dice**, and
a reader cannot tell from the thesis which number is on the page.

This finding comes from measurement rather than from reading the source, and it
is the reason the rebuild logs validation at a fixed interval and records the
selected epoch in every manifest.

## Severity 3 — methodological weaknesses

### S3-1. Pseudo-labels are filtered by vessel density against a hand-picked reference set

`3/filter-pseudo-new.py` keeps a pseudo-label if its white-pixel proportion falls
within mean ± 1.2·std of a set of "good pseudo-labels" that were **selected
manually by eye** (`good_labels_directory`). The acceptance region for the entire
semi-supervised experiment is defined by an undocumented, unrecorded human
judgement, which makes the arm unreproducible in principle.

The filter is also a proxy for *plausibility*, not correctness: a confidently
wrong mask with a typical amount of vessel passes, while a correct mask of an
unusually sparse retina is discarded.

### S3-2. Confidence is discarded before it can be used

`3/pseudolabels.py:34` writes `torch.sigmoid(output) > 0.5` to a binary PNG. All
per-pixel confidence is destroyed at generation time, which is precisely why
S3-1 has to reconstruct a quality signal from pixel counts. Confidence-based
filtering — the standard approach, and the subject of Phase 5 of the rebuild —
was not available because the information had already been thrown away.

### S3-3. Patch reconstruction has no overlap or blending

`reconstruct_image` pastes non-overlapping 128x128 patches side by side. Vessels
crossing a patch boundary are predicted from truncated context on both sides,
producing seams and breaks in exactly the thin structures that matter. Dice is
nearly blind to this; clDice is not, which is one reason the rebuild adds it.

### S3-4. Unlabeled loss is unweighted and un-ramped

Real and pseudo-labeled crops are mixed at a fixed ratio and enter
`BCEWithLogitsLoss` with equal weight from the first step. Standard
semi-supervised practice weights the unlabeled term by confidence and ramps it in
over training, so that early, unreliable pseudo-labels do not dominate.

### S3-5. The FOV mask is loaded during training but never used

`train.py:84` moves `masks` to the device and never references it again. The loss
is computed over the black border as well as the retina.

### S3-6. Learning rate of 1e-2 with Adam

Roughly two orders of magnitude above the usual setting for a U-Net. With
milestones at [20, 40, 60, 80] over 100 epochs, the early epochs are likely to
have been unstable. Worth testing rather than assuming.

### S3-7. Configuration is managed by commenting lines in and out

Model choice, loss and checkpoint paths are switched by editing source
(`train.py:50-56`, `test.py:52-57`, `pseudolabels.py:45-46`). Checkpoint
filenames such as `best_model_full_dice_ownmodel_new.pt` are the only record of
which configuration produced which weights. No result in the thesis can be traced
back to the exact code state that produced it.

### S3-8. Filename parsing works around a leaked repr

`3/filter-image-to-pseudo.py:6` recovers an image name with `split("'")[1]`,
because the pseudo-label filenames were built from a DataLoader batch and contain
a Python list repr. The bug was worked around rather than fixed.

## What the 2024 code got right

Stated plainly, because the review above is otherwise one-sided:

- Train/validation splitting is at **image** level with a fixed seed — the
  patch-level leakage that is the classic failure of this kind of project is
  genuinely absent.
- The test set is a physically separate directory, and no path in the code reads
  it during training or model selection.
- `calculate_metrics1` correctly restricts Dice, IoU and accuracy to the
  field-of-view mask.
- `test.py` correctly applies a sigmoid before thresholding.
- Augmentation is applied consistently to image, label and mask, with bilinear
  interpolation for the image and nearest-neighbour for the masks — the correct
  choice, and one that is often got wrong.

## Consequences for the rebuild

1. **HRF stays the primary dataset**, not DRIVE as originally planned, so the
   rebuild's numbers are directly comparable to 2024. DRIVE, CHASE_DB1 and STARE
   become out-of-distribution test sets.
2. **Evaluation is on whole images within the FOV**, seeded, per image, with
   bootstrap confidence intervals. Expect the corrected Dice to differ from
   0.819 in either direction.
3. **The semi-supervised comparison needs its missing control arm**: baseline
   trained for the same total epochs, same loss, same learning rate, same
   validation split, without pseudo-labels. Only then is the difference
   attributable to pseudo-labels.
4. **Pseudo-label filtering moves to a confidence criterion**, retaining the
   probability maps instead of thresholding them away — which makes the filter
   reproducible and connects it directly to the calibration work in Phase 5.
5. **Precision and recall are re-derived** from a correct implementation, and
   accuracy is dropped.
6. RFMiD as the unlabeled pool is a *different imaging distribution* from HRF.
   In 2024 this was incidental; the rebuild treats it as a deliberate
   distribution-shift axis, and it is a natural source for the OOD uncertainty
   experiment.

## Reproducibility of the rebuild

Stated here because it is the property the 2024 code most conspicuously lacked
(S2-4) -- and stated with its limits, because the first version of this section
overclaimed.

Two independent runs of the rebuilt baseline produced identical results to four
decimal places: the same selected epoch (34), the same validation Dice (0.8144),
and the same test Dice, clDice and AUC-PR (0.8030 / 0.8115 / 0.8862). Seeding
covers python, numpy, torch, CUDA and the DataLoader workers.

However, a later arm with a byte-for-byte identical configuration -- verified by
comparing the loaded config objects field by field -- reached 0.8072 rather than
0.8030. Two runs agreeing is therefore not proof that the pipeline is
deterministic, and this document should not have presented it as such.

The likely cause is that `torch.backends.cudnn.deterministic` does not cover
CUDA kernels which accumulate with `atomicAdd`, whose summation order varies
between launches. The backward pass of bilinear upsampling is one of them, and
this U-Net's decoder uses it at every stage; small differences then compound
over a hundred epochs. `torch.use_deterministic_algorithms` has since been
enabled, and the claim above will be re-tested by running one configuration
three times rather than twice.

Until that test is done, the honest statement is narrower: **the experiment is
fully specified and re-runnable -- config, seed, split membership and commit are
all recorded -- but bitwise determinism on GPU is not yet established.** The gap
between those two claims is exactly the sort of thing this audit exists to
catch, including in its own author.

## Method

Findings S1-1, S2-1 and the crop geometry figures were verified numerically
rather than asserted; the scripts are in `docs/audit-verification/`. Everything
else is a reading of the source, cross-checked against the thesis text.
