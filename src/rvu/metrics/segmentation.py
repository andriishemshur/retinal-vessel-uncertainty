"""Segmentation metrics, computed per image.

Two decisions worth defending, because both differ from the 2024 thesis:

1. **Per-image, not pooled.** Every metric here scores one image at a time; the
   study aggregates the resulting vector afterwards (see `rvu.metrics.bootstrap`).
   Pooling all pixels of all images into one confusion matrix lets large or
   easy images dominate, hides per-image variance, and makes a confidence
   interval impossible. A vector of 20 per-image scores is the unit of analysis.

2. **No accuracy.** Roughly 10% of pixels in a fundus image are vessel, so a
   model that predicts "background" everywhere scores ~90% accuracy. The 96.7%
   reported in 2024 is therefore close to uninformative and is dropped. Dice,
   clDice and AUC-PR all respond to the minority class.

`clDice` is included because Dice is blind to topology: a prediction can break
a vessel into disconnected fragments and lose very little Dice, while being
clinically useless. clDice scores the skeleton, so connectivity counts.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from skimage.morphology import skeletonize
from sklearn.metrics import average_precision_score

FloatArray = npt.NDArray[np.floating]
BoolArray = npt.NDArray[np.bool_]

EPS = 1e-7


def _validate(pred: np.ndarray, target: np.ndarray) -> None:
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: pred {pred.shape} vs target {target.shape}")
    if pred.ndim != 2:
        raise ValueError(f"expected a single 2-D image, got shape {pred.shape}")


def dice(pred: BoolArray, target: BoolArray) -> float:
    """Dice coefficient for one binarised image.

    Returns 1.0 for the degenerate case where both masks are empty: a model that
    correctly predicts "no vessel" on an empty ground truth is right, and
    returning 0.0 there would silently punish it.
    """
    _validate(pred, target)
    p, t = pred.astype(bool), target.astype(bool)
    denom = p.sum() + t.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * np.logical_and(p, t).sum() / denom)


def cl_dice(pred: BoolArray, target: BoolArray) -> float:
    """Centerline Dice -- the topology-aware counterpart of `dice`.

    Topological precision is the fraction of the predicted skeleton that falls
    inside the true mask; topological sensitivity is the fraction of the true
    skeleton inside the prediction. clDice is their harmonic mean, so breaking a
    vessel into fragments is penalised even when pixel overlap stays high.
    """
    _validate(pred, target)
    p, t = pred.astype(bool), target.astype(bool)
    if p.sum() == 0 and t.sum() == 0:
        return 1.0
    if p.sum() == 0 or t.sum() == 0:
        return 0.0

    skel_p = skeletonize(p)
    skel_t = skeletonize(t)
    t_prec = float(np.logical_and(skel_p, t).sum() / (skel_p.sum() + EPS))
    t_sens = float(np.logical_and(skel_t, p).sum() / (skel_t.sum() + EPS))
    if t_prec + t_sens == 0:
        return 0.0
    return float(2.0 * t_prec * t_sens / (t_prec + t_sens))


def auc_pr(prob: FloatArray, target: BoolArray, mask: BoolArray | None = None) -> float:
    """Area under the precision-recall curve, threshold-free.

    Dice and clDice both depend on where the threshold is put; AUC-PR judges the
    ranking of the probability map itself, which separates "the model scores
    vessels well" from "the threshold happens to be tuned nicely".

    Args:
        mask: optional field-of-view mask. DRIVE images sit on a black circular
            border that is trivially classified; scoring it inflates every
            number. Pass the FOV mask so those pixels are excluded.
    """
    _validate(prob, target)
    p, t = prob.ravel(), target.astype(bool).ravel()
    if mask is not None:
        _validate(prob, mask)
        keep = mask.astype(bool).ravel()
        p, t = p[keep], t[keep]
    if t.sum() == 0 or t.all():
        raise ValueError("AUC-PR is undefined when the target has a single class")
    return float(average_precision_score(t, p))
