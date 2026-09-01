"""Referral at the pixel level.

The image-level referral curve turned out to have no resolving power on this
data: with twelve test images, `fraction_of_oracle` has a null standard
deviation of 32%, so every estimator measured landed inside one standard
deviation of random ordering. The experiment could not answer the question it
was built for.

Pixels fix that. One HRF image contributes roughly five million in-FOV decisions
instead of one, so a difference between uncertainty-guided review and random
review is resolvable rather than swamped.

It is also the more honest deployment story. Nobody hands back a whole fundus
image because the model felt unsure; a reviewer corrects the *regions* it was
unsure about. The curve here answers exactly that: **what share of the image
must a human look at to reach a given quality**, which is the number a business
owner actually needs.

The convention: a referred pixel is assumed to be corrected, so it takes its
ground-truth value. That is an idealisation -- a human reviewer is not perfect
-- and it makes the curve an upper bound on what review buys. Stated here rather
than buried, because the alternative convention (dropping referred pixels from
the metric) produces a different and much flatter curve, and the two are easy to
confuse.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


@dataclass
class PixelReferralPoint:
    review_fraction: float   # share of in-FOV pixels sent to a human
    dice: float              # Dice of the corrected output


def pixel_referral_curve(
    prob: FloatArray,
    truth: BoolArray,
    fov: BoolArray,
    uncertainty: FloatArray,
    *,
    threshold: float = 0.5,
    fractions: Sequence[float] | None = None,
) -> list[PixelReferralPoint]:
    """Dice after a human corrects the most uncertain share of pixels.

    Computed incrementally from cumulative error counts rather than by
    re-thresholding the image at every step: correcting a pixel can only turn a
    false positive into a true negative or a false negative into a true
    positive, so one sort and two cumulative sums give the whole curve.
    """
    grid = list(fractions) if fractions is not None else [
        0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20
    ]
    mask = np.asarray(fov, dtype=bool)
    p = np.asarray(prob, dtype=float)[mask]
    y = np.asarray(truth, dtype=bool)[mask]
    u = np.asarray(uncertainty, dtype=float)[mask]
    if not (p.shape == y.shape == u.shape):
        raise ValueError("prob, truth and uncertainty must have the same shape")
    if p.size == 0:
        raise ValueError("the field-of-view mask is empty")

    predicted = p >= threshold
    false_positive = predicted & ~y
    false_negative = ~predicted & y
    tp0 = int((predicted & y).sum())
    fp0 = int(false_positive.sum())
    fn0 = int(false_negative.sum())

    order = np.argsort(-u, kind="stable")          # most uncertain first
    fixed_fp = np.concatenate([[0], np.cumsum(false_positive[order])])
    fixed_fn = np.concatenate([[0], np.cumsum(false_negative[order])])

    points: list[PixelReferralPoint] = []
    for fraction in grid:
        k = round(fraction * p.size)
        tp = tp0 + int(fixed_fn[k])
        fp = fp0 - int(fixed_fp[k])
        fn = fn0 - int(fixed_fn[k])
        denominator = 2 * tp + fp + fn
        points.append(
            PixelReferralPoint(
                review_fraction=fraction,
                dice=1.0 if denominator == 0 else 2.0 * tp / denominator,
            )
        )
    return points


def random_referral_baseline(
    prob: FloatArray,
    truth: BoolArray,
    fov: BoolArray,
    *,
    threshold: float = 0.5,
    fractions: Sequence[float] | None = None,
) -> list[PixelReferralPoint]:
    """The same curve when pixels are chosen at random -- the bar to clear.

    Computed in expectation rather than by sampling: reviewing a random share f
    of pixels corrects, on average, exactly f of the errors. An uncertainty
    estimate is only worth anything if it beats this line.
    """
    grid = list(fractions) if fractions is not None else [
        0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20
    ]
    mask = np.asarray(fov, dtype=bool)
    predicted = np.asarray(prob, dtype=float)[mask] >= threshold
    y = np.asarray(truth, dtype=bool)[mask]
    tp0 = float((predicted & y).sum())
    fp0 = float((predicted & ~y).sum())
    fn0 = float((~predicted & y).sum())

    points: list[PixelReferralPoint] = []
    for fraction in grid:
        tp = tp0 + fraction * fn0
        fp = fp0 * (1.0 - fraction)
        fn = fn0 * (1.0 - fraction)
        denominator = 2 * tp + fp + fn
        points.append(
            PixelReferralPoint(
                review_fraction=fraction,
                dice=1.0 if denominator == 0 else 2.0 * tp / denominator,
            )
        )
    return points


def review_to_reach(points: Sequence[PixelReferralPoint], target_dice: float) -> float | None:
    """Smallest reviewed share that reaches `target_dice`, or None if unreachable.

    This is the sentence the curve exists to produce: "reviewing 3% of the image
    lifts Dice from 0.81 to 0.90".
    """
    for point in sorted(points, key=lambda p: p.review_fraction):
        if point.dice >= target_dice:
            return point.review_fraction
    return None
