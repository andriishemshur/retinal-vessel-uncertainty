"""Uncertainty on the metric itself.

DRIVE has 20 test images. A difference of one Dice point between two models is,
at that sample size, entirely compatible with noise. Reporting a bare mean
invites conclusions the data cannot support -- so every headline number in this
study carries a bootstrap interval, and model comparisons are made with the
paired test below rather than by eye.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.floating]


def bootstrap_ci(
    scores: FloatArray,
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile bootstrap over per-image scores.

    Returns:
        (mean, lower, upper) of the sampling distribution of the mean.
    """
    arr = np.asarray(scores, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("scores must be a non-empty 1-D array of per-image values")

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(means, [alpha, 1.0 - alpha])
    return float(arr.mean()), float(lower), float(upper)


def paired_bootstrap_diff(
    scores_a: FloatArray,
    scores_b: FloatArray,
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap the per-image difference A - B.

    Paired, because both models are scored on the same images: pairing removes
    image difficulty from the comparison and is far more sensitive than
    comparing two independent intervals. If the returned interval contains 0,
    the study reports the models as indistinguishable on this data -- and says
    so, rather than declaring a winner.
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired comparison requires equal-length score vectors")
    return bootstrap_ci(a - b, n_resamples=n_resamples, confidence=confidence, seed=seed)


def unpaired_bootstrap_diff(
    scores_a: FloatArray,
    scores_b: FloatArray,
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap the difference between two means of DIFFERENT images.

    The paired version above is the right tool for two models on the same test
    set. It is the wrong tool for two clinical groups: healthy and pathological
    retinas are different images, there is no pairing to exploit, and a group of
    four is resampled on its own.

    The interval this returns is wide, and that is the finding. With four images
    per group, a gap has to be enormous before the data can locate it.
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or a.size == 0 or b.size == 0:
        raise ValueError("both groups must be non-empty 1-D arrays of per-image values")

    rng = np.random.default_rng(seed)
    ia = rng.integers(0, a.size, size=(n_resamples, a.size))
    ib = rng.integers(0, b.size, size=(n_resamples, b.size))
    diffs = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(diffs, [alpha, 1.0 - alpha])
    return float(a.mean() - b.mean()), float(low), float(high)
