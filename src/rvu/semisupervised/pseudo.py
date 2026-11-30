"""Pseudo-labels that keep their confidence.

The 2024 pipeline did this (audit findings S3-1, S3-2, S3-4):

1. Predict the unlabeled images, threshold at 0.5, save a binary PNG. All
   per-pixel confidence is destroyed at this step.
2. Having thrown the confidence away, recover a quality signal from the only
   thing left -- the proportion of white pixels -- and keep masks whose vessel
   density falls near that of a set of pseudo-labels **selected by eye**.
3. Train on them at full weight from the first step.

Every part of that is fixed here. The probability map is stored as it is, so
confidence survives; filtering is a function of confidence rather than of a
human's impression; and the unlabeled term is both weighted per pixel and ramped
in over training, so early and unreliable pseudo-labels cannot dominate.

The filter is deliberately per **pixel**, not per image. A pseudo-label is
rarely wholly good or wholly bad: it is usually confident along the large
vessels and hopeless at the capillary ends. Discarding whole images throws away
the reliable majority of a mask to avoid its unreliable fringe.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float32]
BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class PseudoLabel:
    """A probability map for one unlabeled image, plus the FOV it was made in."""

    image_id: str
    prob: FloatArray
    fov: BoolArray

    @property
    def confidence(self) -> FloatArray:
        """Distance from the decision boundary, in [0, 1].

        0 at p = 0.5 and 1 at either extreme. This is the quantity the 2024
        pipeline discarded before it could be used.
        """
        out: FloatArray = (np.abs(self.prob.astype(np.float32) - 0.5) * 2.0).astype(np.float32)
        return out


def confidence_mask(
    prob: FloatArray, fov: BoolArray, *, low: float = 0.2, high: float = 0.8
) -> BoolArray:
    """Pixels confident enough to train on: outside the band `(low, high)`.

    Pixels inside the band are not labelled "background" -- they are excluded
    from the loss entirely. Treating an uncertain pixel as background is how a
    pseudo-labeling loop teaches itself to erase thin vessels, since the
    ambiguous pixels are overwhelmingly the capillaries.
    """
    if not 0.0 < low < high < 1.0:
        raise ValueError(f"need 0 < low < high < 1, got low={low}, high={high}")
    p = np.asarray(prob, dtype=np.float32)
    out: BoolArray = ((p <= low) | (p >= high)) & np.asarray(fov, dtype=bool)
    return out


def confidence_quantile_mask(
    prob: npt.NDArray[np.floating[Any]], fov: BoolArray, *, keep: float
) -> BoolArray:
    """Keep the most confident `keep` share of in-FOV pixels, per image.

    Fixed probability thresholds turned out to be a poor axis. A trained
    segmentation network's confidence is sharply bimodal: on the 12-image
    teacher, 97.3% of in-FOV pixels already sit outside the band (0.2, 0.8), so
    widening or narrowing that band moves a percent or two and two "different"
    filter settings run the same experiment twice.

    A quantile says what it does -- `keep=0.7` trains on the 70% of pixels the
    teacher is surest about, whatever probabilities that turns out to mean --
    and it adapts per image, so an unusually hard image contributes
    proportionally less instead of being dropped whole.

    It has a second property worth stating, because it removes a whole question:
    **this filter is invariant to calibration.** Temperature scaling is
    monotone, so it cannot reorder pixels by confidence and cannot move one
    across the 0.5 boundary. Calibrating the teacher before generating
    pseudo-labels would therefore change nothing here -- neither the hard labels
    nor which pixels are kept. Under a fixed probability band it would change
    both.
    """
    if not 0.0 < keep <= 1.0:
        raise ValueError(f"keep must be in (0, 1], got {keep}")
    mask = np.asarray(fov, dtype=bool)
    if not mask.any():
        raise ValueError("the field-of-view mask is empty")

    confidence = np.abs(np.asarray(prob, dtype=np.float32) - 0.5)
    if keep >= 1.0:
        return mask
    cutoff = float(np.quantile(confidence[mask], 1.0 - keep))
    out: BoolArray = (confidence >= cutoff) & mask
    return out


def coverage(prob: FloatArray, fov: BoolArray, *, low: float = 0.2, high: float = 0.8) -> float:
    """Share of in-FOV pixels the confidence filter keeps.

    Worth recording per image: a pseudo-label retaining 30% of its pixels is
    contributing something quite different from one retaining 95%, and the mean
    across the unlabeled pool is the honest measure of how much supervision the
    unlabeled data actually supplies.
    """
    mask = np.asarray(fov, dtype=bool)
    if not mask.any():
        raise ValueError("the field-of-view mask is empty")
    return float(confidence_mask(prob, mask, low=low, high=high)[mask].mean())


def ramp_up(epoch: int, total: int, *, fraction: float = 0.3) -> float:
    """Weight on the unlabeled loss, from 0 to 1 over the first `fraction` of training.

    A sigmoid ramp rather than a step. At the start the teacher's pseudo-labels
    reflect a model trained on a handful of images and are largely noise; giving
    them full weight immediately lets the student fit that noise before it has
    learned anything from the real labels. The 2024 arm used a fixed ratio from
    the first step, which is finding S3-4.
    """
    if total <= 0:
        raise ValueError("total must be positive")
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    length = max(1.0, fraction * total)
    if epoch >= length:
        return 1.0
    progress = np.clip(epoch / length, 0.0, 1.0)
    return float(np.exp(-5.0 * (1.0 - progress) ** 2))


def save(pseudo: PseudoLabel, directory: Path) -> Path:
    """Write one pseudo-label as compressed float16.

    float16 rather than float32: half the disk for a precision far finer than
    any threshold decision needs. And an array rather than a PNG, so nothing is
    quantised to 0/255 on the way out -- which is exactly how 2024 lost the
    confidence it later tried to reconstruct.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{pseudo.image_id}.npz"
    np.savez_compressed(
        path, prob=pseudo.prob.astype(np.float16), fov=np.packbits(pseudo.fov),
        shape=np.array(pseudo.fov.shape, dtype=np.int32),
    )
    return path


def load(path: Path) -> PseudoLabel:
    """Read a pseudo-label written by `save`."""
    with np.load(path) as data:
        shape = tuple(int(v) for v in data["shape"])
        fov = np.unpackbits(data["fov"], count=int(np.prod(shape))).astype(bool).reshape(shape)
        return PseudoLabel(
            image_id=path.stem, prob=data["prob"].astype(np.float32), fov=fov
        )
