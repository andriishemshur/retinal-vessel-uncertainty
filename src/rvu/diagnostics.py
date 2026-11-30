"""Checks that can invalidate this project's own conclusions.

Each one exists because a reviewer identified a way the results might mean
nothing, and each is cheap enough that there is no excuse for not running it.

None of them needs a trained model except by way of its predictions, and two
need no model at all -- they ask whether the *measurement* can support the
claims, independently of what was measured.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import ndimage
from skimage.morphology import dilation, disk, erosion

from rvu.data.hrf import HRFImage, load_label, load_mask
from rvu.metrics.segmentation import cl_dice, dice

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


# --- 1. how much Dice does a one-pixel annotation ambiguity move? ----------


@dataclass
class AnnotationNoise:
    image_id: str
    group: str
    dilated: float      # Dice(GT, GT grown by one pixel)
    eroded: float       # Dice(GT, GT shrunk by one pixel)
    jittered: float     # Dice(GT, GT shifted one pixel diagonally)


def annotation_noise(items: Sequence[HRFImage]) -> list[AnnotationNoise]:
    """Dice between the ground truth and one-pixel perturbations of itself.

    HRF ships a single annotator, so no inter-observer agreement can be
    measured. This is the substitute: a lower bound on annotation ambiguity.

    Why it matters. Published inter-observer Dice on retinal vessels is around
    0.79-0.80 -- roughly where every arm in this study sits. If moving the
    annotation by one pixel costs more Dice than the gap between two arms, then
    that gap is measuring agreement with one annotator's hand, not segmentation
    quality, and no amount of statistical machinery rescues it.
    """
    out: list[AnnotationNoise] = []
    for item in items:
        fov = load_mask(item)
        truth = load_label(item) & fov
        shifted = np.roll(np.roll(truth, 1, axis=0), 1, axis=1) & fov
        out.append(
            AnnotationNoise(
                image_id=item.image_id,
                group=item.group,
                dilated=dice(dilation(truth, disk(1)) & fov, truth),
                eroded=dice(erosion(truth, disk(1)) & fov, truth),
                jittered=dice(shifted, truth),
            )
        )
    return out


# --- 2. is the group gap just a difference in how much vessel there is? ----


@dataclass
class Prevalence:
    image_id: str
    group: str
    vessel_fraction: float     # share of in-FOV pixels annotated as vessel
    skeleton_fraction: float   # share that is vessel centreline -- thin-vessel proxy


def vessel_prevalence(items: Sequence[HRFImage]) -> list[Prevalence]:
    """Share of in-FOV pixels annotated as vessel, per image.

    Dice and AUC-PR are both prevalence-dependent -- AUC-PR's baseline *is* the
    positive rate -- so the second cannot corroborate the first against a
    prevalence-driven explanation. The README claimed it could. If the healthy
    and pathological groups differ in vessel fraction, the 8-point gap between
    them may be an artefact of that rather than evidence that disease is harder
    to segment.

    The skeleton fraction is reported alongside because a retina can hold the
    same vessel area in fewer, thicker vessels; the ratio of the two says
    something about how much of the annotation is thin structure.
    """
    from skimage.morphology import skeletonize

    out: list[Prevalence] = []
    for item in items:
        fov = load_mask(item)
        truth = load_label(item) & fov
        denom = float(fov.sum())
        out.append(
            Prevalence(
                image_id=item.image_id,
                group=item.group,
                vessel_fraction=float(truth.sum()) / denom,
                skeleton_fraction=float(skeletonize(truth).sum()) / denom,
            )
        )
    return out


# --- 3. does an uncertainty map beat "look near the boundary"? -------------


def boundary_proximity(binary: BoolArray, fov: BoolArray) -> FloatArray:
    """A competing uncertainty map that uses no uncertainty at all.

    Distance to the nearest edge of the predicted mask, inverted so that near
    the boundary reads as uncertain. Pure geometry: it never sees the model's
    probabilities, only where it drew its outline.

    This is the baseline the referral experiment should have had from the start.
    Segmentation error concentrates at boundaries, so a curve that beats
    *random* pixel selection may be demonstrating nothing more than that. Only a
    margin over this baseline shows the probability map carries information that
    the shape of the prediction does not already give away.
    """
    mask = np.asarray(fov, dtype=bool)
    inside = np.asarray(binary, dtype=bool)
    # Distance to the nearest pixel of the other class, on both sides.
    distance = np.where(
        inside,
        ndimage.distance_transform_edt(inside),
        ndimage.distance_transform_edt(~inside),
    )
    out: FloatArray = np.where(mask, 1.0 / (1.0 + distance.astype(np.float64)), 0.0)
    return out


def thin_vessel_share(binary: BoolArray, truth: BoolArray, fov: BoolArray) -> float:
    """Share of the retained pixels that are annotated vessel.

    Used to diagnose what a confidence filter actually keeps. If filtering drops
    the vessel share from ~9% toward ~3%, it is discarding the thin structures
    that carry the only signal a student could learn -- which would explain,
    mechanically, why filtering removed the semi-supervised benefit instead of
    merely failing to help.
    """
    mask = np.asarray(binary, dtype=bool) & np.asarray(fov, dtype=bool)
    if not mask.any():
        return 0.0
    return float((np.asarray(truth, dtype=bool) & mask).sum() / mask.sum())


def summarize(values: Sequence[float]) -> dict[str, float]:
    """mean / sd / min / max, for the report tables."""
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def cl_dice_noise(items: Sequence[HRFImage]) -> list[float]:
    """The same one-pixel perturbation, scored with clDice.

    Reported separately because clDice is topology-sensitive and a one-pixel
    erosion can sever thin vessels outright -- so the annotation-noise floor is
    expected to be far worse here than for Dice, and any clDice comparison
    between arms has to clear that larger bar.
    """
    out: list[float] = []
    for item in items:
        fov = load_mask(item)
        truth = load_label(item) & fov
        out.append(cl_dice(erosion(truth, disk(1)) & fov, truth))
    return out


# --- 4. does the ranking of arms survive a plausible annotation? -----------


def perturbed_truth(truth: BoolArray, fov: BoolArray, mode: str) -> BoolArray:
    """The ground truth as a slightly different-but-equally-defensible annotator
    might have drawn it.

    A one-pixel move of the boundary costs about 0.12 Dice on this data, twelve
    times the entire spread of arms in the study. That does not by itself
    invalidate the comparisons -- every arm is scored against the same target,
    so a systematic bias in the target can cancel. What it does mean is that the
    *ranking* has to be shown to survive, rather than assumed to.
    """
    mask: BoolArray = np.asarray(fov, dtype=bool)
    base: BoolArray = np.asarray(truth, dtype=bool) & mask
    if mode == "as-is":
        return base
    if mode in ("grown", "shrunk"):
        op = dilation if mode == "grown" else erosion
        changed: BoolArray = np.asarray(op(base, disk(1)), dtype=bool)
        return changed & mask
    raise ValueError(f"unknown perturbation {mode!r}")


# --- 5. what does the confidence filter actually throw away? --------------


@dataclass
class FilterComposition:
    """What a confidence filter keeps and what it discards, by structure."""

    keep_fraction: float
    vessel_share_kept: float        # of the kept pixels, how many are vessel
    vessel_share_discarded: float   # of the discarded pixels, how many are vessel
    vessel_recall_kept: float       # share of ALL vessel pixels that survive
    skeleton_recall_kept: float     # share of the vessel CENTRELINE that survives
    boundary_share_discarded: float # of discarded pixels, how many sit on a vessel edge


def filter_composition(
    prob: npt.NDArray[np.floating[Any]], truth: BoolArray, fov: BoolArray, *, keep: float
) -> FilterComposition:
    """Diagnose a confidence filter by what it removes, not by what it scores.

    The semi-supervised arms showed that filtering pseudo-labels by confidence
    destroys their benefit. Three independent lines of work report the same
    thing and name the mechanism: discarding uncertain pixels breaks spatial
    continuity, because the uncertain pixels are the boundaries and the thin
    branches -- which is the only structure a student has left to learn.

    This turns that from a quoted explanation into a measured one. If the
    discarded set is disproportionately vessel centreline and vessel edge, the
    mechanism is demonstrated on this data rather than borrowed.
    """
    from skimage.morphology import skeletonize

    from rvu.semisupervised.pseudo import confidence_quantile_mask

    mask = np.asarray(fov, dtype=bool)
    vessel = np.asarray(truth, dtype=bool) & mask
    kept = confidence_quantile_mask(prob, mask, keep=keep)
    discarded = mask & ~kept

    skeleton = skeletonize(vessel)
    edge = vessel & ~erosion(vessel, disk(1))

    def share(subset: BoolArray, of: BoolArray) -> float:
        return float((subset & of).sum() / of.sum()) if of.any() else 0.0

    return FilterComposition(
        keep_fraction=float(kept[mask].mean()),
        vessel_share_kept=share(vessel, kept),
        vessel_share_discarded=share(vessel, discarded),
        vessel_recall_kept=share(kept, vessel),
        skeleton_recall_kept=share(kept, skeleton),
        boundary_share_discarded=share(edge, discarded),
    )
