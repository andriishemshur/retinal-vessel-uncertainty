"""SAM 2, zero-shot, with the two controls that make the answer mean something.

A promptable segmentation model can be made to look arbitrarily bad by prompting
it badly, so a bare "SAM 2 scores 0.1 on vessels" is not evidence of anything.
Two controls remove both escape routes:

**An oracle over its own proposals.** SAM 2 is run in segment-everything mode and
allowed to produce as many region proposals as it likes. Ground truth then picks
the subset of those proposals that maximises Dice. No prompting strategy that
exists can beat a selection made with the answer in hand, so the oracle score is
an upper bound on what *any* prompt could have extracted. If the bound is low,
the vessel tree is not among the things this model proposes, and that conclusion
does not depend on prompt engineering at all.

**A resolution ceiling.** SAM 2's image encoder works at roughly 1024 px, while
HRF is 3504x2336, so its output must be upsampled. Vessels are one to eleven
pixels wide, and that alone could sink the score. So the ground truth is put
through exactly the same round trip -- downsampled to the encoder's resolution
and upsampled back -- and scored against itself. That number is the best any
model could do at this resolution. The gap between it and the oracle is the part
that is actually about SAM 2.

Selection is greedy over proposals ordered by precision, adding while Dice
improves. That is exact for disjoint proposals and a close approximation
otherwise, and it is monotone in the right direction: it can only understate the
oracle, never inflate it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from PIL import Image

from rvu.data.hrf import HRFImage, load_label, load_mask, load_rgb
from rvu.metrics.segmentation import dice

BoolArray = npt.NDArray[np.bool_]
FloatArray = npt.NDArray[np.float32]


@dataclass
class ZeroShotResult:
    image_id: str
    n_raw: int                  # what SAM 2 returned, before anything was dropped
    n_proposals: int            # what survived the field-of-view mask
    best_single: float          # the best one proposal on its own
    oracle_union: float         # the best subset, chosen with the answer in hand
    resolution_ceiling: float   # ground truth through the same round trip


def _resize_bool(array: BoolArray, shape: tuple[int, int]) -> BoolArray:
    image = Image.fromarray(array.astype(np.uint8) * 255)
    resized = image.resize((shape[1], shape[0]), resample=Image.Resampling.BILINEAR)
    return np.asarray(resized) >= 128


def propose(
    image: npt.NDArray[np.uint8],
    *,
    weights: str,
    imgsz: int,
    shape: tuple[int, int],
    points_stride: int = 32,
    crop_n_layers: int = 0,
) -> list[BoolArray]:
    """Every region SAM 2 proposes for this image, at the image's own resolution.

    Ultralytics returns masks already scaled back to the source image, but that
    is a property of its postprocessing rather than a promise, so anything that
    comes back at another size is resized here instead of being broadcast
    against the ground truth and failing -- or worse, not failing.

    The array is handed over in BGR channel order: ultralytics treats a numpy
    source as an OpenCV image, and on fundus photographs, where almost all the
    signal is in one channel, feeding RGB would not error, it would just quietly
    be a different experiment.
    """
    try:
        from ultralytics import SAM
    except ImportError as error:  # pragma: no cover - depends on an optional extra
        raise RuntimeError(
            "SAM 2 needs the `ultralytics` package: uv sync --extra sam"
        ) from error

    model = SAM(weights)
    results = model(
        np.ascontiguousarray(image[..., ::-1]),
        imgsz=imgsz,
        verbose=False,
        points_stride=points_stride,
        crop_n_layers=crop_n_layers,
    )
    masks = results[0].masks
    if masks is None:
        return []

    out: list[BoolArray] = []
    for raw in masks.data.cpu().numpy():
        mask = np.asarray(raw, dtype=bool)
        out.append(mask if mask.shape == shape else _resize_bool(mask, shape))
    return out


def oracle_subset(proposals: Sequence[BoolArray], truth: BoolArray) -> BoolArray:
    """The subset of proposals that maximises Dice, chosen with the truth in hand.

    Ordered by precision rather than searched exhaustively: with a few hundred
    proposals the exhaustive search is 2^n, and the greedy order is optimal
    whenever the proposals do not overlap. Where they do overlap this understates
    the true optimum, which is the safe direction for an upper bound.
    """
    if not proposals:
        return np.zeros_like(truth)

    def precision(mask: BoolArray) -> float:
        size = int(mask.sum())
        return float((mask & truth).sum() / size) if size else 0.0

    union = np.zeros_like(truth)
    best = 0.0
    for mask in sorted(proposals, key=precision, reverse=True):
        candidate = union | mask
        value = dice(candidate, truth)
        if value <= best:
            break
        union, best = candidate, value
    return union


def evaluate_image(
    item: HRFImage,
    *,
    weights: str,
    imgsz: int,
    points_stride: int = 32,
    crop_n_layers: int = 0,
) -> tuple[ZeroShotResult, FloatArray]:
    """Score one image, and return the oracle mask at full resolution."""
    full_fov = load_mask(item)
    full_truth = load_label(item) & full_fov

    shape = full_truth.shape
    raw = propose(
        load_rgb(item),
        weights=weights,
        imgsz=imgsz,
        shape=shape,
        points_stride=points_stride,
        crop_n_layers=crop_n_layers,
    )
    proposals = [p for p in (m & full_fov for m in raw) if p.any()]

    union = oracle_subset(proposals, full_truth)

    # The ceiling is measured on the ground truth, not on SAM 2's output: put the
    # annotation through the same downsample-to-the-encoder-and-back trip and
    # score it against itself. Whatever it loses, no model working at that
    # resolution can keep.
    height, width = shape
    scale = imgsz / max(height, width)
    small = (max(1, round(height * scale)), max(1, round(width * scale)))
    round_tripped = _resize_bool(_resize_bool(full_truth, small), shape) & full_fov

    result = ZeroShotResult(
        image_id=item.image_id,
        n_raw=len(raw),
        n_proposals=len(proposals),
        best_single=max((dice(p, full_truth) for p in proposals), default=0.0),
        oracle_union=dice(union, full_truth),
        resolution_ceiling=dice(round_tripped, full_truth),
    )
    return result, union.astype(np.float32)
