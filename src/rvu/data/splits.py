"""Image-level dataset splitting.

Why this module exists as its own unit, with its own tests:

The most common defect in student segmentation code is *patch-level leakage*.
Images are cut into patches first, then the patches are shuffled and split.
Patches from the same fundus image -- frequently patches whose pixels literally
overlap -- end up in both train and validation. Validation then measures
memorisation rather than generalisation, and every number downstream is
inflated. This is a prime suspect for the 2024 thesis result and Phase 0 will
check for exactly this.

The rule enforced here: split at IMAGE level, before any patching, always.
`assert_disjoint` is called by the tests so a future refactor cannot quietly
reintroduce the bug.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Split:
    """One reproducible partition of image identifiers.

    `train_labeled` and `train_unlabeled` together form the training pool.
    Under the label-scarcity protocol only `train_labeled` has its masks read;
    `train_unlabeled` is what the semi-supervised methods in Phase 3 consume.
    """

    train_labeled: tuple[str, ...]
    train_unlabeled: tuple[str, ...]
    val: tuple[str, ...]
    seed: int

    @property
    def train_all(self) -> tuple[str, ...]:
        return self.train_labeled + self.train_unlabeled


def split_images(
    image_ids: list[str],
    *,
    val_fraction: float = 0.2,
    n_labeled: int | None = None,
    seed: int = 0,
) -> Split:
    """Partition image ids into a labeled train set, an unlabeled pool and a val set.

    Args:
        image_ids: identifiers of the training-side images. Never pass the
            official test set here -- it is held out entirely and touched once,
            at the end, by the evaluation entrypoint.
        val_fraction: share of images reserved for model selection.
        n_labeled: size of the labeled subset, for the label-efficiency curve
            (Phase 3 sweeps 5 / 10 / 20). `None` means every training image is
            labeled. Subsets are *nested*: the 5-image set is a subset of the
            10-image set, which is a subset of the 20-image set. Without
            nesting, a difference between two points on the curve could come
            from which images were drawn rather than from how many, and the
            curve would not be interpretable.
        seed: controls the shuffle. Recorded on the returned Split so the
            partition can be reproduced from the artefact alone.

    Raises:
        ValueError: on duplicate ids, an empty val set, or n_labeled larger
            than the training pool.
    """
    if len(set(image_ids)) != len(image_ids):
        raise ValueError("image_ids contains duplicates")
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")

    ordered = sorted(image_ids)  # sort first: input order must not affect the result
    rng = random.Random(seed)
    shuffled = ordered.copy()
    rng.shuffle(shuffled)

    n_val = max(1, round(len(shuffled) * val_fraction))
    if n_val >= len(shuffled):
        raise ValueError("val_fraction leaves no images for training")

    val = shuffled[:n_val]
    train_pool = shuffled[n_val:]

    if n_labeled is None:
        labeled, unlabeled = train_pool, []
    elif n_labeled > len(train_pool):
        raise ValueError(f"n_labeled={n_labeled} exceeds training pool of {len(train_pool)}")
    else:
        # train_pool is already in a fixed shuffled order, so taking a prefix
        # gives the nesting property for free.
        labeled, unlabeled = train_pool[:n_labeled], train_pool[n_labeled:]

    return Split(
        train_labeled=tuple(labeled),
        train_unlabeled=tuple(unlabeled),
        val=tuple(val),
        seed=seed,
    )


def assert_disjoint(split: Split) -> None:
    """Raise if any image appears in more than one part of the split."""
    parts = {
        "train_labeled": set(split.train_labeled),
        "train_unlabeled": set(split.train_unlabeled),
        "val": set(split.val),
    }
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = parts[a] & parts[b]
            if overlap:
                raise AssertionError(f"{a} and {b} share images: {sorted(overlap)}")
