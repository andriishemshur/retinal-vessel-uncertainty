"""Losses, restricted to the field of view.

Audit finding S3-5: the 2024 training loop loaded the FOV mask and never used
it, so the network spent capacity learning that the black border around the
retina is not a vessel. Every loss here is masked.

The default is Dice + BCE. Dice alone optimises overlap but gives a very weak
gradient when a prediction is nearly empty -- which is exactly the state a
vessel model starts in, with ~9% positives. BCE supplies gradient early; Dice
supplies the shape objective. The combination is standard for thin-structure
segmentation and is a deliberate default rather than the arbitrary
loss-per-experiment choice that confounded the 2024 comparison (finding S1-3).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


def masked_bce(logits: Tensor, target: Tensor, fov: Tensor) -> Tensor:
    """Binary cross-entropy averaged over in-FOV pixels only."""
    per_pixel = nn.functional.binary_cross_entropy_with_logits(
        logits, target, reduction="none"
    )
    denom = fov.sum().clamp_min(1.0)
    return (per_pixel * fov).sum() / denom


def masked_soft_dice(logits: Tensor, target: Tensor, fov: Tensor, eps: float = 1.0) -> Tensor:
    """Soft Dice loss over in-FOV pixels.

    Computed per sample and then averaged, not over the flattened batch: a
    batch-level Dice lets an image dense in vessels dominate the gradient of one
    that is sparse.
    """
    probs = torch.sigmoid(logits) * fov
    truth = target * fov
    dims = tuple(range(1, probs.ndim))
    intersection = (probs * truth).sum(dims)
    cardinality = probs.sum(dims) + truth.sum(dims)
    dice = (2.0 * intersection + eps) / (cardinality + eps)
    return 1.0 - dice.mean()


class MaskedDiceBCELoss(nn.Module):
    """`dice_weight * soft-Dice + (1 - dice_weight) * BCE`, both masked to the FOV."""

    def __init__(self, dice_weight: float = 0.5) -> None:
        super().__init__()
        if not 0.0 <= dice_weight <= 1.0:
            raise ValueError(f"dice_weight must be in [0, 1], got {dice_weight}")
        self.dice_weight = dice_weight

    def forward(self, logits: Tensor, target: Tensor, fov: Tensor) -> Tensor:
        dice = masked_soft_dice(logits, target, fov)
        bce = masked_bce(logits, target, fov)
        return self.dice_weight * dice + (1.0 - self.dice_weight) * bce
