"""Turning an HRF image into network input.

Normalisation is per image, standardising only over the pixels inside the field
of view. Two reasons:

- The black border is roughly a third of every frame. Including it in the mean
  and standard deviation makes both statistics mostly a function of how much
  border a given camera left, not of the retina.
- HRF, RFMiD and the out-of-distribution sets in Phase 5 come from different
  cameras with different exposure. Per-image standardisation removes most of
  that difference for free, which is the cheapest form of domain robustness
  available and matters when uncertainty is measured on shifted data.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from rvu.data.hrf import BoolArray, RgbArray


def normalize(image: RgbArray, fov: BoolArray) -> Tensor:
    """`(H, W, 3)` uint8 plus an FOV mask -> `(3, H, W)` float tensor.

    Each channel is standardised over in-FOV pixels only. Pixels outside the FOV
    are set to zero, i.e. to the in-FOV mean after standardisation, so they carry
    no signal rather than an extreme value the network would have to learn to
    ignore.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) image, got shape {image.shape}")
    if fov.shape != image.shape[:2]:
        raise ValueError(f"FOV shape {fov.shape} does not match image {image.shape[:2]}")
    if not fov.any():
        raise ValueError("the field-of-view mask is empty")

    arr = image.astype(np.float32) / 255.0
    inside = arr[fov]
    mean = inside.mean(axis=0)
    std = inside.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)          # a flat channel stays flat

    arr = (arr - mean) / std
    arr[~fov] = 0.0
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))
