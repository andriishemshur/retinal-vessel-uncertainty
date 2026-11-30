"""Whole-image prediction by overlapping tiles.

The network trains on patches but must be evaluated on whole images (rule 2 in
CLAUDE.md). HRF images are 3504x2336, far too large for one forward pass on an
8 GB card, so inference tiles them.

Audit finding S3-3: the 2024 code pasted non-overlapping tiles edge to edge.
A vessel crossing a tile boundary is predicted from truncated context on both
sides, which leaves seams and breaks continuity -- and clDice, unlike Dice, is
sensitive to exactly that. Here tiles overlap and are blended with a raised
cosine window, so each pixel's prediction is dominated by the tile that saw it
furthest from an edge.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor, nn

FloatArray = npt.NDArray[np.float32]


def tile_positions(extent: int, tile: int, stride: int) -> list[int]:
    """Start offsets covering `extent`, with the last tile flush to the edge.

    Flushing the final tile against the edge rather than padding past it means
    no pixel is ever predicted from fabricated content.
    """
    if tile > extent:
        return [0]
    positions = list(range(0, extent - tile + 1, stride))
    if positions[-1] != extent - tile:
        positions.append(extent - tile)
    return positions


def _blend_window(tile: int) -> FloatArray:
    """A 2-D raised-cosine window, positive everywhere.

    Positive everywhere matters: a Hann window that reaches zero at the border
    would leave the image's outermost pixels with zero total weight, since no
    other tile covers them.
    """
    ramp = np.hanning(tile + 2)[1:-1].astype(np.float32)
    window: FloatArray = np.outer(ramp, ramp).astype(np.float32)
    return np.maximum(window, 1e-3, dtype=np.float32)


@torch.no_grad()
def predict_image(
    model: nn.Module,
    image: Tensor,
    *,
    tile: int = 512,
    overlap: float = 0.25,
    device: torch.device | str = "cpu",
    batch_size: int = 4,
) -> Tensor:
    """Predict per-pixel vessel probability for one whole image.

    Args:
        image: `(C, H, W)` float tensor, already normalised.
        overlap: fraction of a tile shared with its neighbour. 0.25 is enough to
            remove seams without quadrupling the compute.

    Returns:
        `(H, W)` float tensor of probabilities in [0, 1], on the CPU.

    The caller is responsible for the model's mode. This function does not call
    `model.eval()` -- Phase 5 deliberately runs it with dropout active, and a
    hidden mode change here would silently defeat that.
    """
    if image.ndim != 3:
        raise ValueError(f"expected a single (C, H, W) image, got shape {tuple(image.shape)}")
    if not 0.0 <= overlap < 1.0:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")

    device = torch.device(device)
    _, height, width = image.shape
    stride = max(1, round(tile * (1.0 - overlap)))
    ys = tile_positions(height, tile, stride)
    xs = tile_positions(width, tile, stride)

    window = torch.from_numpy(_blend_window(min(tile, height, width)))
    accum = torch.zeros((height, width), dtype=torch.float64)
    weight = torch.zeros((height, width), dtype=torch.float64)

    coords = [(y, x) for y in ys for x in xs]
    for start in range(0, len(coords), batch_size):
        chunk = coords[start : start + batch_size]
        patches = torch.stack(
            [image[:, y : y + tile, x : x + tile] for y, x in chunk]
        ).to(device)
        probs = torch.sigmoid(model(patches)).squeeze(1).float().cpu()

        for (y, x), prob in zip(chunk, probs, strict=True):
            h, w = prob.shape
            win = window[:h, :w]
            accum[y : y + h, x : x + w] += (prob * win).double()
            weight[y : y + h, x : x + w] += win.double()

    if not torch.all(weight > 0):
        raise RuntimeError("some pixels were never covered by a tile")
    return (accum / weight).float()
