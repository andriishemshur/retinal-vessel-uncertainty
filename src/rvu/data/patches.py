"""Training-time patch sampling.

Patches exist only for training. Evaluation always runs on whole images
(CLAUDE.md rule 2) -- the 2024 study evaluated on random crops, which is audit
finding S2-1 and the reason its numbers cannot be compared with anything.

Sampling is biased toward the field of view. A uniformly placed patch on an HRF
frame lands entirely on the black border about 3.5% of the time and partly on it
a third of the time; those patches teach the network nothing except that most of
the world is black.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from rvu.data.hrf import HRFImage, load_label, load_mask, load_rgb
from rvu.data.preprocess import normalize


@dataclass
class _Prepared:
    image: Tensor      # (3, H, W) normalised
    label: Tensor      # (1, H, W) float 0/1
    fov: Tensor        # (1, H, W) float 0/1


class PatchDataset(Dataset[dict[str, Tensor]]):
    """Random patches from a fixed set of images, with flips and rotations.

    Images are loaded once into memory. HRF is 45 frames of about 24 MB each as
    float32, so a training split fits comfortably and the alternative -- decoding
    a 3504x2336 JPEG for every patch -- would leave the GPU waiting on the CPU.

    Args:
        items: the images this dataset may draw from. Pass only training images.
        patch_size: side of the square patch.
        patches_per_image: how many patches one epoch draws per image. This sets
            the epoch length; it is not a fixed list of patches.
        augment: flips and 90-degree rotations. Both are exact -- no
            interpolation, so labels stay crisp. The 2024 code used affine
            transforms with nearest-neighbour label interpolation, which
            thickens and thins vessels by up to a pixel.
    """

    def __init__(
        self,
        items: list[HRFImage],
        *,
        patch_size: int = 512,
        patches_per_image: int = 10,
        augment: bool = True,
        seed: int = 0,
    ) -> None:
        if not items:
            raise ValueError("PatchDataset needs at least one image")
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.augment = augment
        self._seed = seed
        self._prepared = [self._prepare(item) for item in items]
        self._ids = [item.image_id for item in items]

    def _prepare(self, item: HRFImage) -> _Prepared:
        """Load one image with its true label. Overridden for pseudo-labels.

        The `fov` field is the loss mask, not merely the retina outline. That
        distinction is what lets the pseudo-label subclass exclude low-confidence
        pixels without touching the loss or the sampler.
        """
        fov = load_mask(item)
        return _Prepared(
            image=normalize(load_rgb(item), fov),
            label=torch.from_numpy(load_label(item).astype(np.float32))[None],
            fov=torch.from_numpy(fov.astype(np.float32))[None],
        )

    def __len__(self) -> int:
        return len(self._prepared) * self.patches_per_image

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        prepared = self._prepared[index % len(self._prepared)]
        # Seed per item so a patch is reproducible from (seed, index) alone.
        rng = np.random.default_rng((self._seed, index))
        y, x = self._sample_origin(prepared.fov[0], rng)
        size = self.patch_size

        patch = {
            "image": prepared.image[:, y : y + size, x : x + size],
            "label": prepared.label[:, y : y + size, x : x + size],
            "fov": prepared.fov[:, y : y + size, x : x + size],
        }
        if self.augment:
            patch = self._augment(patch, rng)
        return patch

    def _sample_origin(self, fov: Tensor, rng: np.random.Generator) -> tuple[int, int]:
        """Place the patch so its centre lies inside the field of view."""
        height, width = fov.shape
        size = min(self.patch_size, height, width)
        for _ in range(32):
            y = int(rng.integers(0, max(1, height - size + 1)))
            x = int(rng.integers(0, max(1, width - size + 1)))
            if fov[y + size // 2, x + size // 2] > 0:
                return y, x
        return 0, 0   # a mask this sparse is degenerate; fail soft rather than hang

    @staticmethod
    def _augment(
        patch: dict[str, Tensor], rng: np.random.Generator
    ) -> dict[str, Tensor]:
        """Flips and 90-degree rotations only: exact, so labels stay pixel-crisp."""
        k = int(rng.integers(0, 4))
        flip = bool(rng.integers(0, 2))
        out: dict[str, Tensor] = {}
        for key, value in patch.items():
            value = torch.rot90(value, k, dims=(-2, -1))
            if flip:
                value = torch.flip(value, dims=(-1,))
            out[key] = value.contiguous()
        return out
