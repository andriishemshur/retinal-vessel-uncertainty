"""A patch dataset backed by pseudo-labels instead of annotations.

It reuses `PatchDataset` wholesale and changes one thing: where the labels come
from and which pixels count. The loss mask -- called `fov` throughout the
pipeline -- becomes the field of view **intersected with the confidence mask**,
so ambiguous pixels are excluded from the loss without the loss function, the
sampler or the training loop needing to know that pseudo-labels exist at all.

That is deliberate. The 2024 semi-supervised arm was a separate training script
that drifted from the baseline in four ways nobody tracked (finding S1-3). Here
there is one loop, and the only difference between arms is which dataset it is
handed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from rvu.data.hrf import HRFImage, load_mask, load_rgb
from rvu.data.patches import PatchDataset, _Prepared
from rvu.data.preprocess import normalize
from rvu.semisupervised.pseudo import confidence_mask, load


class PseudoPatchDataset(PatchDataset):
    """Patches whose targets are a teacher's predictions, masked by confidence.

    Args:
        pseudo_dir: directory of `.npz` files written by `rvu pseudo-labels`.
        low, high: pixels whose predicted probability falls between these are
            dropped from the loss. Not labelled background -- dropped.
    """

    def __init__(
        self,
        items: list[HRFImage],
        pseudo_dir: Path,
        *,
        low: float = 0.2,
        high: float = 0.8,
        **kwargs: object,
    ) -> None:
        self._pseudo_dir = Path(pseudo_dir)
        self._low, self._high = low, high
        self.retained: dict[str, float] = {}
        super().__init__(items, **kwargs)  # type: ignore[arg-type]

    def _prepare(self, item: HRFImage) -> _Prepared:
        path = self._pseudo_dir / f"{item.image_id}.npz"
        if not path.exists():
            raise FileNotFoundError(
                f"no pseudo-label for {item.image_id} at {path}. Generate them with "
                "`rvu pseudo-labels` before training a semi-supervised arm."
            )
        pseudo = load(path)
        fov = load_mask(item)
        if pseudo.prob.shape != fov.shape:
            raise ValueError(
                f"pseudo-label for {item.image_id} is {pseudo.prob.shape}, "
                f"image is {fov.shape} -- it was generated for a different image"
            )

        usable = confidence_mask(pseudo.prob, fov, low=self._low, high=self._high)
        self.retained[item.image_id] = float(usable[fov].mean())

        return _Prepared(
            image=normalize(load_rgb(item), fov),
            label=torch.from_numpy((pseudo.prob >= 0.5).astype(np.float32))[None],
            # The loss mask, not the retina outline: confident pixels only.
            fov=torch.from_numpy(usable.astype(np.float32))[None],
        )

    @property
    def mean_retained(self) -> float:
        """Average share of in-FOV pixels the confidence filter kept.

        The honest measure of how much supervision the unlabeled pool actually
        supplies. A pool retaining 30% of its pixels is a different experiment
        from one retaining 95%, and reporting only the final Dice hides which
        one was run.
        """
        return float(np.mean(list(self.retained.values()))) if self.retained else 0.0
