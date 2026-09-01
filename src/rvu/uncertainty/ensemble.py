"""Where the uncertainty numbers come from.

Two estimators, both producing a mean probability map and a spread:

- **MC Dropout**: one trained model, many stochastic forward passes. Cheap --
  it needs one training run -- but it only samples the noise dropout injects,
  which is a narrow slice of what the model does not know.
- **Deep ensemble**: several models trained from different seeds. Consistently
  the stronger estimator, because independently trained models disagree about
  things a single model is uniformly confident about. It costs one training run
  per member.

Comparing them on the same referral curve is a real question with a real answer,
and the answer decides what a deployment should pay for.

Note what is deliberately absent: neither function calls `model.eval()` or
`model.train()` wholesale. Mode is set by the caller through
`models.factory.enable_mc_dropout`, which activates dropout while leaving
BatchNorm on its running statistics. Calling `model.train()` here would feed
inference batches into the BatchNorm statistics -- the mechanism behind audit
finding S1-2.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor, nn

from rvu.inference import predict_image
from rvu.models.factory import enable_mc_dropout

FloatArray = npt.NDArray[np.float64]


@dataclass
class UncertainPrediction:
    """A prediction with a spread attached."""

    mean: FloatArray          # (H, W) mean probability across members
    std: FloatArray           # (H, W) disagreement between members
    n_members: int

    @property
    def entropy(self) -> FloatArray:
        """Total predictive uncertainty of the averaged distribution."""
        p = np.clip(self.mean, 1e-7, 1.0 - 1e-7)
        out: FloatArray = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
        return out


def _combine(maps: list[Tensor]) -> UncertainPrediction:
    stacked = torch.stack(maps).double().numpy()
    return UncertainPrediction(
        mean=stacked.mean(axis=0),
        # ddof=1 for more than one member: with n samples of a random quantity
        # the population formula understates the spread, and n here is small.
        std=stacked.std(axis=0, ddof=1 if stacked.shape[0] > 1 else 0),
        n_members=stacked.shape[0],
    )


def mc_dropout_predict(
    model: nn.Module,
    image: Tensor,
    *,
    n_samples: int = 20,
    device: torch.device | str = "cpu",
    tile: int = 512,
    overlap: float = 0.25,
    seed: int = 0,
) -> UncertainPrediction:
    """Average `n_samples` stochastic passes over one whole image.

    Raises if the model has no active dropout: a silent fallback would return a
    zero-variance "uncertainty" map that looks like a confident model rather
    than like a bug.
    """
    if n_samples < 2:
        raise ValueError(f"MC Dropout needs at least 2 samples, got {n_samples}")

    model.eval()
    enable_mc_dropout(model)
    if not any(
        m.training for m in model.modules()
        if isinstance(m, nn.Dropout | nn.Dropout2d | nn.Dropout3d)
    ):
        raise RuntimeError(
            "this model has no dropout layers, so MC Dropout would return zero "
            "variance -- train an arm with model.dropout > 0"
        )

    torch.manual_seed(seed)
    maps = [
        predict_image(model, image, tile=tile, overlap=overlap, device=device)
        for _ in range(n_samples)
    ]
    return _combine(maps)


def ensemble_predict(
    models: Sequence[nn.Module],
    image: Tensor,
    *,
    device: torch.device | str = "cpu",
    tile: int = 512,
    overlap: float = 0.25,
) -> UncertainPrediction:
    """Average the predictions of independently trained models.

    Every member must have been trained on the same split. Mixing members whose
    training sets differ leaks training data into the evaluation of the others.
    """
    if len(models) < 2:
        raise ValueError(f"an ensemble needs at least 2 members, got {len(models)}")

    maps = []
    for model in models:
        model.eval()
        maps.append(predict_image(model, image, tile=tile, overlap=overlap, device=device))
    return _combine(maps)
