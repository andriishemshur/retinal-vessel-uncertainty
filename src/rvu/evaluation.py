"""Whole-image evaluation.

This is the module the whole project is arranged around, so it is worth being
explicit about what it does differently from 2024:

- It predicts whole images, never crops (finding S2-1).
- It scores each image separately and keeps the vector of per-image scores
  (finding S2-5), so a bootstrap interval is possible at all.
- It restricts every metric to the field of view.
- It reports Dice, clDice and AUC-PR, and no accuracy (finding S2-3).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from rvu.data.hrf import HRFImage, load_label, load_mask, load_rgb
from rvu.data.preprocess import normalize
from rvu.inference import predict_image
from rvu.metrics.bootstrap import bootstrap_ci
from rvu.metrics.segmentation import auc_pr, cl_dice, dice


@dataclass
class Prediction:
    """One image's probability map, kept alongside its ground truth.

    Separating prediction from scoring matters for threshold selection: the
    forward pass over a whole 3504x2336 image is expensive, thresholding it is
    free. Predict once, then sweep.
    """

    item: HRFImage
    prob: npt.NDArray[np.float32]
    truth: npt.NDArray[np.bool_]
    fov: npt.NDArray[np.bool_]


@dataclass
class ImageScore:
    image_id: str
    group: str
    dice: float
    cl_dice: float
    auc_pr: float


@dataclass
class EvaluationResult:
    """Per-image scores plus their bootstrap summaries."""

    per_image: list[ImageScore]
    summary: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "per_image": [vars(s) for s in self.per_image],
            "summary": self.summary,
        }

    @property
    def mean_dice(self) -> float:
        return float(np.mean([s.dice for s in self.per_image]))


def predict_all(
    model: nn.Module,
    items: Sequence[HRFImage],
    *,
    device: torch.device | str = "cpu",
    tile: int = 512,
    overlap: float = 0.25,
) -> list[Prediction]:
    """Run whole-image inference over a set of images.

    The caller sets the model's mode. This does not call `model.eval()`, for the
    same reason `predict_image` does not: Phase 5 evaluates ensembles and
    MC-Dropout passes, and a hidden mode change here would quietly disable them.
    """
    out: list[Prediction] = []
    for item in items:
        fov = load_mask(item)
        image = normalize(load_rgb(item), fov)
        prob = predict_image(model, image, tile=tile, overlap=overlap, device=device).numpy()
        out.append(Prediction(item=item, prob=prob, truth=load_label(item), fov=fov))
    return out


def score(
    predictions: Sequence[Prediction], *, threshold: float = 0.5, seed: int = 0
) -> EvaluationResult:
    """Turn probability maps into per-image scores and bootstrap summaries."""
    scores: list[ImageScore] = []
    for pred in predictions:
        binary = (pred.prob >= threshold) & pred.fov
        truth_in_fov = pred.truth & pred.fov
        scores.append(
            ImageScore(
                image_id=pred.item.image_id,
                group=pred.item.group,
                dice=dice(binary, truth_in_fov),
                cl_dice=cl_dice(binary, truth_in_fov),
                auc_pr=auc_pr(pred.prob.astype(np.float64), pred.truth, mask=pred.fov),
            )
        )

    result = EvaluationResult(per_image=scores)
    for name in ("dice", "cl_dice", "auc_pr"):
        values = np.array([getattr(s, name) for s in scores], dtype=float)
        mean, low, high = bootstrap_ci(values, seed=seed)
        result.summary[name] = {"mean": mean, "ci_low": low, "ci_high": high, "n": len(values)}
    return result


def select_threshold(
    predictions: Sequence[Prediction],
    *,
    thresholds: Sequence[float] | None = None,
    seed: int = 0,
) -> tuple[float, list[dict[str, float]]]:
    """Choose the decision threshold that maximises mean Dice.

    **Only ever call this on the validation set.** Choosing a threshold on the
    test set is precisely the kind of tuning-on-test that makes a reported number
    meaningless, and it is the easiest such mistake to make by accident, because
    the code path looks identical.

    A threshold is worth choosing at all because AUC-PR (0.886 on the baseline)
    sits well above thresholded Dice (0.803): the model ranks pixels better than
    the arbitrary 0.5 cut converts into a decision.

    Returns:
        The best threshold and the full sweep, so the choice is auditable rather
        than an unexplained constant in a config file.
    """
    default_grid = [round(0.05 * i, 2) for i in range(1, 20)]
    grid = list(thresholds) if thresholds is not None else default_grid
    sweep: list[dict[str, float]] = []
    for threshold in grid:
        result = score(predictions, threshold=threshold, seed=seed)
        sweep.append({"threshold": threshold, "mean_dice": result.mean_dice})
    best = max(sweep, key=lambda row: row["mean_dice"])
    return float(best["threshold"]), sweep


def evaluate(
    model: nn.Module,
    items: list[HRFImage],
    *,
    device: torch.device | str = "cpu",
    tile: int = 512,
    overlap: float = 0.25,
    threshold: float = 0.5,
    seed: int = 0,
) -> EvaluationResult:
    """Predict and score in one call, for when the threshold is already fixed."""
    predictions = predict_all(model, items, device=device, tile=tile, overlap=overlap)
    return score(predictions, threshold=threshold, seed=seed)


def format_summary(result: EvaluationResult) -> str:
    """A one-line-per-metric table with intervals, for logs and the write-up."""
    lines = [f"{'metric':<10} {'mean':>7}  95% CI"]
    for name, stats in result.summary.items():
        lines.append(
            f"{name:<10} {stats['mean']:>7.4f}  "
            f"[{stats['ci_low']:.4f}, {stats['ci_high']:.4f}]  n={int(stats['n'])}"
        )
    return "\n".join(lines)
