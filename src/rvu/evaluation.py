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

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn

from rvu.data.hrf import HRFImage, load_label, load_mask, load_rgb
from rvu.data.preprocess import normalize
from rvu.inference import predict_image
from rvu.metrics.bootstrap import bootstrap_ci
from rvu.metrics.segmentation import auc_pr, cl_dice, dice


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
    """Score a model on whole images.

    The caller sets the model's mode. `evaluate` does not call `model.eval()`,
    for the same reason `predict_image` does not: Phase 5 evaluates ensembles and
    MC-Dropout passes, and a hidden mode change here would quietly disable them.
    """
    scores: list[ImageScore] = []
    for item in items:
        fov = load_mask(item)
        truth = load_label(item)
        image = normalize(load_rgb(item), fov)

        prob = predict_image(model, image, tile=tile, overlap=overlap, device=device).numpy()
        pred = (prob >= threshold) & fov
        truth_in_fov = truth & fov

        scores.append(
            ImageScore(
                image_id=item.image_id,
                group=item.group,
                dice=dice(pred, truth_in_fov),
                cl_dice=cl_dice(pred, truth_in_fov),
                auc_pr=auc_pr(prob.astype(np.float64), truth, mask=fov),
            )
        )

    result = EvaluationResult(per_image=scores)
    for name in ("dice", "cl_dice", "auc_pr"):
        values = np.array([getattr(s, name) for s in scores], dtype=float)
        mean, low, high = bootstrap_ci(values, seed=seed)
        result.summary[name] = {"mean": mean, "ci_low": low, "ci_high": high, "n": len(values)}
    return result


def format_summary(result: EvaluationResult) -> str:
    """A one-line-per-metric table with intervals, for logs and the write-up."""
    lines = [f"{'metric':<10} {'mean':>7}  95% CI"]
    for name, stats in result.summary.items():
        lines.append(
            f"{name:<10} {stats['mean']:>7.4f}  "
            f"[{stats['ci_low']:.4f}, {stats['ci_high']:.4f}]  n={int(stats['n'])}"
        )
    return "\n".join(lines)
