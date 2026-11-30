"""Phase 5 end to end: from checkpoints to the two figures and one JSON.

The order of operations is the whole point, so it is spelled out here rather
than left implicit in a CLI function:

1. Predict the VALIDATION images with an uncertainty estimator.
2. Fit the temperature on validation. Measure ECE before and after.
3. Calibrate the conformal band on validation, at the requested alpha.
4. Predict the TEST images once. Apply the already-fixed temperature.
5. Measure: test ECE, empirical conformal coverage, abstention rate, and the
   referral curve against its oracle.

Every parameter is fitted in step 2-3 and frozen before step 4. Test data is
touched exactly once, at the end, by code that cannot change any parameter.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn

from rvu.data.hrf import HRFImage, load_label, load_mask, load_rgb
from rvu.data.preprocess import normalize
from rvu.diagnostics import boundary_proximity
from rvu.metrics.segmentation import dice
from rvu.uncertainty.calibration import (
    apply_temperature,
    expected_calibration_error,
    fit_temperature,
    reliability_curve,
)
from rvu.uncertainty.conformal import calibrate, empirical_coverage, review_rates
from rvu.uncertainty.ensemble import (
    UncertainPrediction,
    ensemble_predict,
    mc_dropout_predict,
)
from rvu.uncertainty.pixel_referral import (
    pixel_referral_curve,
    random_referral_baseline,
    review_to_reach,
)
from rvu.uncertainty.referral import (
    area_under_referral_curve,
    oracle_curve,
    referral_curve,
    referral_significance,
)


@dataclass
class ImageUncertainty:
    image_id: str
    group: str
    dice: float
    entropy: float          # mean predictive entropy, no ground truth needed
    disagreement: float     # mean spread between members


@dataclass
class UncertaintyReport:
    estimator: str
    temperature: float
    alpha: float
    per_image: list[ImageUncertainty]
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimator": self.estimator,
            "temperature": self.temperature,
            "alpha": self.alpha,
            "per_image": [vars(row) for row in self.per_image],
            "summary": self.summary,
        }


def _predict(
    models: Sequence[nn.Module],
    item: HRFImage,
    *,
    estimator: str,
    device: torch.device | str,
    tile: int,
    overlap: float,
    n_samples: int,
    seed: int,
) -> tuple[UncertainPrediction, np.ndarray, np.ndarray]:
    fov = load_mask(item)
    image = normalize(load_rgb(item), fov)
    if estimator == "mc-dropout":
        prediction = mc_dropout_predict(
            models[0], image, n_samples=n_samples, device=device,
            tile=tile, overlap=overlap, seed=seed,
        )
    else:
        prediction = ensemble_predict(models, image, device=device, tile=tile, overlap=overlap)
    return prediction, load_label(item), fov


def build_report(
    models: Sequence[nn.Module],
    val_items: Sequence[HRFImage],
    test_items: Sequence[HRFImage],
    *,
    estimator: str,
    device: torch.device | str = "cuda",
    tile: int = 512,
    overlap: float = 0.25,
    threshold: float = 0.5,
    n_samples: int = 20,
    alpha: float = 0.05,
    seed: int = 0,
    max_calibration_pixels: int = 4_000_000,
    on_progress: Callable[[str, int, int], None] | None = None,
) -> tuple[UncertaintyReport, dict[str, Any]]:
    """Run the five steps above. Returns the report and the data the figures need.

    Args:
        on_progress: called as (stage, done, total). MC Dropout over one whole
            image is twenty tiled passes, so a run is tens of thousands of
            forward passes and tens of minutes; without a progress signal it is
            indistinguishable from a hang.
    """
    rng = np.random.default_rng(seed)

    def report_progress(stage: str, done: int, total: int) -> None:
        if on_progress is not None:
            on_progress(stage, done, total)

    # --- steps 1-3: everything that fits a parameter happens on validation ---
    val_prob: list[np.ndarray] = []
    val_truth: list[np.ndarray] = []
    report_progress("validation images", 0, len(val_items))
    for done, item in enumerate(val_items, start=1):
        prediction, truth, fov = _predict(
            models, item, estimator=estimator, device=device,
            tile=tile, overlap=overlap, n_samples=n_samples, seed=seed,
        )
        val_prob.append(prediction.mean[fov])
        val_truth.append(truth[fov])
        report_progress("validation images", done, len(val_items))

    flat_prob = np.concatenate(val_prob)
    flat_truth = np.concatenate(val_truth)
    # Subsample before fitting: a temperature scan over 30M pixels buys no
    # precision a few million do not already give, and costs minutes.
    if flat_prob.size > max_calibration_pixels:
        pick = rng.choice(flat_prob.size, max_calibration_pixels, replace=False)
        flat_prob, flat_truth = flat_prob[pick], flat_truth[pick]

    report_progress("fitting temperature", 0, 1)
    ece_before = expected_calibration_error(flat_prob, flat_truth)
    temperature = fit_temperature(flat_prob, flat_truth)
    val_scaled = apply_temperature(flat_prob, temperature)
    ece_after = expected_calibration_error(val_scaled, flat_truth)
    band = calibrate(val_scaled, flat_truth, alpha=alpha)
    report_progress("fitting temperature", 1, 1)

    figures: dict[str, Any] = {
        "reliability": {
            "uncalibrated": reliability_curve(flat_prob, flat_truth),
            "after scaling": reliability_curve(val_scaled, flat_truth),
        }
    }

    # --- steps 4-5: test data, once, with every parameter already frozen ---
    rows: list[ImageUncertainty] = []
    coverages: list[float] = []
    ambiguous: list[float] = []
    empty: list[float] = []
    guided_curves: list[list[float]] = []
    boundary_curves: list[list[float]] = []
    chance_curves: list[list[float]] = []
    guided_points: list[float] = []
    report_progress("test images", 0, len(test_items))
    for done, item in enumerate(test_items, start=1):
        prediction, truth, fov = _predict(
            models, item, estimator=estimator, device=device,
            tile=tile, overlap=overlap, n_samples=n_samples, seed=seed,
        )
        scaled = apply_temperature(prediction.mean, temperature)
        binary = (scaled >= threshold) & fov

        entropy = prediction.entropy
        rows.append(
            ImageUncertainty(
                image_id=item.image_id,
                group=item.group,
                dice=dice(binary, truth & fov),
                entropy=float(entropy[fov].mean()),
                disagreement=float(prediction.std[fov].mean()),
            )
        )
        coverages.append(empirical_coverage(scaled[fov], truth[fov], band))
        rates = review_rates(scaled, band, fov)
        ambiguous.append(rates.ambiguous)
        empty.append(rates.empty)

        # Pixel-level referral: five million decisions per image instead of one,
        # which is what makes this comparison resolvable at all.
        #
        # Three curves, not two. Random review is the weakest possible
        # comparator and beating it proves little: segmentation error
        # concentrates at boundaries, so "review the pixels nearest the
        # predicted outline" already does well without consulting the model's
        # confidence at all. Only a margin over THAT shows the uncertainty map
        # carries information the shape of the prediction does not.
        geometry = boundary_proximity(binary, fov)
        guided = pixel_referral_curve(scaled, truth, fov, entropy, threshold=threshold)
        boundary = pixel_referral_curve(scaled, truth, fov, geometry, threshold=threshold)
        chance = random_referral_baseline(scaled, truth, fov, threshold=threshold)
        guided_curves.append([point.dice for point in guided])
        boundary_curves.append([point.dice for point in boundary])
        chance_curves.append([point.dice for point in chance])
        guided_points = [point.review_fraction for point in guided]
        report_progress("test images", done, len(test_items))

    quality = [row.dice for row in rows]
    curves = {
        "entropy": referral_curve(quality, [row.entropy for row in rows]),
        "disagreement": referral_curve(quality, [row.disagreement for row in rows]),
        "oracle": oracle_curve(quality),
    }
    figures["referral"] = curves

    report = UncertaintyReport(
        estimator=estimator, temperature=temperature, alpha=alpha, per_image=rows
    )
    ceiling = area_under_referral_curve(curves["oracle"])
    floor = float(np.mean(quality))
    guided_mean = np.mean(np.array(guided_curves), axis=0)
    boundary_mean = np.mean(np.array(boundary_curves), axis=0)
    chance_mean = np.mean(np.array(chance_curves), axis=0)
    pixel_curve = [
        {
            "review_fraction": f,
            "dice_guided": float(g),
            "dice_boundary": float(b),
            "dice_random": float(c),
        }
        for f, g, b, c in zip(
            guided_points, guided_mean, boundary_mean, chance_mean, strict=True
        )
    ]
    from rvu.uncertainty.pixel_referral import PixelReferralPoint

    figures["pixel_referral"] = pixel_curve

    report.summary = {
        "val_ece_before": ece_before,
        "val_ece_after": ece_after,
        "conformal": {
            "alpha": alpha,
            "band_low": band.low,
            "band_high": band.high,
            "target_coverage": 1.0 - alpha,
            "empirical_coverage_mean": float(np.mean(coverages)),
            "ambiguous_rate_mean": float(np.mean(ambiguous)),
            "empty_set_rate_mean": float(np.mean(empty)),
            "review_rate_mean": float(np.mean(ambiguous) + np.mean(empty)),
        },
        "pixel_referral": {
            "curve": pixel_curve,
            "review_for_dice_0.90": review_to_reach(
                [PixelReferralPoint(row["review_fraction"], row["dice_guided"])
                 for row in pixel_curve], 0.90
            ),
            "review_for_dice_0.95": review_to_reach(
                [PixelReferralPoint(row["review_fraction"], row["dice_guided"])
                 for row in pixel_curve], 0.95
            ),
        },
        # With twelve test images the image-level curve has a null standard
        # deviation around 30%, so the observed value is reported next to that
        # null rather than on its own.
        "referral_significance": {
            "entropy": referral_significance(
                quality, [row.entropy for row in rows], seed=seed
            ),
            "disagreement": referral_significance(
                quality, [row.disagreement for row in rows], seed=seed
            ),
        },
        "referral": {
            name: {
                "area": area_under_referral_curve(points),
                # What fraction of the achievable gain this estimator captures.
                # Without the oracle, "uncertainty helps" is unfalsifiable.
                "fraction_of_oracle": (
                    (area_under_referral_curve(points) - floor) / (ceiling - floor)
                    if ceiling > floor else float("nan")
                ),
            }
            for name, points in curves.items()
        },
    }
    return report, figures
