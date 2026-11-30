"""Is the model's confidence a probability, or just a number between 0 and 1?

A segmentation model that is accurate on average but confidently wrong where it
errs cannot be deployed: there is no way to decide which of its outputs to
trust. Calibration measures the gap between what the model claims and what
actually happens.

Everything here is restricted to the field of view. Including the black border
would put tens of millions of trivially-correct, confidently-background pixels
into the lowest bin and make any model look beautifully calibrated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

_EPS = 1e-7


@dataclass
class ReliabilityCurve:
    """Binned confidence against observed frequency."""

    bin_edges: FloatArray
    mean_predicted: FloatArray
    observed_frequency: FloatArray
    count: npt.NDArray[np.int64]

    @property
    def gap(self) -> FloatArray:
        """Signed miscalibration per bin: positive means overconfident."""
        return self.mean_predicted - self.observed_frequency


def reliability_curve(
    prob: FloatArray, truth: BoolArray, *, n_bins: int = 20
) -> ReliabilityCurve:
    """Bin predictions by confidence and compare each bin's claim with reality.

    A perfectly calibrated model puts 30% of the pixels it scores 0.3 on the
    vessel class. Bins are equal-width rather than equal-count so the curve can
    be read against the diagonal.
    """
    prob = np.asarray(prob, dtype=float).ravel()
    truth = np.asarray(truth, dtype=bool).ravel()
    if prob.shape != truth.shape:
        raise ValueError("prob and truth must have the same shape")
    if prob.size == 0:
        raise ValueError("no pixels to calibrate on")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    index = np.clip(np.digitize(prob, edges[1:-1], right=False), 0, n_bins - 1)

    mean_predicted = np.full(n_bins, np.nan)
    observed = np.full(n_bins, np.nan)
    count = np.zeros(n_bins, dtype=np.int64)
    for b in range(n_bins):
        selected = index == b
        count[b] = int(selected.sum())
        if count[b]:
            mean_predicted[b] = float(prob[selected].mean())
            observed[b] = float(truth[selected].mean())

    return ReliabilityCurve(
        bin_edges=edges,
        mean_predicted=mean_predicted,
        observed_frequency=observed,
        count=count,
    )


def expected_calibration_error(
    prob: FloatArray, truth: BoolArray, *, n_bins: int = 20
) -> float:
    """Count-weighted mean absolute gap between claimed and observed frequency.

    ECE is a summary and hides the shape of the miscalibration -- a model
    overconfident at the top and underconfident at the bottom can score well.
    Always read it next to the reliability curve, never instead of it.
    """
    curve = reliability_curve(prob, truth, n_bins=n_bins)
    populated = curve.count > 0
    weights = curve.count[populated] / curve.count.sum()
    return float(np.sum(weights * np.abs(curve.gap[populated])))


def fit_temperature(
    prob: FloatArray,
    truth: BoolArray,
    *,
    bounds: tuple[float, float] = (0.05, 20.0),
    steps: int = 400,
) -> float:
    """Find the temperature that minimises negative log-likelihood.

    Temperature scaling divides the logits by a single learned scalar. It cannot
    change which pixels rank above which, so **it changes calibration without
    changing Dice, clDice or AUC-PR at all** -- that invariance is the reason it
    is the standard first move, and a useful check that it was applied correctly.

    **Fit on validation only.** Fitting it on test is tuning on test.

    A scan over a log-spaced grid rather than gradient descent: one parameter,
    a smooth objective, and no optimiser state to get wrong.
    """
    logits = _to_logits(np.asarray(prob, dtype=float).ravel())
    target = np.asarray(truth, dtype=bool).ravel().astype(float)
    if logits.shape != target.shape:
        raise ValueError("prob and truth must have the same shape")

    grid = np.geomspace(bounds[0], bounds[1], steps)
    losses = [_bernoulli_nll(logits / t, target) for t in grid]
    return float(grid[int(np.argmin(losses))])


def apply_temperature(prob: FloatArray, temperature: float) -> FloatArray:
    """Rescale probabilities by a fitted temperature."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    scaled: FloatArray = _sigmoid(_to_logits(np.asarray(prob, dtype=float)) / temperature)
    return scaled


def _to_logits(prob: FloatArray) -> FloatArray:
    clipped = np.clip(prob, _EPS, 1.0 - _EPS)
    out: FloatArray = np.log(clipped / (1.0 - clipped))
    return out


def _sigmoid(z: FloatArray) -> FloatArray:
    out: FloatArray = np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))
    return out


def _bernoulli_nll(logits: FloatArray, target: FloatArray) -> float:
    # log(1 + exp(-|z|)) + max(z, 0) - z * y  -- the numerically stable form.
    stable = np.log1p(np.exp(-np.abs(logits))) + np.maximum(logits, 0.0)
    return float(np.mean(stable - logits * target))
