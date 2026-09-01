"""Calibration, referral and conformal prediction — all on synthetic data with
a known answer, so a failure means the code is wrong rather than the model."""

import numpy as np
import pytest

from rvu.uncertainty.calibration import (
    apply_temperature,
    expected_calibration_error,
    fit_temperature,
    reliability_curve,
)
from rvu.uncertainty.conformal import (
    abstention_rate,
    calibrate,
    empirical_coverage,
)
from rvu.uncertainty.referral import (
    area_under_referral_curve,
    image_uncertainty,
    oracle_curve,
    referral_curve,
)


def perfectly_calibrated(n=200_000, seed=0):
    """Probabilities that mean exactly what they say."""
    rng = np.random.default_rng(seed)
    prob = rng.uniform(0.0, 1.0, n)
    truth = rng.uniform(0.0, 1.0, n) < prob
    return prob, truth


# --- calibration ----------------------------------------------------------

def test_a_calibrated_model_has_near_zero_ece():
    prob, truth = perfectly_calibrated()
    assert expected_calibration_error(prob, truth) < 0.01


def test_an_overconfident_model_is_detected():
    """Push probabilities toward the extremes without changing their order."""
    prob, truth = perfectly_calibrated()
    overconfident = np.clip((prob - 0.5) * 3.0 + 0.5, 0.001, 0.999)
    assert expected_calibration_error(overconfident, truth) > 0.1


def test_reliability_curve_follows_the_diagonal_when_calibrated():
    curve = reliability_curve(*perfectly_calibrated(), n_bins=10)
    populated = curve.count > 0
    assert np.allclose(
        curve.mean_predicted[populated], curve.observed_frequency[populated], atol=0.02
    )


def test_temperature_scaling_repairs_overconfidence():
    prob, truth = perfectly_calibrated()
    overconfident = np.clip((prob - 0.5) * 3.0 + 0.5, 0.001, 0.999)
    before = expected_calibration_error(overconfident, truth)
    t = fit_temperature(overconfident, truth)
    after = expected_calibration_error(apply_temperature(overconfident, t), truth)
    assert t > 1.0, "an overconfident model needs a temperature above 1"
    assert after < before / 2


def test_temperature_scaling_preserves_the_ranking():
    """The reason it is the standard first move: calibration changes, Dice does not."""
    prob = np.array([0.1, 0.4, 0.5, 0.6, 0.9])
    scaled = apply_temperature(prob, 2.5)
    assert np.array_equal(np.argsort(prob), np.argsort(scaled))


# --- referral -------------------------------------------------------------

def test_useful_uncertainty_raises_quality_as_coverage_falls():
    quality = [0.60, 0.70, 0.80, 0.90]
    uncertainty = [0.9, 0.6, 0.3, 0.1]      # perfectly anti-correlated
    points = referral_curve(quality, uncertainty)
    by_coverage = {p.n_retained: p.mean_quality for p in points}
    assert by_coverage[4] == pytest.approx(0.75)
    assert by_coverage[2] == pytest.approx(0.85)
    assert by_coverage[1] == pytest.approx(0.90)


def test_uninformative_uncertainty_produces_a_flat_curve():
    """A flat curve is a real result: the uncertainty estimate carries nothing."""
    quality = [0.7, 0.7, 0.7, 0.7]
    points = referral_curve(quality, [0.1, 0.9, 0.5, 0.3])
    assert len({round(p.mean_quality, 6) for p in points}) == 1


def test_the_oracle_bounds_any_real_estimator():
    quality = [0.60, 0.70, 0.80, 0.90]
    real = area_under_referral_curve(referral_curve(quality, [0.5, 0.1, 0.9, 0.3]))
    ceiling = area_under_referral_curve(oracle_curve(quality))
    assert ceiling >= real


def test_entropy_is_highest_when_the_model_hedges():
    fov = np.ones((8, 8), bool)
    committed = np.full((8, 8), 0.99)
    hedging = np.full((8, 8), 0.5)
    assert image_uncertainty(hedging, fov) > image_uncertainty(committed, fov)


def test_entropy_ignores_pixels_outside_the_field_of_view():
    prob = np.full((8, 8), 0.5)
    prob[:, 4:] = 0.999          # confident, but outside the FOV
    fov = np.zeros((8, 8), bool)
    fov[:, :4] = True
    assert image_uncertainty(prob, fov) == pytest.approx(np.log(2), abs=1e-4)


# --- conformal ------------------------------------------------------------

def test_conformal_coverage_holds_on_fresh_data():
    cal_prob, cal_truth = perfectly_calibrated(seed=1)
    test_prob, test_truth = perfectly_calibrated(seed=2)
    band = calibrate(cal_prob, cal_truth, alpha=0.1)
    assert empirical_coverage(test_prob, test_truth, band) >= 0.9 - 0.01


def test_tighter_alpha_costs_more_abstention():
    prob, truth = perfectly_calibrated()
    fov = np.ones(prob.shape, bool)
    strict = abstention_rate(prob, calibrate(prob, truth, alpha=0.01), fov)
    loose = abstention_rate(prob, calibrate(prob, truth, alpha=0.20), fov)
    assert strict > loose, "a stronger guarantee must cost more referrals"


def test_a_confident_correct_model_abstains_almost_never():
    rng = np.random.default_rng(0)
    truth = rng.random(50_000) < 0.1
    prob = np.where(truth, 0.98, 0.02)
    band = calibrate(prob, truth, alpha=0.05)
    assert abstention_rate(prob, band, np.ones(prob.shape, bool)) < 0.01


def test_alpha_must_be_a_probability():
    prob, truth = perfectly_calibrated(n=100)
    with pytest.raises(ValueError, match="alpha"):
        calibrate(prob, truth, alpha=1.5)
