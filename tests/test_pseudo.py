"""Pseudo-labels with confidence — the fixes for audit findings S3-1, S3-2, S3-4."""

import itertools

import numpy as np
import pytest

from rvu.semisupervised.pseudo import (
    PseudoLabel,
    confidence_mask,
    coverage,
    load,
    ramp_up,
    save,
)


def test_confidence_is_distance_from_the_decision_boundary():
    p = PseudoLabel("x", np.array([[0.0, 0.5, 1.0, 0.75]], np.float32), np.ones((1, 4), bool))
    assert np.allclose(p.confidence, [1.0, 0.0, 1.0, 0.5])


def test_the_ambiguous_band_is_excluded_not_called_background():
    """The failure mode this guards against: an uncertain capillary pixel scored
    as background teaches the next model to erase capillaries."""
    prob = np.array([[0.05, 0.35, 0.5, 0.65, 0.95]], np.float32)
    mask = confidence_mask(prob, np.ones((1, 5), bool))
    assert mask.tolist() == [[True, False, False, False, True]]


def test_pixels_outside_the_fov_are_never_kept():
    prob = np.full((1, 4), 0.99, np.float32)
    fov = np.array([[True, True, False, False]])
    assert confidence_mask(prob, fov).tolist() == [[True, True, False, False]]


def test_coverage_reports_the_share_of_usable_pixels():
    prob = np.array([[0.05, 0.5, 0.95, 0.5]], np.float32)
    assert coverage(prob, np.ones((1, 4), bool)) == pytest.approx(0.5)


def test_an_empty_fov_is_rejected():
    with pytest.raises(ValueError, match="field-of-view mask is empty"):
        coverage(np.zeros((2, 2), np.float32), np.zeros((2, 2), bool))


def test_bad_band_bounds_are_rejected():
    with pytest.raises(ValueError, match="0 < low < high < 1"):
        confidence_mask(np.zeros((2, 2), np.float32), np.ones((2, 2), bool), low=0.9, high=0.2)


def test_the_ramp_starts_near_zero_and_reaches_one():
    assert ramp_up(0, 100) == pytest.approx(0.0, abs=0.01)
    assert ramp_up(15, 100) < 1.0
    assert ramp_up(30, 100) == pytest.approx(1.0)
    assert ramp_up(99, 100) == pytest.approx(1.0)


def test_the_ramp_never_decreases():
    values = [ramp_up(e, 100) for e in range(100)]
    assert all(b >= a for a, b in itertools.pairwise(values))


def test_a_pseudo_label_survives_a_round_trip(tmp_path):
    """float16 storage must not disturb a threshold decision."""
    rng = np.random.default_rng(0)
    original = PseudoLabel(
        "01_dr", rng.random((64, 48)).astype(np.float32), rng.random((64, 48)) > 0.3
    )
    restored = load(save(original, tmp_path))

    assert restored.image_id == "01_dr"
    assert restored.fov.shape == original.fov.shape
    assert np.array_equal(restored.fov, original.fov)
    assert np.allclose(restored.prob, original.prob, atol=1e-3)
    assert np.array_equal(
        confidence_mask(restored.prob, restored.fov),
        confidence_mask(original.prob, original.fov),
    )
