"""Pixel-level referral, on synthetic images with a known answer."""

import itertools

import numpy as np
import pytest

from rvu.metrics.segmentation import dice
from rvu.uncertainty.pixel_referral import (
    pixel_referral_curve,
    random_referral_baseline,
    review_to_reach,
)


def synthetic(seed=0, shape=(400, 500), vessel_share=0.09):
    """A model that is confident and usually right, hedging where it errs.

    Two-dimensional because the segmentation metrics score images, not vectors.
    """
    rng = np.random.default_rng(seed)
    truth = rng.random(shape) < vessel_share
    prob = np.where(truth, rng.beta(5, 2, shape), rng.beta(1.5, 10, shape))
    fov = np.ones(shape, bool)
    safe = np.clip(prob, 1e-7, 1 - 1e-7)
    entropy = -(safe * np.log(safe) + (1 - safe) * np.log(1 - safe))
    return prob, truth, fov, entropy


def test_zero_review_reproduces_the_plain_dice():
    prob, truth, fov, entropy = synthetic()
    curve = pixel_referral_curve(prob, truth, fov, entropy)
    assert curve[0].review_fraction == 0.0
    assert curve[0].dice == pytest.approx(dice((prob >= 0.5) & fov, truth & fov), abs=1e-9)


def test_the_curve_only_rises():
    prob, truth, fov, entropy = synthetic()
    values = [p.dice for p in pixel_referral_curve(prob, truth, fov, entropy)]
    assert all(b >= a - 1e-12 for a, b in itertools.pairwise(values))


def test_uncertainty_guided_review_beats_random_review():
    """The whole justification for computing an uncertainty map at all."""
    prob, truth, fov, entropy = synthetic()
    guided = pixel_referral_curve(prob, truth, fov, entropy)
    chance = random_referral_baseline(prob, truth, fov)
    for a, b in zip(guided[1:], chance[1:], strict=True):
        assert a.dice > b.dice, f"guided review lost to chance at {a.review_fraction:.1%}"


def test_an_uninformative_map_matches_the_random_baseline():
    """A guard against reading a rising curve as evidence: it rises regardless."""
    prob, truth, fov, _ = synthetic()
    noise = np.random.default_rng(1).random(prob.shape)
    guided = pixel_referral_curve(prob, truth, fov, noise)
    chance = random_referral_baseline(prob, truth, fov)
    for a, b in zip(guided[1:], chance[1:], strict=True):
        assert a.dice == pytest.approx(b.dice, abs=0.01)


def test_reviewing_everything_gives_a_perfect_result():
    prob, truth, fov, entropy = synthetic()
    curve = pixel_referral_curve(prob, truth, fov, entropy, fractions=[1.0])
    assert curve[0].dice == pytest.approx(1.0)


def test_review_to_reach_finds_the_first_sufficient_share():
    prob, truth, fov, entropy = synthetic()
    curve = pixel_referral_curve(prob, truth, fov, entropy)
    share = review_to_reach(curve, 0.95)
    assert share is not None and 0.0 < share <= 0.20
    assert review_to_reach(curve, 1.01) is None


def test_the_fov_mask_is_respected():
    prob, truth, fov, entropy = synthetic(shape=(40, 50))
    fov = fov.copy()
    fov[20:] = False
    curve = pixel_referral_curve(prob, truth, fov, entropy, fractions=[0.0])
    expected = dice((prob >= 0.5) & fov, truth & fov)
    assert curve[0].dice == pytest.approx(expected, abs=1e-9)
