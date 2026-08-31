import numpy as np
import pytest

from rvu.metrics.bootstrap import bootstrap_ci, paired_bootstrap_diff
from rvu.metrics.segmentation import auc_pr, cl_dice, dice


def test_dice_is_one_for_a_perfect_match():
    m = np.zeros((10, 10), bool)
    m[2:8, 4] = True
    assert dice(m, m) == pytest.approx(1.0)


def test_dice_is_zero_for_disjoint_masks():
    a = np.zeros((10, 10), bool)
    b = np.zeros((10, 10), bool)
    a[0, :] = True
    b[9, :] = True
    assert dice(a, b) == pytest.approx(0.0)


def test_dice_half_overlap():
    a = np.zeros((4, 4), bool)
    b = np.zeros((4, 4), bool)
    a[:2] = True
    b[1:3] = True
    # |A|=8, |B|=8, |A&B|=4  ->  2*4/16
    assert dice(a, b) == pytest.approx(0.5)


def test_both_empty_scores_one_not_zero():
    e = np.zeros((5, 5), bool)
    assert dice(e, e) == 1.0
    assert cl_dice(e, e) == 1.0


def test_cldice_punishes_a_broken_vessel_harder_than_dice():
    """The point of clDice: severing a vessel costs few pixels but destroys
    connectivity. If this test ever fails, clDice has stopped earning its place.
    """
    truth = np.zeros((21, 21), bool)
    truth[10, 2:19] = True

    broken = truth.copy()
    broken[10, 10] = False  # one pixel removed, vessel now in two pieces

    assert dice(broken, truth) > 0.95
    assert cl_dice(broken, truth) < dice(broken, truth)


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError, match="shape mismatch"):
        dice(np.zeros((4, 4), bool), np.zeros((4, 5), bool))


def test_auc_pr_rewards_a_correct_ranking():
    target = np.zeros((8, 8), bool)
    target[3:5, :] = True
    good = np.where(target, 0.9, 0.1)
    bad = np.where(target, 0.1, 0.9)
    assert auc_pr(good, target) > auc_pr(bad, target)


def test_auc_pr_fov_mask_excludes_pixels():
    rng = np.random.default_rng(0)
    prob = rng.random((16, 16))
    target = np.zeros((16, 16), bool)
    target[4:8, 4:8] = True
    mask = np.zeros((16, 16), bool)
    mask[2:12, 2:12] = True
    assert auc_pr(prob, target, mask=mask) != auc_pr(prob, target)


def test_auc_pr_undefined_for_single_class():
    with pytest.raises(ValueError, match="single class"):
        auc_pr(np.zeros((4, 4)), np.zeros((4, 4), bool))


def test_bootstrap_interval_brackets_the_mean():
    scores = np.array([0.80, 0.82, 0.79, 0.85, 0.81, 0.78, 0.83])
    mean, lo, hi = bootstrap_ci(scores, n_resamples=2000, seed=0)
    assert lo < mean < hi
    assert mean == pytest.approx(scores.mean())


def test_bootstrap_is_deterministic_under_a_seed():
    s = np.array([0.1, 0.5, 0.9, 0.3])
    assert bootstrap_ci(s, seed=42) == bootstrap_ci(s, seed=42)


def test_identical_models_are_reported_as_indistinguishable():
    s = np.array([0.7, 0.8, 0.9, 0.6, 0.75])
    mean, lo, hi = paired_bootstrap_diff(s, s, n_resamples=2000, seed=0)
    assert mean == pytest.approx(0.0)
    assert lo <= 0.0 <= hi


def test_paired_diff_requires_equal_lengths():
    with pytest.raises(ValueError, match="equal-length"):
        paired_bootstrap_diff(np.array([0.1, 0.2]), np.array([0.1]))
