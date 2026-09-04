"""The checks that can invalidate the study's own conclusions."""

import numpy as np
import pytest

from rvu.diagnostics import (
    boundary_proximity,
    filter_composition,
    summarize,
    thin_vessel_share,
)


def test_boundary_proximity_peaks_at_the_edge_of_the_prediction():
    binary = np.zeros((20, 20), bool)
    binary[5:15, 5:15] = True
    fov = np.ones((20, 20), bool)

    proximity = boundary_proximity(binary, fov)
    edge = proximity[5, 10]          # just inside the boundary
    centre = proximity[10, 10]       # deep inside the block
    far = proximity[0, 0]            # far outside it
    assert edge > centre
    assert edge > far


def test_boundary_proximity_never_looks_at_probabilities():
    """The point of the baseline: geometry only, no model confidence."""
    binary = np.zeros((16, 16), bool)
    binary[4:12, 4:12] = True
    fov = np.ones((16, 16), bool)
    assert np.array_equal(
        boundary_proximity(binary, fov), boundary_proximity(binary.copy(), fov)
    )


def test_boundary_proximity_is_zero_outside_the_fov():
    binary = np.ones((10, 10), bool)
    fov = np.zeros((10, 10), bool)
    fov[:5] = True
    assert (boundary_proximity(binary, fov)[5:] == 0.0).all()


def test_thin_vessel_share_reports_the_composition_of_what_is_kept():
    truth = np.zeros((10, 10), bool)
    truth[0] = True                       # 10% vessel
    fov = np.ones((10, 10), bool)

    assert thin_vessel_share(np.ones((10, 10), bool), truth, fov) == pytest.approx(0.1)
    # a filter that keeps only the vessel-free rows drops the share to zero
    keep = np.zeros((10, 10), bool)
    keep[5:] = True
    assert thin_vessel_share(keep, truth, fov) == pytest.approx(0.0)


def test_thin_vessel_share_of_an_empty_mask_is_zero_not_an_error():
    truth = np.ones((4, 4), bool)
    assert thin_vessel_share(np.zeros((4, 4), bool), truth, np.ones((4, 4), bool)) == 0.0


def test_summarize_reports_spread():
    stats = summarize([0.90, 0.92, 0.94])
    assert stats["mean"] == pytest.approx(0.92)
    assert stats["min"] == 0.90
    assert stats["max"] == 0.94
    assert stats["sd"] > 0


def test_filter_composition_reports_what_an_edge_seeking_filter_discards():
    # A thick vessel through the middle. Confidence is certain in the interior
    # and in the background, and ambiguous exactly at the two vessel edges --
    # which is the shape a real network's confidence actually takes.
    fov = np.ones((32, 32), bool)
    truth = np.zeros((32, 32), bool)
    truth[12:20, :] = True

    prob = np.full((32, 32), 0.02)
    prob[12:20, :] = 0.98
    prob[[12, 19], :] = 0.55          # the two boundary rows are the doubtful ones

    comp = filter_composition(prob, truth, fov, keep=0.9)

    assert 0.85 <= comp.keep_fraction <= 0.95
    # the 10% thrown away is overwhelmingly vessel boundary, not background
    assert comp.boundary_share_discarded > 0.9
    assert comp.vessel_share_discarded > comp.vessel_share_kept
    # and the centreline, being certain, survives untouched
    assert comp.skeleton_recall_kept == 1.0
    # 8 rows of vessel, 2 of them boundary -> three quarters of the vessel survives
    assert comp.vessel_recall_kept == pytest.approx(0.75)
