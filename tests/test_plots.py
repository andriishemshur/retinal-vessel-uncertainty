"""Figures render, are non-trivial, and survive the awkward inputs."""

import numpy as np

from rvu.plots import referral_plot, reliability_diagram
from rvu.uncertainty.calibration import reliability_curve
from rvu.uncertainty.referral import oracle_curve, referral_curve


def synthetic_curve(seed=0, sharpen=1.0):
    rng = np.random.default_rng(seed)
    prob = np.clip((rng.uniform(0, 1, 50_000) - 0.5) * sharpen + 0.5, 0.001, 0.999)
    truth = rng.uniform(0, 1, 50_000) < prob
    return reliability_curve(prob, truth, n_bins=15)


def test_reliability_diagram_writes_a_real_png(tmp_path):
    path = reliability_diagram(
        {"uncalibrated": synthetic_curve(sharpen=3.0), "after scaling": synthetic_curve()},
        tmp_path / "calibration.png",
    )
    assert path.exists()
    assert path.stat().st_size > 10_000, "a near-empty file means nothing was drawn"
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_reliability_diagram_handles_empty_bins(tmp_path):
    """A confident model leaves most bins empty; that must not break the plot."""
    prob = np.concatenate([np.full(1000, 0.01), np.full(1000, 0.99)])
    truth = np.concatenate([np.zeros(1000, bool), np.ones(1000, bool)])
    path = reliability_diagram(
        {"confident": reliability_curve(prob, truth, n_bins=20)}, tmp_path / "sparse.png"
    )
    assert path.exists()


def test_referral_plot_renders_several_curves(tmp_path):
    quality = [0.60, 0.70, 0.75, 0.80, 0.90]
    path = referral_plot(
        {
            "MC dropout": referral_curve(quality, [0.9, 0.5, 0.6, 0.3, 0.1]),
            "ensemble": referral_curve(quality, [0.9, 0.7, 0.5, 0.3, 0.1]),
            "oracle": oracle_curve(quality),
        },
        tmp_path / "referral.png",
    )
    assert path.exists()
    assert path.stat().st_size > 10_000


def test_referral_plot_accepts_a_single_curve(tmp_path):
    path = referral_plot(
        {"ensemble": referral_curve([0.7, 0.8], [0.4, 0.2])}, tmp_path / "one.png"
    )
    assert path.exists()


def test_pixel_referral_plot_renders(tmp_path):
    from rvu.plots import pixel_referral_plot

    curve = [
        {"review_fraction": f, "dice_guided": 0.81 + 3.0 * f, "dice_random": 0.81 + 0.9 * f}
        for f in (0.0, 0.005, 0.01, 0.02, 0.05)
    ]
    path = pixel_referral_plot(curve, tmp_path / "pixel.png")
    assert path.exists()
    assert path.stat().st_size > 10_000
