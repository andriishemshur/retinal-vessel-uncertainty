"""The two figures this study argues with.

Both are static PNGs for the write-up, so identity is never carried by colour
alone: every series gets a direct label at its end and a distinct dash pattern.
The palette is a validated categorical set (blue / orange / aqua, worst adjacent
CVD separation dE 9.2 under deuteranopia).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display on the training machine

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from rvu.uncertainty.calibration import ReliabilityCurve
from rvu.uncertainty.referral import ReferralPoint

SERIES = ("#2a78d6", "#eb6834", "#1baf7a")
INK = "#0b0b0b"
MUTED = "#8a8985"
SURFACE = "#fcfcfb"
DASHES = ((), (6, 2), (1, 2))


def _style(ax: Axes) -> None:
    """Recessive axes and grid: the data is the only assertive thing on the page."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=MUTED, alpha=0.18, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    for label in (*ax.get_xticklabels(), *ax.get_yticklabels()):
        label.set_color(INK)


def reliability_diagram(
    curves: dict[str, ReliabilityCurve], path: Path, *, title: str = "Calibration"
) -> Path:
    """Confidence against observed frequency, over a bin-count panel.

    The lower panel is not decoration. A reliability curve is read as deviation
    from the diagonal, and a bin holding forty pixels deviates freely; without
    the counts a reader cannot tell which deviations mean anything.
    """
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(6.5, 6.0), height_ratios=(3, 1), sharex=True,
        gridspec_kw={"hspace": 0.08},
    )
    fig.patch.set_facecolor(SURFACE)

    top.plot([0, 1], [0, 1], color=MUTED, linewidth=1.2, dashes=(2, 3), zorder=1)
    top.annotate(
        "perfect calibration", xy=(0.62, 0.62), xytext=(0.66, 0.50),
        color=MUTED, fontsize=8.5,
        arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.8},
    )

    for i, (name, curve) in enumerate(curves.items()):
        keep = curve.count > 0
        x, y = curve.mean_predicted[keep], curve.observed_frequency[keep]
        colour = SERIES[i % len(SERIES)]
        top.plot(x, y, color=colour, linewidth=2.0, dashes=DASHES[i % len(DASHES)], zorder=3)
        top.plot(x, y, "o", color=colour, markersize=4.5, zorder=4)
        top.annotate(
            name, xy=(x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
            color=colour, fontsize=9.5, va="center", fontweight="bold",
        )
        centres = (curve.bin_edges[:-1] + curve.bin_edges[1:]) / 2
        bottom.plot(
            centres[keep], curve.count[keep], color=colour, linewidth=1.6,
            dashes=DASHES[i % len(DASHES)],
        )

    top.set_ylabel("observed frequency of vessel", color=INK, fontsize=10)
    top.set_title(title, color=INK, fontsize=12, loc="left", pad=12)
    top.set_xlim(0, 1.14)
    top.set_ylim(0, 1)
    bottom.set_yscale("log")
    bottom.set_ylabel("pixels", color=INK, fontsize=10)
    bottom.set_xlabel("predicted probability", color=INK, fontsize=10)
    for ax in (top, bottom):
        _style(ax)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def referral_plot(
    curves: dict[str, Sequence[ReferralPoint]],
    path: Path,
    *,
    title: str = "Quality against automated coverage",
) -> Path:
    """Quality of the retained set as the least confident images are referred away.

    A curve that rises to the left is the model demonstrating it knows where it
    is weak. A flat one means the uncertainty estimate carries no information --
    which is a finding, not a failed plot.
    """
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    fig.patch.set_facecolor(SURFACE)

    # Curves converge at full coverage and separate at the left, so labels go on
    # the left end -- and are staggered vertically, because two estimators that
    # agree about which image is worst share that endpoint exactly.
    n_curves = len(curves)
    for i, (name, points) in enumerate(curves.items()):
        ordered = sorted(points, key=lambda p: p.coverage)
        x = np.array([p.coverage for p in ordered])
        y = np.array([p.mean_quality for p in ordered])
        colour = MUTED if name.lower().startswith("oracle") else SERIES[i % len(SERIES)]
        ax.plot(x, y, color=colour, linewidth=2.0, dashes=DASHES[i % len(DASHES)], zorder=3)
        ax.plot(x, y, "o", color=colour, markersize=4.5, zorder=4)
        stagger = (i - (n_curves - 1) / 2) * 13.0
        ax.annotate(
            name, xy=(x[0], y[0]), xytext=(-8, stagger), textcoords="offset points",
            color=colour, fontsize=9.5, ha="right", va="center", fontweight="bold",
        )

    ax.set_xlabel("fraction of images handled automatically", color=INK, fontsize=10)
    ax.set_ylabel("mean Dice on the retained images", color=INK, fontsize=10)
    ax.set_title(title, color=INK, fontsize=12, loc="left", pad=12)
    lowest = min(min(p.coverage for p in points) for points in curves.values())
    ax.set_xlim(lowest - 0.30, 1.04)
    _style(ax)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def pixel_referral_plot(
    curve: list[dict[str, float]],
    path: Path,
    *,
    title: str = "Quality against human review",
) -> Path:
    """Dice after a reviewer corrects the most uncertain share of each image.

    Plotted against two baselines. Random review, because this curve rises
    whatever the uncertainty map contains -- correcting pixels at random
    improves Dice too. And review nearest the predicted outline, because
    segmentation error concentrates at boundaries and that heuristic needs no
    uncertainty estimate at all. Only a margin over the second is evidence that
    the probability map carries information the prediction's shape does not.
    """
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    fig.patch.set_facecolor(SURFACE)

    x = np.array([row["review_fraction"] for row in curve]) * 100.0
    series = [("dice_guided", "uncertainty-guided", SERIES[0])]
    if any("dice_boundary" in row for row in curve):
        series.append(("dice_boundary", "nearest the outline", SERIES[1]))
    series.append(("dice_random", "random review", MUTED))
    for i, (key, name, colour) in enumerate(series):
        y = np.array([row[key] for row in curve])
        ax.plot(x, y, color=colour, linewidth=2.0, dashes=DASHES[i % len(DASHES)], zorder=3)
        ax.plot(x, y, "o", color=colour, markersize=4.5, zorder=4)
        ax.annotate(
            name, xy=(x[-1], y[-1]), xytext=(8, 0), textcoords="offset points",
            color=colour, fontsize=9.5, va="center", fontweight="bold",
        )

    ax.set_xlabel("share of the image reviewed by a human (%)", color=INK, fontsize=10)
    ax.set_ylabel("Dice of the corrected output", color=INK, fontsize=10)
    ax.set_title(title, color=INK, fontsize=12, loc="left", pad=12)
    ax.set_xlim(-0.5, x[-1] * 1.45)
    _style(ax)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path
