"""How much of the workload can be automated, and at what quality?

This is the module the job description is really asking about: not "how good is
the model" but "how do you decide which outputs to trust, and how do you say so
out loud".

The output is a referral curve. Sort images by the model's own uncertainty, hand
the least confident ones to a specialist, and plot the quality of what remains
against the fraction retained. A useful curve rises as coverage falls -- that is
the model demonstrating it knows where it is weak. A flat curve means the
uncertainty estimate carries no information, which is a result worth reporting
rather than hiding.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


@dataclass
class ReferralPoint:
    coverage: float          # fraction of images handled automatically
    n_retained: int
    mean_quality: float      # mean metric over the retained images
    threshold: float         # uncertainty cut-off that produces this coverage


def image_uncertainty(prob: FloatArray, fov: BoolArray) -> float:
    """Mean predictive entropy over in-FOV pixels.

    Entropy peaks at p = 0.5 and vanishes at both extremes, so this rises when
    the model hedges and falls when it commits -- in either direction. It needs
    no ground truth, which is what makes it usable at inference time.

    The field-of-view restriction is not cosmetic: the black border is a third
    of the frame and is predicted with near-zero entropy, so including it would
    compress every image's score toward zero and flatten the ranking.
    """
    values = np.clip(np.asarray(prob, dtype=float)[np.asarray(fov, dtype=bool)], 1e-7, 1 - 1e-7)
    if values.size == 0:
        raise ValueError("the field-of-view mask is empty")
    entropy = -(values * np.log(values) + (1.0 - values) * np.log(1.0 - values))
    return float(entropy.mean())


def referral_curve(
    quality: Sequence[float], uncertainty: Sequence[float]
) -> list[ReferralPoint]:
    """Quality of the retained set as the most uncertain images are referred away.

    Args:
        quality: per-image metric, higher is better.
        uncertainty: per-image uncertainty, higher means less confident.

    Returns:
        One point per coverage level from all images down to a single one,
        ordered from full coverage to least.
    """
    q = np.asarray(quality, dtype=float)
    u = np.asarray(uncertainty, dtype=float)
    if q.shape != u.shape:
        raise ValueError("quality and uncertainty must have the same length")
    if q.size == 0:
        raise ValueError("nothing to refer")

    order = np.argsort(u, kind="stable")     # most confident first
    points: list[ReferralPoint] = []
    for keep in range(q.size, 0, -1):
        retained = order[:keep]
        points.append(
            ReferralPoint(
                coverage=keep / q.size,
                n_retained=keep,
                mean_quality=float(q[retained].mean()),
                threshold=float(u[order[keep - 1]]),
            )
        )
    return points


def area_under_referral_curve(points: Sequence[ReferralPoint]) -> float:
    """Mean quality across coverage levels -- one number for comparing curves.

    Like any area summary it hides shape; read it beside the curve. Its use here
    is to compare *uncertainty estimators* on a fixed model, where the quality
    values are identical and only their ordering changes.
    """
    if not points:
        raise ValueError("no referral points")
    ordered = sorted(points, key=lambda p: p.coverage)
    x = np.array([p.coverage for p in ordered])
    y = np.array([p.mean_quality for p in ordered])
    if x.size == 1:
        return float(y[0])
    return float(np.trapezoid(y, x) / (x[-1] - x[0]))


def referral_significance(
    quality: Sequence[float],
    uncertainty: Sequence[float],
    *,
    n_permutations: int = 20_000,
    seed: int = 0,
) -> dict[str, float]:
    """Where the observed referral gain sits among random orderings of the same images.

    This is the check that decides whether a referral result may be interpreted
    at all. With twelve test images the curve has twelve points, and
    `fraction_of_oracle` is a ratio of two small differences -- a number that can
    swing wildly on ordering alone. Reporting it without a null distribution
    invites reading noise as a finding, in either direction.

    The null shuffles the uncertainty values, leaving the quality scores
    untouched, so it measures exactly the quantity at issue: how much of the gain
    comes from *ranking the images correctly* rather than from the spread of
    their scores.

    Returns:
        observed, the null mean and standard deviation, the percentile the
        observed value occupies, and a two-sided p-value.
    """
    q = np.asarray(quality, dtype=float)
    u = np.asarray(uncertainty, dtype=float)
    floor = float(q.mean())
    ceiling = area_under_referral_curve(oracle_curve(q))
    if ceiling <= floor:
        raise ValueError("every image scores the same; referral cannot be assessed")

    def fraction(order_by: np.ndarray) -> float:
        area = area_under_referral_curve(referral_curve(q, order_by))
        return (area - floor) / (ceiling - floor)

    observed = fraction(u)
    rng = np.random.default_rng(seed)
    null = np.array([fraction(rng.permutation(u)) for _ in range(n_permutations)])

    return {
        "observed": observed,
        "null_mean": float(null.mean()),
        "null_std": float(null.std(ddof=1)),
        "percentile": float((null < observed).mean() * 100.0),
        "p_value": float((np.abs(null - null.mean()) >= abs(observed - null.mean())).mean()),
        "n_permutations": float(n_permutations),
    }


def oracle_curve(quality: Sequence[float]) -> list[ReferralPoint]:
    """The best any uncertainty estimate could do: refer the genuinely worst images.

    This needs ground truth, so it is not a method -- it is the ceiling. Reporting
    the real curve against it converts a vague "uncertainty seems to help" into a
    fraction of the achievable gain, which is a number that can be argued with.
    """
    q = np.asarray(quality, dtype=float)
    return referral_curve(q, -q)
