"""Split conformal prediction: an abstention rule with a coverage guarantee.

Temperature scaling makes confidence honest on average. Conformal prediction
does something stronger and more useful: it converts confidence into a decision
rule whose error rate is bounded by construction, without assuming anything
about the model or the data distribution.

For binary per-pixel classification the prediction set for a pixel is a subset
of {background, vessel}:

- one label   -> the model commits
- both labels -> both are admissible; the model cannot separate them
- neither     -> no label is admissible at this confidence level

Both of the last two mean the same thing operationally -- this pixel needs a
human -- and which of them occurs depends on the calibrated quantile:

- q > 0.5: the admissible intervals overlap, so ambiguous pixels get *both*
  labels. This happens when the model is weak or badly calibrated.
- q < 0.5: they leave a gap, and pixels whose probability falls in it get
  *neither*. This is the regime a confident, well-calibrated model lands in --
  and it was the regime the first version of this module wrongly called
  impossible, which made it report a review rate of zero on real data.

`review_rate` is the number to quote: it counts both cases.

One consequence is worth knowing before choosing alpha, because it contradicts
the obvious intuition. The review rate is **not monotone in alpha** -- it is
U-shaped, minimised where the calibrated quantile passes through 0.5:

| alpha | quantile | ambiguous | empty | review |
|---|---|---|---|---|
| 0.001 | 0.636 | 2.66% | 0% | 2.66% |
| 0.005 | 0.519 | 0.27% | 0% | 0.27% |
| 0.05 | 0.310 | 0% | 4.95% | 4.95% |
| 0.20 | 0.183 | 0% | 20.0% | 20.0% |

Toward alpha = 0 every pixel collects both labels; toward alpha = 1 every pixel
collects none. And once the quantile is below 0.5 the review rate tracks alpha
almost exactly -- you pay, in referrals, the error budget you asked for.

Calibrate on a held-out set, then on new data the true label lies in the
prediction set with probability at least 1 - alpha. Nothing is assumed about the
model; it may be arbitrarily badly calibrated and the guarantee still holds.

**The caveat, stated plainly because it is easy to oversell this.** The
guarantee requires exchangeability between calibration and test points. Pixels
inside one fundus image are heavily correlated -- neighbouring pixels belong to
the same vessel -- so treating them as exchangeable draws overstates the
effective sample size. The marginal guarantee over *images* is the sound one;
the per-pixel rate should be read as a well-motivated heuristic and verified
empirically on the test set, which `empirical_coverage` exists to do.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


@dataclass
class ConformalBand:
    """The calibrated abstention band.

    Pixels with probability below `low` are called background, above `high` are
    called vessel, and in between the model abstains.
    """

    alpha: float
    low: float
    high: float
    quantile: float
    n_calibration: int

    @property
    def width(self) -> float:
        return self.high - self.low


def calibrate(
    prob: FloatArray, truth: BoolArray, *, alpha: float = 0.05
) -> ConformalBand:
    """Fit the abstention band on calibration data.

    Uses the standard split-conformal score for a label: `1 - p(true label)`.
    The threshold is the ceil((n+1)(1-alpha))/n empirical quantile -- the finite
    -sample correction that makes the guarantee exact rather than asymptotic.

    **Calibration data must be held out.** Reusing the training or test set
    destroys the guarantee entirely; it does not merely weaken it.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    p = np.asarray(prob, dtype=float).ravel()
    y = np.asarray(truth, dtype=bool).ravel()
    if p.shape != y.shape:
        raise ValueError("prob and truth must have the same shape")
    n = p.size
    if n == 0:
        raise ValueError("no calibration points")

    scores = np.where(y, 1.0 - p, p)          # 1 - probability of the true label
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    q = float(np.quantile(scores, level, method="higher"))

    # vessel stays in the set while 1 - p <= q  ->  p >= 1 - q
    # background stays in the set while p <= q
    return ConformalBand(alpha=alpha, low=1.0 - q, high=q, quantile=q, n_calibration=n)


def prediction_sets(prob: FloatArray, band: ConformalBand) -> tuple[BoolArray, BoolArray]:
    """Which labels remain admissible for each pixel.

    Returns:
        `(includes_vessel, includes_background)`. Both true means abstain.
    """
    p = np.asarray(prob, dtype=float)
    includes_vessel: BoolArray = (1.0 - p) <= band.quantile
    includes_background: BoolArray = p <= band.quantile
    return includes_vessel, includes_background


@dataclass
class ReviewRates:
    """How often the band declines to decide, split by reason."""

    ambiguous: float   # both labels admissible
    empty: float       # neither label admissible

    @property
    def review(self) -> float:
        """Everything the model cannot decide alone -- the number to quote."""
        return self.ambiguous + self.empty


def review_rates(prob: FloatArray, band: ConformalBand, fov: BoolArray) -> ReviewRates:
    """Fraction of in-FOV pixels the band declines to decide, by reason.

    This is the price of the guarantee, and the number to put in front of a
    business owner: at 95% coverage, this share of the image needs a human.

    Reported split because the two reasons say different things about the model.
    A high `ambiguous` rate means it hedges; a high `empty` rate means it commits
    to values its own calibration does not support. Summing them without looking
    would hide which problem you have.
    """
    vessel, background = prediction_sets(np.asarray(prob, dtype=float), band)
    mask = np.asarray(fov, dtype=bool)
    if not mask.any():
        raise ValueError("the field-of-view mask is empty")
    return ReviewRates(
        ambiguous=float((vessel & background)[mask].mean()),
        empty=float((~vessel & ~background)[mask].mean()),
    )


def empirical_coverage(
    prob: FloatArray, truth: BoolArray, band: ConformalBand
) -> float:
    """How often the true label actually lands in the prediction set.

    Should come out at or just above 1 - alpha. Measuring it is not optional
    here: the pixel-level exchangeability assumption is known to be violated, so
    the guarantee has to be checked rather than trusted.
    """
    vessel, background = prediction_sets(np.asarray(prob, dtype=float), band)
    y = np.asarray(truth, dtype=bool)
    covered = np.where(y, vessel, background)
    return float(covered.mean())
