"""Split conformal prediction: an abstention rule with a coverage guarantee.

Temperature scaling makes confidence honest on average. Conformal prediction
does something stronger and more useful: it converts confidence into a decision
rule whose error rate is bounded by construction, without assuming anything
about the model or the data distribution.

For binary per-pixel classification the prediction set for a pixel is a subset
of {background, vessel}:

- one label   -> the model commits
- both labels -> the model abstains; this pixel goes to a human
- neither     -> impossible under the construction below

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


def abstention_rate(prob: FloatArray, band: ConformalBand, fov: BoolArray) -> float:
    """Fraction of in-FOV pixels the band declines to decide.

    This is the price of the guarantee, and the number to put in front of a
    business owner: at 95% coverage, this share of the image needs a human.
    """
    vessel, background = prediction_sets(np.asarray(prob, dtype=float), band)
    mask = np.asarray(fov, dtype=bool)
    if not mask.any():
        raise ValueError("the field-of-view mask is empty")
    return float((vessel & background)[mask].mean())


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
