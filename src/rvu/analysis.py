"""Reading a finished run.

The aggregate number is the least interesting thing a run produces. This module
asks the questions that actually matter: is performance uniform across the
clinical groups, and if it is not, is the gap real or is it four images being
four images?

With 4 images per group a t-test would be meaningless. An exact permutation test
is not: it asks how often a random relabelling of the same 12 scores would
separate the groups at least this well, and with complete separation that
probability is exactly 1 / C(12, 4) = 1/495.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np


@dataclass
class GroupSummary:
    group: str
    n: int
    mean: float
    minimum: float
    maximum: float


@dataclass
class SeparationTest:
    """How unlikely the observed gap is, if group labels carried no information."""

    group: str
    mean_in: float
    mean_out: float
    difference: float
    p_value: float
    n_permutations: int
    complete_separation: bool

    def describe(self) -> str:
        verdict = "complete separation" if self.complete_separation else "overlapping"
        return (
            f"{self.group}: {self.mean_in:.4f} vs {self.mean_out:.4f} "
            f"(diff {self.difference:+.4f}), exact p = {self.p_value:.4f}, {verdict}"
        )


def summarize_by_group(
    rows: Sequence[dict[str, Any]], metric: str = "dice"
) -> list[GroupSummary]:
    """Per-group mean, min and max for one metric."""
    groups = sorted({row["group"] for row in rows})
    out: list[GroupSummary] = []
    for group in groups:
        values = [float(row[metric]) for row in rows if row["group"] == group]
        out.append(
            GroupSummary(
                group=group,
                n=len(values),
                mean=float(np.mean(values)),
                minimum=min(values),
                maximum=max(values),
            )
        )
    return out


def permutation_test(
    rows: Sequence[dict[str, Any]], group: str, metric: str = "dice"
) -> SeparationTest:
    """Exact two-sided permutation test: this group against all the others.

    Every way of choosing `n` of the scores is enumerated, so the p-value is
    exact rather than sampled. At 12 choose 4 that is 495 arrangements --
    trivial, and it stays exact where a normal approximation would not be.
    """
    values = np.array([float(row[metric]) for row in rows], dtype=float)
    in_group = np.array([row["group"] == group for row in rows], dtype=bool)
    n_in = int(in_group.sum())
    if n_in == 0 or n_in == len(values):
        raise ValueError(f"group {group!r} is empty or contains every image")

    observed = float(values[in_group].mean() - values[~in_group].mean())

    total = 0
    at_least_as_extreme = 0
    indices = range(len(values))
    for combo in combinations(indices, n_in):
        mask = np.zeros(len(values), dtype=bool)
        mask[list(combo)] = True
        diff = values[mask].mean() - values[~mask].mean()
        total += 1
        if abs(diff) >= abs(observed) - 1e-12:
            at_least_as_extreme += 1

    return SeparationTest(
        group=group,
        mean_in=float(values[in_group].mean()),
        mean_out=float(values[~in_group].mean()),
        difference=observed,
        p_value=at_least_as_extreme / total,
        n_permutations=total,
        complete_separation=bool(
            values[in_group].min() > values[~in_group].max()
            or values[in_group].max() < values[~in_group].min()
        ),
    )


# --- the group gap, across seeds, with an interval on it -------------------


@dataclass
class GroupGap:
    """The healthy-versus-pathological gap, reported so it can be disbelieved.

    Every earlier version of this comparison was a single seed and a bare mean.
    Three such readings in this project evaporated under replication, so this
    one carries both sources of noise: the images (bootstrap interval, four per
    group) and the initialisation (the per-seed gaps, reported in full).
    """

    metric: str
    n_seeds: int
    means: dict[str, float]
    intervals: dict[str, tuple[float, float]]
    gap: float
    gap_ci: tuple[float, float]
    per_seed_gaps: list[float]
    p_value: float
    n_permutations: int

    @property
    def resolved(self) -> bool:
        """Does the interval exclude zero -- i.e. can this data see the gap at all?"""
        return self.gap_ci[0] > 0.0 or self.gap_ci[1] < 0.0


def group_gap(
    per_seed_rows: Sequence[Sequence[dict[str, Any]]],
    *,
    metric: str = "dice",
    reference: str = "h",
    seed: int = 0,
) -> GroupGap:
    """Average each image over seeds, then compare the reference group to the rest.

    Averaging over seeds first is deliberate: the question is whether HEALTHY
    IMAGES score higher than pathological ones, so the image is the unit and the
    initialisation is noise to be averaged out -- not a second sample that would
    inflate n from 12 to 60 and manufacture significance.
    """
    from rvu.metrics.bootstrap import bootstrap_ci, unpaired_bootstrap_diff

    if not per_seed_rows:
        raise ValueError("no runs given")

    scores: dict[str, list[float]] = {}
    groups: dict[str, str] = {}
    for rows in per_seed_rows:
        for row in rows:
            scores.setdefault(row["image_id"], []).append(float(row[metric]))
            groups[row["image_id"]] = str(row["group"])

    n_seeds = len(per_seed_rows)
    if any(len(v) != n_seeds for v in scores.values()):
        raise ValueError("runs do not share a test set -- refusing to average them")

    averaged = [
        {"image_id": k, "group": groups[k], metric: float(np.mean(v))}
        for k, v in sorted(scores.items())
    ]
    present = sorted({str(row["group"]) for row in averaged})
    if reference not in present:
        raise ValueError(
            f"no images in group {reference!r}; this test set has {present}"
        )

    inside = np.array([r[metric] for r in averaged if r["group"] == reference])
    outside = np.array([r[metric] for r in averaged if r["group"] != reference])
    gap, low, high = unpaired_bootstrap_diff(inside, outside, seed=seed)

    per_seed = []
    for rows in per_seed_rows:
        a = np.array([float(r[metric]) for r in rows if r["group"] == reference])
        b = np.array([float(r[metric]) for r in rows if r["group"] != reference])
        per_seed.append(float(a.mean() - b.mean()))

    test = permutation_test(averaged, reference, metric=metric)
    by_group = {s.group: s for s in summarize_by_group(averaged, metric=metric)}
    intervals = {}
    for name in by_group:
        values = np.array(
            [r[metric] for r in averaged if r["group"] == name], dtype=float
        )
        _, lo, hi = bootstrap_ci(values, seed=seed)
        intervals[name] = (lo, hi)

    return GroupGap(
        metric=metric,
        n_seeds=n_seeds,
        means={k: v.mean for k, v in by_group.items()},
        intervals=intervals,
        gap=gap,
        gap_ci=(low, high),
        per_seed_gaps=per_seed,
        p_value=test.p_value,
        n_permutations=test.n_permutations,
    )
