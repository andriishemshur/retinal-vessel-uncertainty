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
