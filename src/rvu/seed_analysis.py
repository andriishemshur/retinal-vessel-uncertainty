"""Comparing architectures across seed replicates.

This module exists because of a mistake this project made and caught.

Three tests were applied to the same question -- does an ImageNet-pretrained
ResNet34 encoder beat the custom U-Net -- and they gave three different answers:

| test | what it accounts for | verdict |
|---|---|---|
| overlap of marginal 95% intervals | test-set sampling | indistinguishable |
| paired bootstrap, one run each | test-set sampling, paired | **differs**, -0.0039 |
| five seeds per arm | test-set *and* training variation | indistinguishable, p = 0.21 |

The paired bootstrap was not wrong about what it measured. It correctly resolved
a difference between two particular trained models on twelve shared images. The
error was in the conclusion: that comparison holds training randomness fixed at
one draw, and the single ImageNet run happened to be the weakest of its five.
Across seeds the gap is +0.13 Dice points against a seed standard deviation of
0.13-0.16 -- nothing at all.

The lesson is not "use a better test". It is that a statistical test answers the
question it was given, and the question "is model A better than model B" is not
the question "did these two training runs differ".
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np


@dataclass
class SeedGroup:
    name: str
    scores: list[float]

    @property
    def mean(self) -> float:
        return float(np.mean(self.scores))

    @property
    def sd(self) -> float:
        return float(np.std(self.scores, ddof=1)) if len(self.scores) > 1 else 0.0


@dataclass
class SeedComparison:
    a: SeedGroup
    b: SeedGroup
    difference: float
    p_value: float
    n_arrangements: int

    def describe(self) -> str:
        verdict = "differs" if self.p_value < 0.05 else "indistinguishable"
        return (
            f"{self.a.name} {self.a.mean:.4f}±{self.a.sd:.4f} vs "
            f"{self.b.name} {self.b.mean:.4f}±{self.b.sd:.4f}  "
            f"diff {self.difference:+.4f}  p = {self.p_value:.3f}  {verdict}"
        )


def compare_seed_groups(a: SeedGroup, b: SeedGroup) -> SeedComparison:
    """Exact two-sided permutation test on the seed replicates of two arms.

    Exact rather than a t-test: with five runs per arm there are only 252 ways to
    split the ten scores, so the null can be enumerated instead of approximated,
    and no normality assumption is needed on a sample this small.
    """
    if len(a.scores) < 2 or len(b.scores) < 2:
        raise ValueError("each arm needs at least two seed replicates")

    pool = np.array(a.scores + b.scores, dtype=float)
    n = len(a.scores)
    observed = a.mean - b.mean

    diffs = []
    for combo in combinations(range(pool.size), n):
        mask = np.zeros(pool.size, dtype=bool)
        mask[list(combo)] = True
        diffs.append(pool[mask].mean() - pool[~mask].mean())
    null = np.array(diffs)

    return SeedComparison(
        a=a,
        b=b,
        difference=observed,
        p_value=float((np.abs(null) >= abs(observed) - 1e-12).mean()),
        n_arrangements=null.size,
    )


# Runs made before the naming convention settled. The convention is
# "<arm>-seed-<n>"; these predate it and would otherwise each look like a
# separate one-member group.
LEGACY_GROUPS = {
    "seed-": "supervised-unet",
    "imagenet-seed-": "supervised-resnet34-imagenet",
    "teacher12-seed-": "ssl-control",
}


def group_key(name: str) -> str:
    """The arm a run belongs to, from its name.

    `ssl-pseudo-all-seed-3` and `ssl-pseudo-all` are the same arm at different
    seeds; so are `imagenet-seed-2` and `supervised-resnet34-imagenet`, by the
    legacy table above.
    """
    for prefix, arm in LEGACY_GROUPS.items():
        if re.fullmatch(rf"{re.escape(prefix)}\d+", name):
            return arm
    return re.sub(r"-seed-\d+$", "", name)


def group_runs(
    manifests: list[dict[str, Any]], metric: str = "dice"
) -> dict[str, SeedGroup]:
    """Collect every finished run into its arm, by name.

    Replaces the prefix table that had to be edited for each new arm -- a step
    easy to forget, and one whose omission looks like a missing result rather
    than a missing line of code.
    """
    groups: dict[str, SeedGroup] = {}
    for data in manifests:
        arm = group_key(str(data["config"]["name"]))
        groups.setdefault(arm, SeedGroup(name=arm, scores=[]))
        groups[arm].scores.append(
            float(data["metrics"]["test"]["summary"][metric]["mean"])
        )
    return groups


def group_runs_by_prefix(
    manifests: list[dict[str, Any]], prefixes: dict[str, str], metric: str = "dice"
) -> dict[str, SeedGroup]:
    """Collect finished runs into seed groups by a name prefix.

    Args:
        prefixes: {group label: run-name prefix}, e.g.
            {"custom U-Net": "seed-", "ResNet34+ImageNet": "imagenet-seed-"}.
            Longer prefixes are matched first, so "imagenet-seed-1" is not
            swallowed by "seed-".
    """
    groups = {label: SeedGroup(name=label, scores=[]) for label in prefixes}
    ordered = sorted(prefixes.items(), key=lambda item: -len(item[1]))
    for data in manifests:
        name = str(data["config"]["name"])
        for label, prefix in ordered:
            if name.startswith(prefix):
                groups[label].scores.append(
                    float(data["metrics"]["test"]["summary"][metric]["mean"])
                )
                break
    return groups
