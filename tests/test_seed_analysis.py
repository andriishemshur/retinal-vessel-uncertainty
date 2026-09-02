"""Seed-level comparison — the test that holds training randomness accountable."""

import pytest

from rvu.seed_analysis import SeedGroup, compare_seed_groups, group_runs_by_prefix


def test_the_real_imagenet_comparison_is_not_significant():
    """The measured values from this project, kept as a regression on the finding."""
    unet = SeedGroup("unet", [0.8072, 0.8066, 0.8053, 0.8051, 0.8082])
    imagenet = SeedGroup("imagenet", [0.8033, 0.8048, 0.8049, 0.8052, 0.8076])

    result = compare_seed_groups(unet, imagenet)
    assert result.n_arrangements == 252
    assert result.difference == pytest.approx(0.0013, abs=1e-4)
    assert result.p_value > 0.05, "five seeds each cannot separate these architectures"


def test_a_genuinely_separated_pair_is_detected():
    a = SeedGroup("a", [0.90, 0.91, 0.90, 0.92, 0.91])
    b = SeedGroup("b", [0.80, 0.81, 0.79, 0.82, 0.80])
    result = compare_seed_groups(a, b)
    assert result.p_value == pytest.approx(2 / 252, abs=1e-6)


def test_a_single_replicate_is_rejected():
    with pytest.raises(ValueError, match="at least two seed replicates"):
        compare_seed_groups(SeedGroup("a", [0.8]), SeedGroup("b", [0.7, 0.71]))


def test_longer_prefixes_win_so_groups_do_not_bleed():
    manifests = [
        {"config": {"name": n}, "metrics": {"test": {"summary": {"dice": {"mean": v}}}}}
        for n, v in (("seed-1", 0.81), ("imagenet-seed-1", 0.80), ("seed-2", 0.82))
    ]
    groups = group_runs_by_prefix(
        manifests, {"unet": "seed-", "imagenet": "imagenet-seed-"}
    )
    assert sorted(groups["unet"].scores) == [0.81, 0.82]
    assert groups["imagenet"].scores == [0.80]


# --- automatic grouping ---------------------------------------------------

def test_seed_suffixes_group_with_their_arm():
    from rvu.seed_analysis import group_key

    assert group_key("ssl-pseudo-all-seed-3") == "ssl-pseudo-all"
    assert group_key("ssl-pseudo-all") == "ssl-pseudo-all"


def test_legacy_names_map_to_the_arm_they_replicate():
    """Runs made before the naming convention settled would otherwise each look
    like a separate one-member group."""
    from rvu.seed_analysis import group_key

    assert group_key("seed-3") == "supervised-unet"
    assert group_key("imagenet-seed-2") == "supervised-resnet34-imagenet"
    assert group_key("teacher12-seed-4") == "ssl-control"


def test_an_unrelated_name_is_its_own_group():
    from rvu.seed_analysis import group_key

    assert group_key("labels-12") == "labels-12"
    assert group_key("smoke") == "smoke"


def test_grouping_collects_replicates_from_manifests():
    from rvu.seed_analysis import group_runs

    manifests = [
        {"config": {"name": n}, "metrics": {"test": {"summary": {"dice": {"mean": v}}}}}
        for n, v in (
            ("ssl-control", 0.7968),
            ("teacher12-seed-1", 0.7993),
            ("teacher12-seed-2", 0.7952),
            ("ssl-pseudo-all", 0.8037),
        )
    ]
    groups = group_runs(manifests)
    assert len(groups["ssl-control"].scores) == 3
    assert len(groups["ssl-pseudo-all"].scores) == 1
    assert groups["ssl-control"].sd > 0
