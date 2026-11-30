"""Group summaries and the exact permutation test."""

import pytest

from rvu.analysis import group_gap, permutation_test, summarize_by_group


def rows(**by_group):
    out = []
    for group, values in by_group.items():
        for i, value in enumerate(values):
            out.append({"image_id": f"{i:02d}_{group}", "group": group, "dice": value})
    return out


def test_group_summary_reports_mean_min_max():
    summaries = {s.group: s for s in summarize_by_group(rows(a=[0.1, 0.3], b=[0.5, 0.9]))}
    assert summaries["a"].mean == pytest.approx(0.2)
    assert summaries["b"].minimum == 0.5
    assert summaries["b"].maximum == 0.9
    assert summaries["a"].n == 2


def test_complete_separation_gives_the_smallest_possible_p_value():
    """4 of 12 fully separated at the top: exactly one of 495 arrangements is
    this extreme, so p = 1/495. The mirror arrangement (the bottom four) is not
    counted here because the scores are not symmetric -- its gap is smaller."""
    data = rows(h=[0.84, 0.85, 0.86, 0.87], dr=[0.73, 0.75, 0.78, 0.81], g=[0.75, 0.76, 0.79, 0.80])
    result = permutation_test(data, "h")
    assert result.complete_separation
    assert result.n_permutations == 495
    assert result.p_value == pytest.approx(1 / 495, abs=1e-6)
    assert result.difference > 0


def test_interleaved_groups_are_not_significant():
    data = rows(a=[0.50, 0.70, 0.90], b=[0.55, 0.75, 0.95])
    result = permutation_test(data, "a")
    assert not result.complete_separation
    assert result.p_value > 0.3


def test_group_must_exist_and_not_be_everything():
    data = rows(a=[0.1, 0.2])
    with pytest.raises(ValueError, match="empty or contains every image"):
        permutation_test(data, "a")


def _rows(scores, offset=0.0):
    groups = ["healthy"] * 4 + ["diabetic"] * 4 + ["glaucoma"] * 4
    return [
        {"image_id": f"{i:02d}", "group": g, "dice": s + offset}
        for i, (g, s) in enumerate(zip(groups, scores, strict=True))
    ]


def test_group_gap_reports_a_separated_gap_with_an_interval_clear_of_zero():
    separated = [0.86, 0.85, 0.87, 0.84] + [0.78, 0.77, 0.79, 0.76] * 2
    result = group_gap(
        [_rows(separated), _rows(separated, 0.001)], metric="dice", reference="healthy"
    )

    assert result.n_seeds == 2
    assert result.gap > 0.05
    assert result.resolved
    # complete separation of 4 from 12 is the smallest p the test can return
    assert result.p_value == pytest.approx(1 / 495)


def test_group_gap_leaves_an_overlapping_gap_unresolved():
    overlapping = [0.82, 0.79, 0.85, 0.77] + [0.81, 0.78, 0.84, 0.80] * 2
    result = group_gap([_rows(overlapping)], metric="dice", reference="healthy")

    assert not result.resolved
    assert result.gap_ci[0] < 0.0 < result.gap_ci[1]


def test_group_gap_refuses_to_average_runs_scored_on_different_images():
    good = _rows([0.8] * 12)
    other = [dict(row, image_id=row["image_id"] + "x") for row in good]
    with pytest.raises(ValueError, match="test set"):
        group_gap([good, other], reference="healthy")


def test_oracle_subset_stops_before_a_proposal_that_would_lower_dice():
    import numpy as np

    from rvu.external.sam2 import oracle_subset

    truth = np.zeros((20, 20), bool)
    truth[5:15, 5:15] = True
    good = truth.copy()
    junk = np.zeros((20, 20), bool)
    junk[0:3, 0:20] = True          # pure false positive

    chosen = oracle_subset([junk, good], truth)
    assert chosen.sum() == truth.sum()
    assert not (chosen & junk).any()


def test_oracle_subset_is_empty_when_nothing_was_proposed():
    import numpy as np

    from rvu.external.sam2 import oracle_subset

    truth = np.zeros((8, 8), bool)
    truth[2:6, 2:6] = True
    assert not oracle_subset([], truth).any()
