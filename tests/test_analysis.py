"""Group summaries and the exact permutation test."""

import pytest

from rvu.analysis import permutation_test, summarize_by_group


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
