"""The split is the foundation every number rests on, so it is tested hardest."""

import pytest

from rvu.data.splits import assert_disjoint, split_images

IDS = [f"{i:02d}_training" for i in range(1, 21)]


def test_partition_is_disjoint_and_complete():
    s = split_images(IDS, seed=0)
    assert_disjoint(s)
    assert set(s.train_all) | set(s.val) == set(IDS)


def test_same_seed_reproduces_the_partition():
    assert split_images(IDS, seed=7) == split_images(IDS, seed=7)


def test_different_seeds_give_different_partitions():
    assert split_images(IDS, seed=0).val != split_images(IDS, seed=1).val


def test_input_order_does_not_change_the_result():
    """Sorting before shuffling means a reordered file listing cannot silently
    change the experiment."""
    assert split_images(IDS, seed=3) == split_images(list(reversed(IDS)), seed=3)


@pytest.mark.parametrize(("small", "large"), [(5, 10), (10, 16)])
def test_labeled_subsets_are_nested(small, large):
    """The label-efficiency curve is only interpretable if the smaller labeled
    set is contained in the larger one."""
    a = split_images(IDS, n_labeled=small, seed=0)
    b = split_images(IDS, n_labeled=large, seed=0)
    assert set(a.train_labeled) < set(b.train_labeled)
    assert a.val == b.val


def test_unlabeled_pool_holds_the_remainder():
    s = split_images(IDS, n_labeled=5, seed=0)
    assert len(s.train_labeled) == 5
    assert set(s.train_labeled).isdisjoint(s.train_unlabeled)
    assert len(s.train_all) == len(IDS) - len(s.val)


def test_duplicate_ids_are_rejected():
    with pytest.raises(ValueError, match="duplicates"):
        split_images([*IDS, IDS[0]])


def test_n_labeled_beyond_pool_is_rejected():
    with pytest.raises(ValueError, match="exceeds training pool"):
        split_images(IDS, n_labeled=999)


def test_assert_disjoint_catches_a_corrupted_split():
    s = split_images(IDS, seed=0)
    leaked = type(s)(
        train_labeled=s.train_labeled,
        train_unlabeled=s.train_unlabeled,
        val=(*s.val, s.train_labeled[0]),
        seed=s.seed,
    )
    with pytest.raises(AssertionError, match="share images"):
        assert_disjoint(leaked)
