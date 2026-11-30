"""Discovery and group parsing, checked against a synthetic HRF layout."""

import numpy as np
import pytest
from PIL import Image

from rvu.data.hrf import discover, group_of, groups_of, load_label, load_mask


@pytest.fixture
def hrf_root(tmp_path):
    """A miniature HRF tree: two images per clinical group."""
    for sub in ("images", "manual1", "mask"):
        (tmp_path / sub).mkdir()
    for group in ("dr", "g", "h"):
        for i in (1, 2):
            stem = f"{i:02d}_{group}"
            Image.new("RGB", (8, 6), (10, 20, 30)).save(tmp_path / "images" / f"{stem}.jpg")
            Image.new("L", (8, 6), 0).save(tmp_path / "manual1" / f"{stem}.tif")
            Image.new("L", (8, 6), 255).save(tmp_path / "mask" / f"{stem}_mask.tif")
    return tmp_path


def test_discovers_every_image(hrf_root):
    found = discover(hrf_root)
    assert len(found) == 6
    assert set(groups_of(found).values()) == {"dr", "g", "h"}


def test_group_is_parsed_from_the_id():
    assert group_of("01_dr") == "dr"
    assert group_of("15_h") == "h"


def test_unknown_group_is_rejected():
    with pytest.raises(ValueError, match="clinical group"):
        group_of("01_xx")


def test_missing_annotation_raises_rather_than_skipping(hrf_root):
    """A dataset that silently shrinks is worse than one that fails loudly."""
    (hrf_root / "manual1" / "01_dr.tif").unlink()
    with pytest.raises(FileNotFoundError, match="no annotation"):
        discover(hrf_root)


def test_missing_mask_raises(hrf_root):
    (hrf_root / "mask" / "01_g_mask.tif").unlink()
    with pytest.raises(FileNotFoundError, match="no FOV mask"):
        discover(hrf_root)


def test_missing_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="HRF directory"):
        discover(tmp_path)


def test_annotations_load_as_boolean(hrf_root):
    item = discover(hrf_root)["01_h"]
    label, mask = load_label(item), load_mask(item)
    assert label.dtype == np.bool_ and mask.dtype == np.bool_
    assert label.shape == (6, 8)
    assert not label.any()
    assert mask.all()


def test_intermediate_grey_is_thresholded_at_the_midpoint(hrf_root):
    """Nominally binary annotations carry stray values; `> 0` would count noise."""
    arr = np.zeros((6, 8), np.uint8)
    arr[0, 0] = 12    # compression ringing -> background
    arr[0, 1] = 200   # genuine annotation  -> vessel
    Image.fromarray(arr, mode="L").save(hrf_root / "manual1" / "01_h.tif")
    label = load_label(discover(hrf_root)["01_h"])
    assert not label[0, 0]
    assert label[0, 1]
