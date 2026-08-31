"""Discovery and loading for the HRF dataset.

HRF (High-Resolution Fundus) is 45 images at 3504x2336, in three clinical
groups of 15: healthy (`h`), diabetic retinopathy (`dr`) and glaucoma (`g`).
Each image has a manual vessel annotation and a field-of-view mask.

Nothing here imports torch. Discovery, splitting and whole-image evaluation are
plain array work, so they stay testable on a machine with no GPU and no 2 GB
dependency -- the torch `Dataset` is a thin wrapper elsewhere.

Expected layout under `root`:

    images/     01_dr.jpg   01_g.jpg   01_h.jpg   ...
    manual1/    01_dr.tif   01_g.tif   01_h.tif   ...
    mask/       01_dr_mask.tif         ...
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image

GROUPS = ("dr", "g", "h")
_IMAGE_SUFFIXES = (".jpg", ".JPG", ".jpeg", ".JPEG")

RgbArray = npt.NDArray[np.uint8]
BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class HRFImage:
    """One image and its two annotations."""

    image_id: str
    group: str
    image_path: Path
    label_path: Path
    mask_path: Path


def group_of(image_id: str) -> str:
    """Clinical group from the filename stem, e.g. `01_dr` -> `dr`.

    The group is part of the identifier, so it costs nothing to recover and lets
    every split be stratified.
    """
    suffix = image_id.rsplit("_", 1)[-1]
    if suffix not in GROUPS:
        raise ValueError(f"cannot read a clinical group from image id {image_id!r}")
    return suffix


def discover(root: Path) -> dict[str, HRFImage]:
    """Find every image under `root` that has both an annotation and a mask.

    Raises rather than skipping when an annotation or mask is missing: a silently
    shrinking dataset is the kind of thing that goes unnoticed for weeks.
    """
    images_dir, labels_dir, masks_dir = root / "images", root / "manual1", root / "mask"
    for directory in (images_dir, labels_dir, masks_dir):
        if not directory.is_dir():
            raise FileNotFoundError(f"expected an HRF directory at {directory}")

    found: dict[str, HRFImage] = {}
    for path in sorted(images_dir.iterdir()):
        if path.suffix not in _IMAGE_SUFFIXES:
            continue
        image_id = path.stem
        label_path = labels_dir / f"{image_id}.tif"
        mask_path = masks_dir / f"{image_id}_mask.tif"
        if not label_path.exists():
            raise FileNotFoundError(f"no annotation for {image_id} at {label_path}")
        if not mask_path.exists():
            raise FileNotFoundError(f"no FOV mask for {image_id} at {mask_path}")
        found[image_id] = HRFImage(
            image_id=image_id,
            group=group_of(image_id),
            image_path=path,
            label_path=label_path,
            mask_path=mask_path,
        )

    if not found:
        raise FileNotFoundError(f"no images found under {images_dir}")
    return found


def groups_of(images: dict[str, HRFImage]) -> dict[str, str]:
    """`{image_id: group}`, the input the stratified splitters expect."""
    return {image_id: item.group for image_id, item in images.items()}


def load_rgb(item: HRFImage) -> RgbArray:
    """The fundus photograph as `(H, W, 3)` uint8."""
    with Image.open(item.image_path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def load_label(item: HRFImage) -> BoolArray:
    """The manual vessel annotation as a boolean `(H, W)` array."""
    return _load_binary(item.label_path)


def load_mask(item: HRFImage) -> BoolArray:
    """The field-of-view mask as a boolean `(H, W)` array.

    Everything outside it is the black border around the retina. It is excluded
    from every metric: those pixels are trivially background and scoring them
    inflates results.
    """
    return _load_binary(item.mask_path)


def _load_binary(path: Path) -> BoolArray:
    """Read a greyscale annotation and threshold it at the midpoint.

    The files are nominally 0/255 but carry stray intermediate values from
    compression and rescaling, so a `> 0` test would count JPEG ringing as
    vessel. The midpoint is the only defensible cut for a nominally binary mask.
    """
    with Image.open(path) as img:
        arr = np.asarray(img.convert("L"))
    return np.asarray(arr > 127, dtype=bool)
