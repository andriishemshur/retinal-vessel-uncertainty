"""nnU-Net as the baseline this study never had.

Every architecture comparison in this project is between two designs that the
same person chose in 2024. The finding that all of those differences sit below
the annotation noise floor is only interesting if the floor is where good models
live -- and nothing here has ever been checked against a pipeline built by
someone else.

nnU-Net is the right check because it configures itself: patch size, batch size,
augmentation, learning schedule and postprocessing are all derived from the
dataset rather than chosen by whoever runs it. If it lands where our arms land,
"below the noise floor" means what we say it means. If it lands well above them,
it means our arms were simply undertrained and the whole comparison was between
two mediocre models.

The protocol, and why it is fair:

- nnU-Net trains on the same 27 images our supervised arms train on, and never
  sees the 6 validation or 12 test images.
- It does its own internal cross-validation on those 27 for checkpoint
  selection, which is its own design and none of our business.
- Our 6 validation images choose its decision threshold, exactly as they choose
  ours.
- Our metric code scores its predictions on our 12 test images, so Dice means
  the same thing on both sides.

The one asymmetry worth stating: this runs a reduced training schedule and a
single fold, not nnU-Net's default 1000 epochs across 5 folds. That is a bound
in nnU-Net's favour being left on the table, so a *win* for nnU-Net here is
conservative and a *loss* is not conclusive.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image

from rvu.data.hrf import HRFImage, load_label, load_rgb

FloatArray = npt.NDArray[np.float32]

DATASET_ID = 1
DATASET_NAME = f"Dataset{DATASET_ID:03d}_HRF"


def case_id(image_id: str) -> str:
    """`01_dr` -> `hrf_01dr`, because nnU-Net splits case ids on underscores."""
    return "hrf_" + image_id.replace("_", "")


def export(
    items: Mapping[str, HRFImage],
    *,
    train_ids: Sequence[str],
    predict_ids: Sequence[str],
    raw_root: Path,
) -> Path:
    """Write the raw dataset nnU-Net expects, and nothing it does not.

    The three colour channels are written as three separate single-channel files
    rather than one RGB file. nnU-Net supports both, but the per-file form is the
    documented default and needs no reader override -- and a silently misread
    channel order would be invisible in the result.
    """
    root = raw_root / DATASET_NAME
    images_tr = root / "imagesTr"
    labels_tr = root / "labelsTr"
    images_ts = root / "imagesTs"
    for directory in (images_tr, labels_tr, images_ts):
        directory.mkdir(parents=True, exist_ok=True)

    overlap = set(train_ids) & set(predict_ids)
    if overlap:
        raise ValueError(f"these images would be both trained on and predicted: {sorted(overlap)}")

    def write_channels(item: HRFImage, directory: Path) -> None:
        rgb = load_rgb(item)
        for channel in range(3):
            path = directory / f"{case_id(item.image_id)}_{channel:04d}.png"
            Image.fromarray(rgb[..., channel]).save(path)

    for image_id in train_ids:
        item = items[image_id]
        write_channels(item, images_tr)
        label = load_label(item).astype(np.uint8)
        Image.fromarray(label).save(labels_tr / f"{case_id(image_id)}.png")

    for image_id in predict_ids:
        write_channels(items[image_id], images_ts)

    (root / "dataset.json").write_text(
        json.dumps(
            {
                "channel_names": {"0": "R", "1": "G", "2": "B"},
                "labels": {"background": 0, "vessel": 1},
                "numTraining": len(train_ids),
                "file_ending": ".png",
            },
            indent=2,
        )
        + "\n"
    )
    return root


def commands(
    work_root: Path,
    *,
    trainer: str,
    fold: int,
    gpu_memory_target: float = 6.0,
    workers: int = 0,
    compile_network: bool = False,
) -> list[str]:
    """The exact nnU-Net invocations for this export, as a runnable script.

    Three departures from the copy-paste defaults, each because the defaults
    killed the run on this machine:

    **A smaller memory target.** Left to itself the planner chose a 1024x1536
    patch with batch 2 and a nine-stage encoder, which is what it should choose
    for a card with room for it. Asking for a smaller target makes it plan a
    configuration that fits instead of one that dies partway through the first
    epoch. It is still nnU-Net choosing the configuration -- only the budget it
    is planning against has changed, and the budget is recorded here.

    **torch.compile off.** nnU-Net 2.8 compiles the network by default. On this
    GPU inductor reports too few SMs for its autotuner, and the compile itself
    is a large transient allocation before a single batch has been seen.

    **No augmentation worker processes at all.** nnU-Net's background augmenters
    pass batches between processes through shared memory, and under WSL2 that
    is where this run stopped twice: the last line printed was `using pin_memory
    on device 0`, the process stayed alive, and nothing followed. `0` selects
    the single-threaded augmenter instead, which cannot deadlock on /dev/shm
    because it never leaves the process. It is slower per epoch, and an epoch
    that is slower than it needs to be still beats one that never starts.
    """
    raw = work_root / "raw"
    preprocessed = work_root / "preprocessed"
    results = work_root / "results"
    predictions = work_root / "predictions"
    plans = f"nnUNetPlans_{gpu_memory_target:g}gb".replace(".", "_")
    return [
        "set -euo pipefail",
        f"export nnUNet_raw={raw}",
        f"export nnUNet_preprocessed={preprocessed}",
        f"export nnUNet_results={results}",
        # The planner calls torch.set_num_threads with this value, which rejects
        # zero, so the setting cannot be exported globally. Only the trainer
        # understands 0 as "do augmentation in this process", and only the
        # trainer is where the deadlock was.
        f"export nnUNet_n_proc_DA={max(workers, 1)}",
        f"export nnUNet_compile={'t' if compile_network else 'f'}",
        f"mkdir -p {preprocessed} {results} {predictions}",
        (
            f"nnUNetv2_plan_and_preprocess -d {DATASET_ID} -c 2d --verify_dataset_integrity "
            f"-gpu_memory_target {gpu_memory_target} -overwrite_plans_name {plans}"
        ),
        f"nnUNet_n_proc_DA={workers} nnUNetv2_train {DATASET_ID} 2d {fold} "
        f"-tr {trainer} -p {plans}",
        (
            f"nnUNetv2_predict -i {raw / DATASET_NAME / 'imagesTs'} -o {predictions} "
            f"-d {DATASET_ID} -c 2d -f {fold} -tr {trainer} -p {plans} --save_probabilities"
        ),
    ]


def read_probabilities(predictions_dir: Path, image_ids: Sequence[str]) -> dict[str, FloatArray]:
    """Read the foreground probability map nnU-Net saved for each image.

    `--save_probabilities` writes an `.npz` per case holding an array with a
    leading class axis. The vessel class is index 1; any other leading shape is
    an error rather than something to guess at.
    """
    out: dict[str, FloatArray] = {}
    for image_id in image_ids:
        path = predictions_dir / f"{case_id(image_id)}.npz"
        if not path.exists():
            raise FileNotFoundError(f"nnU-Net wrote no probabilities for {image_id}: {path}")
        with np.load(path) as data:
            key = "probabilities" if "probabilities" in data else next(iter(data.keys()))
            array = np.asarray(data[key])
        if array.ndim < 3 or array.shape[0] != 2:
            raise ValueError(f"{path}: expected a leading axis of 2 classes, got {array.shape}")
        out[image_id] = np.squeeze(array[1]).astype(np.float32)
    return out
