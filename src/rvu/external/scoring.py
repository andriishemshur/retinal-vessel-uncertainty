"""Scoring a prediction this project did not produce.

An external arm has to be held to exactly the standard the internal ones are,
or the comparison is worthless in whichever direction it comes out. That means:
the same field-of-view restriction, the same per-image metrics, the same
bootstrap, the same threshold selected on validation and never on test, and a
manifest of the same shape so `rvu compare` and `rvu group-gap` cannot tell the
difference.

The one thing this module cannot enforce is that the external model never saw
the test images. That is a property of how it was run, and each arm's exporter
is responsible for it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from rvu.config import ExperimentConfig
from rvu.data.hrf import HRFImage, load_label, load_mask
from rvu.evaluation import Prediction, score
from rvu.runs import new_run_id, write_manifest

FloatArray = npt.NDArray[np.float32]


def as_predictions(
    items: Sequence[HRFImage], probs: Mapping[str, FloatArray]
) -> list[Prediction]:
    """Pair probability maps with the ground truth they will be scored against.

    Raises on a missing or misshapen map rather than skipping it: an arm scored
    on eight of twelve images would still produce a plausible-looking mean.
    """
    out: list[Prediction] = []
    for item in items:
        if item.image_id not in probs:
            raise KeyError(f"no prediction for {item.image_id}")
        fov = load_mask(item)
        prob = np.asarray(probs[item.image_id], dtype=np.float32)
        if prob.shape != fov.shape:
            raise ValueError(
                f"{item.image_id}: prediction is {prob.shape}, image is {fov.shape}"
            )
        out.append(Prediction(item=item, prob=prob, truth=load_label(item), fov=fov))
    return out


def record_external_run(
    config: ExperimentConfig,
    *,
    test_items: Sequence[HRFImage],
    test_probs: Mapping[str, FloatArray],
    splits: Mapping[str, Sequence[str]],
    val_items: Sequence[HRFImage] | None = None,
    val_probs: Mapping[str, FloatArray] | None = None,
    runs_dir: Path = Path("runs"),
    extra: dict[str, Any] | None = None,
) -> tuple[Path, float]:
    """Score an external arm and write it into `runs/` as an ordinary run.

    If validation predictions are supplied the decision threshold is swept on
    them, exactly as `rvu train` does. If they are not -- a binary-output model
    has no threshold to choose -- 0.5 is used and the manifest records that no
    sweep happened, so the two cases are never confused when reading results
    back.
    """
    from rvu.evaluation import select_threshold

    threshold = 0.5
    sweep: list[dict[str, float]] | None = None
    if val_items and val_probs:
        threshold, sweep = select_threshold(as_predictions(val_items, val_probs))

    result = score(as_predictions(test_items, test_probs), threshold=threshold)

    run_dir = runs_dir / new_run_id(config.name)
    write_manifest(
        run_dir,
        config=config,
        splits={k: tuple(v) for k, v in splits.items()},
        metrics={"test": result.to_dict()},
        extra={
            "threshold": threshold,
            "threshold_sweep": sweep,
            "threshold_tuned_on_validation": sweep is not None,
            **(extra or {}),
        },
    )
    return run_dir, threshold
