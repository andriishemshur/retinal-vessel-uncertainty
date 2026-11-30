"""Typed experiment configuration.

Audit finding S3-7: in 2024 the model, loss and checkpoint path were switched by
commenting lines in and out, so no result could be traced to the code that
produced it. Everything that defines an experiment lives here or in a YAML file,
and the whole object is written into every run manifest.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictModel(BaseModel):
    """Reject unknown keys.

    A silently ignored typo in a config file -- `learning_rate` where the field
    is `lr` -- produces a run at the default setting that looks like the one you
    asked for. Failing on unknown keys makes that impossible.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)


class DataConfig(StrictModel):
    root: Path = Field(description="Directory holding images/, manual1/ and mask/")
    dataset: Literal["hrf"] = "hrf"
    test_fraction: float = Field(0.3, gt=0.0, lt=1.0)
    val_fraction: float = Field(0.2, gt=0.0, lt=1.0)
    n_labeled: int | None = Field(
        None, ge=1, description="Labeled budget for the label-efficiency sweep; None = all"
    )
    split_seed: int = Field(0, description="Fixes the test holdout and the train/val split")

    @field_validator("root")
    @classmethod
    def _expand(cls, value: Path) -> Path:
        return value.expanduser()


class ModelConfig(StrictModel):
    architecture: Literal[
        "unet",
        "unet-resnet34",
        # Phase 4. `medsam-lora` trains through the ordinary loop like any other
        # architecture. The other two do not train here at all -- nnU-Net runs
        # its own pipeline and SAM 2 runs zero-shot -- and exist as names only
        # so their results carry a manifest identical in shape to every other
        # arm's, and land in `rvu compare` and `rvu group-gap` unchanged.
        "medsam-lora",
        "nnunet-2d",
        "sam2-zeroshot",
    ] = "unet"
    base_channels: int = Field(32, ge=1)
    depth: int = Field(4, ge=1)
    dropout: float = Field(
        0.0, ge=0.0, lt=1.0, description="Bottleneck dropout; Phase 5 needs it non-zero "
        "to sample MC Dropout, and it must be set at training time"
    )
    pretrained: bool = Field(
        True, description="Only meaningful for unet-resnet34: load ImageNet encoder weights. "
        "Setting it false isolates 'ImageNet weights' from 'ResNet34 architecture'"
    )
    checkpoint: str = Field(
        "wanglab/medsam-vit-base",
        description="Only meaningful for medsam-lora: the weights the LoRA adapters "
        "sit on top of. Named here rather than hard-coded so a run manifest records "
        "which foundation model was actually fine-tuned",
    )
    lora_rank: int = Field(
        4, ge=1, description="Only meaningful for medsam-lora. Rank 4 on the attention "
        "projections is ~1% of ViT-B's parameters, which is what makes it fit in 8 GB"
    )


class TrainConfig(StrictModel):
    patch_size: int = Field(512, ge=64)
    batch_size: int = Field(4, ge=1)
    grad_accum_steps: int = Field(
        1, ge=1, description="Raise this and lower batch_size to fit VRAM without changing "
        "the effective batch, so results stay comparable across machines"
    )
    epochs: int = Field(100, ge=1)
    lr: float = Field(1e-3, gt=0.0)
    weight_decay: float = Field(1e-4, ge=0.0)
    patches_per_image: int = Field(10, ge=1)
    num_workers: int = Field(4, ge=0)
    dice_weight: float = Field(0.5, ge=0.0, le=1.0)
    amp: bool = Field(True, description="Mixed precision; roughly halves memory on the 3060 Ti")
    deterministic: bool = Field(
        True,
        description="Force deterministic CUDA kernels. Costs throughput -- the bilinear "
        "upsample backward has no fast deterministic implementation and this U-Net's "
        "decoder uses it at every stage. Kept on by default: a study whose conclusions "
        "depend on kernel scheduling is not a study. Recorded in every manifest, so a "
        "run made with it off can never be mistaken for one made with it on",
    )
    val_every: int = Field(
        1, ge=1, description="Epochs between whole-image validations. Validation is real "
        "inference on whole images, so it is not free"
    )


class EvalConfig(StrictModel):
    tile: int = Field(512, ge=64)
    overlap: float = Field(0.25, ge=0.0, lt=1.0)
    threshold: float = Field(
        0.5, gt=0.0, lt=1.0, description="Used as-is when tune_threshold is false"
    )
    tune_threshold: bool = Field(
        True, description="Choose the threshold by sweeping it on the VALIDATION set. "
        "Never on test -- that is tuning on test, and the code path looks identical"
    )


class SemiSupervisedConfig(StrictModel):
    """Settings for an arm that also trains on unlabeled images."""

    enabled: bool = False
    pseudo_dir: Path | None = Field(
        None, description="Directory of .npz pseudo-labels from `rvu pseudo-labels`"
    )
    keep_confident: float = Field(
        1.0, gt=0.0, le=1.0,
        description="Share of in-FOV pixels to train on, most-confident-first. A quantile "
        "rather than a probability band: the teacher puts 97.3% of pixels outside "
        "(0.2, 0.8), so bands are not a usable axis. Also invariant to calibration",
    )
    unlabeled_weight: float = Field(
        1.0, ge=0.0, description="Final weight on the unlabeled term, after the ramp"
    )
    ramp_fraction: float = Field(
        0.3, gt=0.0, le=1.0, description="Share of training over which that weight ramps in"
    )
    unlabeled_source: Literal["split"] = Field(
        "split",
        description="Where the unlabeled images come from. Only 'split' is implemented: "
        "the held-out HRF training images, whose labels are deliberately ignored. An "
        "external pool from a different imaging distribution (RFMiD) is planned; the "
        "option is absent rather than accepted-and-ignored until it exists",
    )


class ExperimentConfig(StrictModel):
    """One experiment, fully specified."""

    name: str
    seed: int = 0
    data: DataConfig
    model: ModelConfig = Field(default_factory=ModelConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    semi: SemiSupervisedConfig = Field(default_factory=SemiSupervisedConfig)


def load_config(path: Path) -> ExperimentConfig:
    """Read a YAML config.

    `RVU_DATA_ROOT` overrides `data.root`, so the same config file works on the
    laptop and on the training machine without being edited -- an edited config
    is a config that drifts between machines.
    """
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path} does not contain a YAML mapping")

    override = os.environ.get("RVU_DATA_ROOT")
    if override:
        raw.setdefault("data", {})["root"] = override

    return ExperimentConfig.model_validate(raw)
