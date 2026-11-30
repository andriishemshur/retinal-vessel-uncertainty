"""Building a model from a config.

Two architectures, matching the two supervised arms of the 2024 thesis:

- `unet`: the custom U-Net, no pretrained weights.
- `unet-resnet34`: a U-Net with a ResNet34 encoder, optionally initialised from
  ImageNet. This is the arm that reported Dice 0.819 in 2024.

`pretrained` is separate from the architecture on purpose. The 2024 comparison
changed both at once, so "ImageNet helped" and "ResNet34 helped" were never
separable. Running the same architecture with and without pretrained weights
splits them.

Preprocessing stays identical across arms -- per-image standardisation inside
the field of view, never ImageNet channel statistics. That slightly disadvantages
the pretrained encoder, whose first layer expects ImageNet-scaled input, and it
is still the right call: changing preprocessing along with the architecture would
reintroduce exactly the confound this module exists to remove. The whole encoder
is fine-tuned, so it adapts.
"""

from __future__ import annotations

from typing import cast

from torch import nn

from rvu.config import ModelConfig
from rvu.models.unet import UNet


def build_model(config: ModelConfig) -> nn.Module:
    """Instantiate the architecture named by the config."""
    if config.architecture == "unet":
        return UNet(
            in_channels=3,
            base_channels=config.base_channels,
            depth=config.depth,
            dropout=config.dropout,
        )

    if config.architecture == "unet-resnet34":
        import segmentation_models_pytorch as smp

        model: nn.Module = smp.Unet(
            encoder_name="resnet34",
            encoder_weights="imagenet" if config.pretrained else None,
            in_channels=3,
            classes=1,
            # smp applies dropout in the segmentation head; Phase 5 samples it
            # the same way it samples the custom U-Net's bottleneck dropout.
            aux_params=None,
            decoder_attention_type=None,
        )
        if config.dropout > 0.0:
            model.segmentation_head = nn.Sequential(
                nn.Dropout2d(config.dropout), cast(nn.Module, model.segmentation_head)
            )
        return model

    if config.architecture == "medsam-lora":
        from rvu.models.medsam import MedSAMSegmenter

        return MedSAMSegmenter(checkpoint=config.checkpoint, lora_rank=config.lora_rank)

    if config.architecture in ("nnunet-2d", "sam2-zeroshot"):
        raise ValueError(
            f"{config.architecture} is not trained through this loop -- "
            "use `rvu nnunet-export` / `rvu nnunet-score` or `rvu sam2`"
        )

    raise ValueError(f"unknown architecture {config.architecture!r}")


def enable_mc_dropout(model: nn.Module) -> None:
    """Put every dropout layer into training mode, leaving BatchNorm in eval.

    Works for both architectures. Calling `model.train()` instead would let
    inference batches corrupt the BatchNorm running statistics -- the same
    mechanism behind audit finding S1-2, used deliberately here.
    """
    for module in model.modules():
        if isinstance(module, nn.Dropout | nn.Dropout2d | nn.Dropout3d):
            module.train()
