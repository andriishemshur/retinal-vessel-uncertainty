"""MedSAM behind this project's own interface.

A foundation model is only comparable to the U-Nets here if it is trained,
validated, scored and recorded by exactly the same code. So rather than a
parallel training script, MedSAM is wrapped to look like every other model in
this repository: it takes a batch of normalised image tiles and returns one
logit per pixel. The ordinary training loop, the tiled whole-image inference,
the threshold sweep on validation and the manifest all work on it unchanged.

Three decisions worth defending:

**The prompt is the whole tile.** SAM is promptable, and vessels are a dense
structure covering the entire field of view, not an object to click on. A
box around the tile is the only prompt that does not smuggle the answer in --
prompting with points sampled from the ground truth would be scoring a model
that was told where the vessels are.

**LoRA on the image encoder, and the mask decoder trained outright.** The
encoder is 90 M parameters and will not fit on an 8 GB card with its gradients;
rank-4 adapters on the attention projections are about 1% of it. The decoder is
small enough to train fully, and it is the part that has to learn a new output
distribution.

**Preprocessing is this project's, not SAM's.** Every arm here sees per-image
standardisation inside the field of view. SAM's own weights expect a different
input scale, so this disadvantages the pretrained initialisation -- the same
disadvantage the ImageNet ResNet34 arm carries, for the same reason: changing
preprocessing along with the architecture would reintroduce the confound the
project exists to remove. It is recorded in Limitations rather than fixed.

The decoder emits masks at 256x256 whatever the input, so its output is
upsampled to the tile size. Vessels are one to eleven pixels wide, which makes
that upsample a real ceiling on what this architecture can express here -- and
that ceiling is part of the finding, not a bug in the wrapper.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

SAM_INPUT_SIZE = 1024


class MedSAMSegmenter(nn.Module):
    """SAM's encoder and decoder, presented as a dense binary segmenter."""

    def __init__(self, checkpoint: str = "wanglab/medsam-vit-base", lora_rank: int = 4) -> None:
        super().__init__()
        try:
            from transformers import SamModel
        except ImportError as error:  # pragma: no cover - optional extra
            raise RuntimeError(
                "medsam-lora needs transformers and peft: uv sync --extra sam"
            ) from error

        sam = SamModel.from_pretrained(checkpoint)
        for parameter in sam.parameters():
            parameter.requires_grad_(False)

        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as error:  # pragma: no cover - optional extra
            raise RuntimeError(
                "medsam-lora needs peft: uv sync --extra sam"
            ) from error

        # transformers' SAM keeps one fused qkv projection per attention block,
        # so that is the module to adapt -- there are no separate q/v layers to
        # name, and targeting a name that does not exist fails silently as a
        # model with no trainable adapters at all.
        sam.vision_encoder = get_peft_model(
            sam.vision_encoder,
            LoraConfig(r=lora_rank, lora_alpha=2 * lora_rank, target_modules=["qkv"], bias="none"),
        )
        for parameter in sam.mask_decoder.parameters():
            parameter.requires_grad_(True)

        self.sam = sam
        if not any(p.requires_grad for p in self.parameters()):
            raise RuntimeError("no trainable parameters -- the LoRA target matched nothing")

    def forward(self, x: Tensor) -> Tensor:
        height, width = x.shape[-2:]
        resized = F.interpolate(
            x, size=(SAM_INPUT_SIZE, SAM_INPUT_SIZE), mode="bilinear", align_corners=False
        )
        boxes = torch.tensor(
            [[[0.0, 0.0, float(SAM_INPUT_SIZE), float(SAM_INPUT_SIZE)]]],
            device=x.device,
            dtype=torch.float32,
        ).expand(x.shape[0], 1, 4)

        out = self.sam(pixel_values=resized, input_boxes=boxes, multimask_output=False)
        # (batch, boxes, masks, 256, 256) -> (batch, 1, 256, 256)
        logits = out.pred_masks[:, 0, 0].unsqueeze(1)
        return F.interpolate(logits, size=(height, width), mode="bilinear", align_corners=False)
