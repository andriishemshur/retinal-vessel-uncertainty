"""U-Net, rebuilt.

Structurally the same network as the 2024 thesis used, with two changes that
matter for what comes later:

- The channel widths are a parameter rather than hard-coded. The 2024 model
  started at 16 channels, which is narrow for this task; being able to sweep the
  width turns a guess into a measurement.
- Dropout can be enabled in the bottleneck. It is off by default and does
  nothing for the baseline, but Phase 5 needs it: MC Dropout draws its samples by
  keeping dropout active at inference time, and retrofitting it later would mean
  retraining everything.

The network emits raw logits. No sigmoid here -- losses take logits for
numerical stability, and the one place a probability is needed applies the
sigmoid explicitly, so it can never be applied twice or forgotten.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812


class DoubleConv(nn.Module):
    """conv -> BN -> ReLU, twice."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.block(x)
        return out


class Down(nn.Module):
    """Halve the resolution, then convolve."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.conv(self.pool(x))
        return out


class Up(nn.Module):
    """Upsample, concatenate the skip connection, then convolve."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = DoubleConv(in_channels + skip_channels, out_channels)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x = self.up(x)
        # An odd input size makes the upsampled tensor one pixel smaller than its
        # skip connection. Pad rather than crop, so the output keeps the input's
        # exact spatial size and predictions stay pixel-aligned with the labels.
        diff_y = skip.shape[-2] - x.shape[-2]
        diff_x = skip.shape[-1] - x.shape[-1]
        if diff_y or diff_x:
            x = F.pad(x, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
        out: Tensor = self.conv(torch.cat([skip, x], dim=1))
        return out


class UNet(nn.Module):
    """A U-Net emitting one logit channel.

    Args:
        in_channels: 3 for RGB fundus images.
        base_channels: width of the first stage; each stage doubles it.
        depth: number of downsampling stages. With depth 4 the receptive field
            covers 16x the input stride, enough for the vessel widths in HRF.
        dropout: bottleneck dropout probability. Leave at 0.0 for deterministic
            models; Phase 5 trains a variant with dropout so MC Dropout has
            something to sample.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        depth: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError(f"depth must be at least 1, got {depth}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        self.depth = depth
        widths = [base_channels * 2**i for i in range(depth + 1)]

        self.stem = DoubleConv(in_channels, widths[0])
        self.downs = nn.ModuleList(
            [Down(widths[i], widths[i + 1]) for i in range(depth)]
        )
        self.dropout = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.ups = nn.ModuleList(
            [Up(widths[i + 1], widths[i], widths[i]) for i in reversed(range(depth))]
        )
        self.head = nn.Conv2d(widths[0], 1, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        """Map `(B, C, H, W)` to `(B, 1, H, W)` logits."""
        skips: list[Tensor] = [self.stem(x)]
        for down in self.downs:
            skips.append(down(skips[-1]))

        out = self.dropout(skips[-1])
        for up, skip in zip(self.ups, reversed(skips[:-1]), strict=True):
            out = up(out, skip)
        result: Tensor = self.head(out)
        return result

    def enable_mc_dropout(self) -> None:
        """Put dropout back into training mode while the rest of the net stays in eval.

        This is what makes MC Dropout work: BatchNorm must use its running
        statistics (eval behaviour) while dropout keeps sampling (train
        behaviour). Calling `model.train()` instead would corrupt the BatchNorm
        statistics with inference batches.
        """
        for module in self.modules():
            if isinstance(module, nn.Dropout2d | nn.Dropout):
                module.train()
