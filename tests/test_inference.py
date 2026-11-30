"""Tiled whole-image inference."""

import itertools

import pytest
import torch
from torch import nn

from rvu.inference import predict_image, tile_positions
from rvu.models.unet import UNet


class ConstantModel(nn.Module):
    """Emits a fixed logit everywhere, so blending can be checked exactly."""

    def __init__(self, logit: float) -> None:
        super().__init__()
        self.logit = logit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full((x.shape[0], 1, *x.shape[2:]), self.logit)


class PositionModel(nn.Module):
    """Emits a large logit only where the input is bright -- a stand-in for a vessel."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.mean(dim=1, keepdim=True) - 0.5) * 20.0


def test_tile_positions_cover_the_extent_and_end_flush():
    pos = tile_positions(100, 32, 24)
    assert pos[0] == 0
    assert pos[-1] == 100 - 32, "the last tile must sit flush against the edge"
    assert all(b - a <= 24 for a, b in itertools.pairwise(pos))


def test_tile_larger_than_image_falls_back_to_one_tile():
    assert tile_positions(20, 64, 32) == [0]


def test_constant_prediction_survives_blending():
    """Blending must not distort a value; a constant field must come back constant."""
    out = predict_image(ConstantModel(0.0), torch.rand(3, 80, 96), tile=32, overlap=0.25)
    assert out.shape == (80, 96)
    assert torch.allclose(out, torch.full_like(out, 0.5), atol=1e-5)


def test_every_pixel_is_covered_including_the_corners():
    out = predict_image(ConstantModel(4.0), torch.rand(3, 77, 53), tile=32, overlap=0.25)
    assert out.shape == (77, 53)
    assert (out > 0.9).all(), "an uncovered pixel would show up as 0.0"


def test_output_tracks_the_input_signal():
    image = torch.zeros(3, 96, 96)
    image[:, 40:56, :] = 1.0          # a bright horizontal band
    out = predict_image(PositionModel(), image, tile=32, overlap=0.5)
    assert out[48, 48] > 0.9
    assert out[8, 48] < 0.1


def test_probabilities_stay_in_range():
    out = predict_image(UNet(base_channels=4, depth=2), torch.rand(3, 70, 70), tile=32)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_rejects_a_batched_input():
    with pytest.raises(ValueError, match=r"\(C, H, W\)"):
        predict_image(ConstantModel(0.0), torch.rand(1, 3, 64, 64), tile=32)
