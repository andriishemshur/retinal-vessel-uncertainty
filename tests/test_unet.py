"""U-Net shape and mode behaviour."""

import pytest
import torch
from torch import nn

from rvu.models.unet import UNet


@pytest.mark.parametrize("size", [(64, 64), (96, 64), (70, 58)])
def test_output_matches_input_resolution(size):
    """Odd sizes are the interesting case: they force padding in the decoder."""
    out = UNet(base_channels=4, depth=3)(torch.rand(1, 3, *size))
    assert out.shape == (1, 1, *size)


def test_emits_one_logit_channel_not_probabilities():
    out = UNet(base_channels=4, depth=2)(torch.rand(2, 3, 32, 32) * 10 - 5)
    assert out.shape[1] == 1
    assert out.min() < 0.0, "raw logits are expected, not sigmoid output"


def test_depth_and_width_are_configurable():
    n_small = sum(p.numel() for p in UNet(base_channels=4, depth=2).parameters())
    n_large = sum(p.numel() for p in UNet(base_channels=8, depth=2).parameters())
    assert n_large > n_small


def test_invalid_arguments_are_rejected():
    with pytest.raises(ValueError, match="depth"):
        UNet(depth=0)
    with pytest.raises(ValueError, match="dropout"):
        UNet(dropout=1.0)


def test_mc_dropout_activates_dropout_but_leaves_batchnorm_in_eval():
    """The whole point of enable_mc_dropout: sample dropout, freeze BatchNorm."""
    model = UNet(base_channels=4, depth=2, dropout=0.3)
    model.eval()
    model.enable_mc_dropout()

    assert any(m.training for m in model.modules() if isinstance(m, nn.Dropout2d))
    assert not any(m.training for m in model.modules() if isinstance(m, nn.BatchNorm2d))


def test_mc_dropout_makes_repeated_passes_differ():
    model = UNet(base_channels=8, depth=2, dropout=0.5)
    model.eval()
    x = torch.rand(1, 3, 32, 32)
    assert torch.allclose(model(x), model(x)), "eval mode must be deterministic"

    model.enable_mc_dropout()
    assert not torch.allclose(model(x), model(x)), "MC dropout must vary between passes"
