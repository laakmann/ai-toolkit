#!/usr/bin/env python3
"""Tests for the optional high-pass (texture-only) diffusion loss.

Run: .venv/bin/python testing/test_highpass_loss.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from toolkit.util.losses import highpass_residual_loss


def mse(a, b):
    return torch.nn.functional.mse_loss(a, b, reduction="none")


def test_bands_zero_is_plain_mse():
    pred = torch.randn(2, 4, 16, 16)
    target = torch.randn(2, 4, 16, 16)
    assert torch.allclose(highpass_residual_loss(pred, target, 0), mse(pred, target))
    print("  PASS test_bands_zero_is_plain_mse")


def test_flat_residual_has_no_high_frequency():
    # a constant offset is entirely low-frequency
    pred = torch.ones(1, 4, 32, 32)
    target = torch.zeros(1, 4, 32, 32)
    loss = highpass_residual_loss(pred, target, 1)
    assert loss.max().item() < 1e-6, loss.max().item()
    assert mse(pred, target).mean().item() == 1.0
    print("  PASS test_flat_residual_has_no_high_frequency")


def test_finest_band_survives():
    # a zero-mean 1px checkerboard is nothing but the finest band
    base = torch.full((1, 1, 32, 32), -1.0)
    base[..., ::2, ::2] = 1.0
    base[..., 1::2, 1::2] = 1.0
    target = torch.zeros_like(base)
    full = mse(base, target).mean().item()
    high = highpass_residual_loss(base, target, 1).mean().item()
    assert full > 0
    assert high / full > 0.95, high / full
    print("  PASS test_finest_band_survives")


def test_coarse_structure_is_dropped():
    # a single smooth period across the frame is almost all coarse structure
    xs = torch.linspace(0, 2 * torch.pi, 64)
    ramp = torch.sin(xs).view(1, 1, 64, 1).expand(1, 1, 64, 64)
    target = torch.zeros_like(ramp)
    full = mse(ramp, target).mean().item()
    finest = highpass_residual_loss(ramp, target, 1).mean().item()
    wide = highpass_residual_loss(ramp, target, 3).mean().item()
    assert full > 0
    assert finest / full < 0.01, finest / full
    assert wide / full < 0.25, wide / full
    # keeping more fine bands keeps more of the (still small) signal
    assert wide > finest
    print("  PASS test_coarse_structure_is_dropped")


def test_video_shape_matches_frame_loss():
    pred = torch.randn(2, 4, 3, 16, 16)
    target = torch.randn(2, 4, 3, 16, 16)
    loss = highpass_residual_loss(pred, target, 2)
    assert loss.shape == pred.shape, loss.shape
    # per-frame path must equal treating frames independently
    frames = highpass_residual_loss(
        pred.transpose(1, 2).flatten(0, 1),
        target.transpose(1, 2).flatten(0, 1),
        2,
    )
    assert torch.allclose(loss.transpose(1, 2).flatten(0, 1), frames, atol=1e-6)
    print("  PASS test_video_shape_matches_frame_loss")


def test_shape_mismatch_raises():
    try:
        highpass_residual_loss(torch.zeros(1, 4, 8, 8), torch.zeros(1, 4, 8, 16), 1)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for mismatched shapes")
    print("  PASS test_shape_mismatch_raises")


def test_config_validation():
    from toolkit.config_modules import DatasetConfig, TrainConfig

    assert TrainConfig().loss_highpass_bands == 0
    assert TrainConfig(loss_highpass_bands=2).loss_highpass_bands == 2

    try:
        TrainConfig(loss_highpass_bands=2, loss_type='mae')
    except ValueError as e:
        assert "loss_type" in str(e)
    else:
        raise AssertionError("expected ValueError for high-pass loss with mae")

    try:
        TrainConfig(loss_highpass_bands=9)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for out-of-range bands")

    assert DatasetConfig(folder_path="x").loss_highpass_bands is None
    assert DatasetConfig(folder_path="x", loss_highpass_bands=0).loss_highpass_bands == 0
    assert DatasetConfig(folder_path="x", loss_highpass_bands=2).loss_highpass_bands == 2
    try:
        DatasetConfig(folder_path="x", loss_highpass_bands=9)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for out-of-range dataset bands")
    print("  PASS test_config_validation")


if __name__ == "__main__":
    print("=== highpass loss ===")
    test_bands_zero_is_plain_mse()
    test_flat_residual_has_no_high_frequency()
    test_finest_band_survives()
    test_coarse_structure_is_dropped()
    test_video_shape_matches_frame_loss()
    test_shape_mismatch_raises()
    test_config_validation()
    print("all highpass loss tests passed")
