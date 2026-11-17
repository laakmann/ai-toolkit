#!/usr/bin/env python3
"""Tests for the configurable pseudo-Huber delta and its optional sigma scaling.

Run: .venv/bin/python testing/test_pseudo_huber_delta.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from toolkit.config_modules import TrainConfig
from toolkit.util.losses import (
    pseudo_huber_delta,
    pseudo_huber_residual_loss,
)


def mse(a, b):
    return torch.nn.functional.mse_loss(a, b, reduction="none")


def mae(a, b):
    return torch.nn.functional.l1_loss(a, b, reduction="none")


def test_large_delta_is_quadratic():
    # In the quadratic regime sqrt(x^2 + d^2) - d ~= x^2 / (2d), so 2*d*loss
    # reproduces the squared residual exactly. That is the MSE-like behaviour,
    # and it means a large residual steers the step proportionally.
    # Keep residuals well under delta so the quadratic expansion is accurate and
    # float32 cancellation in sqrt(x^2 + d^2) - d stays negligible.
    pred = torch.randn(2, 4, 16, 16) * 0.01
    target = torch.zeros_like(pred)
    delta = 1.0
    loss = pseudo_huber_residual_loss(pred, target, delta=delta)
    # Compare the mean: individual near-zero elements lose all precision in the
    # float32 sqrt(x^2 + d^2) - d subtraction, but their contribution is ~0.
    assert torch.allclose(
        2 * delta * loss.mean(), mse(pred, target).mean(), rtol=2e-3, atol=0
    )
    print("  PASS test_large_delta_is_quadratic")


def test_small_delta_matches_mae():
    pred = torch.randn(2, 4, 16, 16)
    target = torch.randn(2, 4, 16, 16)
    loss = pseudo_huber_residual_loss(pred, target, delta=1e-6)
    # the -delta offset is negligible, so this is plain L1
    assert torch.allclose(loss, mae(pred, target), atol=1e-5)
    print("  PASS test_small_delta_matches_mae")


def test_default_reproduces_hardcoded_value():
    # regression: delta 0.01 must reproduce the previous inline expression
    pred = torch.randn(2, 4, 16, 16)
    target = torch.randn(2, 4, 16, 16)
    diff = pred.float() - target.float()
    c = 0.01
    expected = torch.sqrt(diff.pow(2) + c ** 2) - c
    got = pseudo_huber_residual_loss(pred, target, delta=0.01)
    assert torch.allclose(got, expected)
    print("  PASS test_default_reproduces_hardcoded_value")


def test_sigma_scaling_changes_delta_per_sample():
    delta, kappa = 0.05, 2.0
    sigma = torch.tensor([0.0, 0.5, 1.0])
    assert torch.allclose(
        pseudo_huber_delta(delta, sigma=sigma, sigma_scale=kappa),
        torch.tensor([0.05, 0.10, 0.15]),
    )
    # a per-sample delta of 0.05 / 0.10 / 0.15 must match a manual computation
    pred = torch.randn(3, 4, 8, 8)
    target = torch.zeros_like(pred)
    got = pseudo_huber_residual_loss(pred, target, delta, sigma=sigma, sigma_scale=kappa)
    manual = []
    for idx, d in enumerate([0.05, 0.10, 0.15]):
        manual.append(torch.sqrt((pred[idx] - target[idx]).pow(2) + d ** 2) - delta)
    manual = torch.stack(manual)
    assert torch.allclose(got, manual)
    print("  PASS test_sigma_scaling_changes_delta_per_sample")


def test_sigma_scale_zero_is_fixed():
    pred = torch.randn(2, 4, 8, 8)
    target = torch.zeros_like(pred)
    sigma = torch.tensor([0.0, 1.0])
    fixed = pseudo_huber_residual_loss(pred, target, 0.05, sigma=sigma, sigma_scale=0.0)
    plain = pseudo_huber_residual_loss(pred, target, 0.05)
    assert torch.allclose(fixed, plain)
    print("  PASS test_sigma_scale_zero_is_fixed")


def test_small_delta_bounds_the_gradient():
    # the core claim: with a tiny delta the per-element gradient is ~sign(x),
    # so a large residual cannot steer the step harder than a small one.
    pred = torch.tensor([[[[1e-3, 5.0]]]])
    target = torch.zeros_like(pred)
    pred.requires_grad_(True)
    pseudo_huber_residual_loss(pred, target, delta=1e-6).sum().backward()
    grad = pred.grad.abs()
    assert torch.allclose(grad, torch.ones_like(grad), atol=1e-3), grad
    print("  PASS test_small_delta_bounds_the_gradient")


def test_sigma_count_mismatch_raises():
    pred = torch.randn(2, 4, 8, 8)
    target = torch.zeros_like(pred)
    try:
        pseudo_huber_residual_loss(pred, target, 0.05, sigma=torch.tensor([0.0]), sigma_scale=1.0)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for wrong sigma count")
    print("  PASS test_sigma_count_mismatch_raises")


def test_video_shape_matches_frame_loss():
    pred = torch.randn(2, 4, 3, 8, 8)
    target = torch.zeros_like(pred)
    loss = pseudo_huber_residual_loss(
        pred, target, 0.05, sigma=torch.tensor([0.0, 1.0]), sigma_scale=1.0
    )
    assert loss.shape == pred.shape
    print("  PASS test_video_shape_matches_frame_loss")


def test_shape_mismatch_raises():
    try:
        pseudo_huber_residual_loss(torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 7), 0.05)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for shape mismatch")
    print("  PASS test_shape_mismatch_raises")


def test_config_validation():
    default = TrainConfig()
    assert default.loss_pseudo_huber_delta == 0.01
    assert default.loss_pseudo_huber_sigma_scale == 0.0

    assert TrainConfig(loss_pseudo_huber_delta=0.1).loss_pseudo_huber_delta == 0.1
    assert TrainConfig(loss_pseudo_huber_sigma_scale=2.0).loss_pseudo_huber_sigma_scale == 2.0

    for bad in (0.0, -0.5, float("nan"), float("inf")):
        try:
            TrainConfig(loss_pseudo_huber_delta=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for delta={bad}")

    try:
        TrainConfig(loss_pseudo_huber_sigma_scale=-1.0)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for negative sigma scale")
    print("  PASS test_config_validation")


if __name__ == "__main__":
    print("=== pseudo-huber delta ===")
    test_large_delta_is_quadratic()
    test_small_delta_matches_mae()
    test_default_reproduces_hardcoded_value()
    test_sigma_scaling_changes_delta_per_sample()
    test_sigma_scale_zero_is_fixed()
    test_small_delta_bounds_the_gradient()
    test_sigma_count_mismatch_raises()
    test_video_shape_matches_frame_loss()
    test_shape_mismatch_raises()
    test_config_validation()
    print("all pseudo-huber delta tests passed")
