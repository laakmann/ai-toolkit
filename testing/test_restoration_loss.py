#!/usr/bin/env python3
"""Tests for the augmentation restoration loss helper.

Run: .venv/bin/python testing/test_restoration_loss.py
"""
import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from toolkit.util.losses import augmentation_restoration_loss


def test_identical_is_zero():
    x0 = torch.randn(2, 4, 8, 8)
    loss = augmentation_restoration_loss(x0, x0.clone())
    assert torch.allclose(loss, torch.zeros(())), loss
    print("  PASS test_identical_is_zero")


def test_known_delta():
    clean = torch.zeros(2, 4, 8, 8)
    x0 = clean + 1.0
    loss = augmentation_restoration_loss(x0, clean)
    assert torch.allclose(loss, torch.tensor(1.0)), loss
    print("  PASS test_known_delta")


def test_sample_weights_scale():
    clean = torch.zeros(2, 4, 2, 2)
    x0 = torch.ones(2, 4, 2, 2)
    weights = torch.tensor([1.0, 0.5])
    loss = augmentation_restoration_loss(x0, clean, weights)
    # per-sample loss is 1.0 for both; weighted sum / active count = (1 + 0.5) / 2.
    assert torch.allclose(loss, torch.tensor(0.75)), loss
    print("  PASS test_sample_weights_scale")


def test_zero_weights_are_excluded():
    clean = torch.zeros(2, 4, 2, 2)
    x0 = torch.zeros(2, 4, 2, 2)
    x0[1] = 2.0  # second sample has MSE 4.0
    weights = torch.tensor([0.0, 1.0])
    loss = augmentation_restoration_loss(x0, clean, weights)
    assert torch.allclose(loss, torch.tensor(4.0)), loss
    print("  PASS test_zero_weights_are_excluded")


def test_all_zero_weights_is_zero():
    clean = torch.zeros(2, 4, 2, 2)
    x0 = torch.ones(2, 4, 2, 2)
    loss = augmentation_restoration_loss(x0, clean, torch.zeros(2))
    assert torch.allclose(loss, torch.zeros(())), loss
    print("  PASS test_all_zero_weights_is_zero")


def test_gradient_flows_to_prediction():
    clean = torch.zeros(2, 4, 2, 2)
    x0 = torch.ones(2, 4, 2, 2, requires_grad=True)
    loss = augmentation_restoration_loss(x0, clean)
    loss.backward()
    assert x0.grad is not None
    assert torch.isfinite(x0.grad).all()
    assert x0.grad.abs().sum() > 0
    print("  PASS test_gradient_flows_to_prediction")


def _make_trainer(*, global_weight=0.2, min_t=0.0, max_t=0.5):
    """Build the minimal stand-ins needed to call the trainer method on CPU."""
    from extensions_built_in.sd_trainer.SDTrainer import SDTrainer

    scheduler = SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1000))
    sd = SimpleNamespace(
        noise_scheduler=scheduler,
        x0_pred=False,
        is_flow_matching=True,
        # Identity VAE stub: the clean pixel tensor already has latent shape.
        encode_images=lambda tensor: tensor,
    )
    trainer = SimpleNamespace(
        train_config=SimpleNamespace(
            augmentation_restoration_loss_weight=global_weight,
            augmentation_restoration_loss_min_t=min_t,
            augmentation_restoration_loss_max_t=max_t,
        ),
        device_torch=torch.device('cpu'),
        sd=sd,
        additional_logs={},
        _augmentation_restoration_warned=False,
    )
    return SDTrainer._compute_augmentation_restoration_loss, trainer, sd


def _make_batch(clean, *, weights, min_ts=None, max_ts=None, mask=None):
    count = clean.shape[0]
    return SimpleNamespace(
        unaugmented_tensor=clean,
        unaugmented_mask=torch.ones(count) if mask is None else torch.tensor(mask, dtype=torch.float32),
        augmentation_restoration_loss_weight_list=weights,
        augmentation_restoration_loss_min_t_list=min_ts if min_ts is not None else [None] * count,
        augmentation_restoration_loss_max_t_list=max_ts if max_ts is not None else [None] * count,
    )


def test_flow_matching_x0_conversion():
    method, trainer, _sd = _make_trainer()
    noisy = torch.ones(1, 4, 2, 2)
    noise_pred = torch.ones(1, 4, 2, 2)
    # t = 250/1000 -> x0 = 1 - 0.25 = 0.75; clean = 0 -> MSE 0.5625.
    timesteps = torch.tensor([250.0])
    clean = torch.zeros(1, 4, 2, 2)
    batch = _make_batch(clean, weights=[None])

    loss = method(trainer, noise_pred, noisy, timesteps, batch)

    assert torch.allclose(loss, torch.tensor(0.75 ** 2 * 0.2)), loss
    assert abs(trainer.additional_logs['loss/augmentation_restoration'] - 0.75 ** 2) < 1e-6
    assert abs(trainer.additional_logs['loss/augmentation_restoration_applied'] - 0.75 ** 2 * 0.2) < 1e-6
    print("  PASS test_flow_matching_x0_conversion")


def test_timestep_window_excludes_sample():
    method, trainer, _sd = _make_trainer(max_t=0.5)
    noisy = torch.ones(1, 4, 2, 2)
    noise_pred = torch.ones(1, 4, 2, 2)
    clean = torch.zeros(1, 4, 2, 2)
    batch = _make_batch(clean, weights=[None])

    loss = method(trainer, noise_pred, noisy, torch.tensor([800.0]), batch)

    assert torch.allclose(loss, torch.zeros(())), loss
    assert trainer.additional_logs == {}
    print("  PASS test_timestep_window_excludes_sample")


def test_padding_mask_excludes_sample():
    method, trainer, _sd = _make_trainer()
    noisy = torch.ones(2, 4, 2, 2)
    noise_pred = torch.ones(2, 4, 2, 2)
    clean = torch.zeros(2, 4, 2, 2)
    batch = _make_batch(clean, weights=[None, None], mask=[0.0, 1.0])

    loss = method(trainer, noise_pred, noisy, torch.tensor([250.0, 250.0]), batch)

    # Only the second sample contributes; both have identical MSE, so the
    # padded sample must not dilute the result.
    assert torch.allclose(loss, torch.tensor(0.75 ** 2 * 0.2)), loss
    print("  PASS test_padding_mask_excludes_sample")


def test_per_dataset_override_enables_when_global_off():
    method, trainer, _sd = _make_trainer(global_weight=0.0)
    noisy = torch.ones(1, 4, 2, 2)
    noise_pred = torch.ones(1, 4, 2, 2)
    clean = torch.zeros(1, 4, 2, 2)
    batch = _make_batch(clean, weights=[0.3])

    loss = method(trainer, noise_pred, noisy, torch.tensor([250.0]), batch)

    assert torch.allclose(loss, torch.tensor(0.75 ** 2 * 0.3)), loss
    print("  PASS test_per_dataset_override_enables_when_global_off")


def test_shape_mismatch_returns_zero_and_warns():
    method, trainer, sd = _make_trainer()
    sd.encode_images = lambda tensor: tensor[:, :2]  # wrong channel count
    noisy = torch.ones(1, 4, 2, 2)
    noise_pred = torch.ones(1, 4, 2, 2)
    clean = torch.zeros(1, 4, 2, 2)
    batch = _make_batch(clean, weights=[None])

    loss = method(trainer, noise_pred, noisy, torch.tensor([250.0]), batch)

    assert torch.allclose(loss, torch.zeros(())), loss
    assert trainer._augmentation_restoration_warned is True
    print("  PASS test_shape_mismatch_returns_zero_and_warns")


def test_encode_failure_returns_zero_and_warns():
    method, trainer, sd = _make_trainer()

    def _boom(_tensor):
        raise RuntimeError('vae exploded')

    sd.encode_images = _boom
    noisy = torch.ones(1, 4, 2, 2)
    noise_pred = torch.ones(1, 4, 2, 2)
    clean = torch.zeros(1, 4, 2, 2)
    batch = _make_batch(clean, weights=[None])

    loss = method(trainer, noise_pred, noisy, torch.tensor([250.0]), batch)

    assert torch.allclose(loss, torch.zeros(())), loss
    assert trainer._augmentation_restoration_warned is True
    print("  PASS test_encode_failure_returns_zero_and_warns")


def test_x0_prediction_model_uses_prediction_directly():
    method, trainer, sd = _make_trainer()
    sd.x0_pred = True
    noisy = torch.ones(1, 4, 2, 2)
    noise_pred = torch.full((1, 4, 2, 2), 2.0)
    clean = torch.zeros(1, 4, 2, 2)
    batch = _make_batch(clean, weights=[None])

    loss = method(trainer, noise_pred, noisy, torch.tensor([250.0]), batch)

    assert torch.allclose(loss, torch.tensor(4.0 * 0.2)), loss
    print("  PASS test_x0_prediction_model_uses_prediction_directly")


def _make_ddpm_trainer(prediction_type):
    method, trainer, sd = _make_trainer()
    sd.is_flow_matching = False
    sd.prediction_type = prediction_type
    sd.noise_scheduler.alphas_cumprod = torch.full((1000,), 0.5)
    return method, trainer


def test_ddpm_epsilon_x0_conversion():
    method, trainer = _make_ddpm_trainer('epsilon')
    noisy = torch.ones(1, 4, 2, 2)
    noise_pred = torch.zeros(1, 4, 2, 2)
    clean = torch.zeros(1, 4, 2, 2)
    batch = _make_batch(clean, weights=[None])

    loss = method(trainer, noise_pred, noisy, torch.tensor([0.0]), batch)

    # x0 = 1 / sqrt(0.5) -> MSE = 2.0 -> weighted by 0.2.
    assert torch.allclose(loss, torch.tensor(2.0 * 0.2)), loss
    print("  PASS test_ddpm_epsilon_x0_conversion")


def test_ddpm_v_prediction_x0_conversion():
    method, trainer = _make_ddpm_trainer('v_prediction')
    noisy = torch.ones(1, 4, 2, 2)
    noise_pred = torch.zeros(1, 4, 2, 2)
    clean = torch.zeros(1, 4, 2, 2)
    batch = _make_batch(clean, weights=[None])

    loss = method(trainer, noise_pred, noisy, torch.tensor([0.0]), batch)

    # x0 = sqrt(0.5) -> MSE = 0.5 -> weighted by 0.2.
    assert torch.allclose(loss, torch.tensor(0.5 * 0.2)), loss
    print("  PASS test_ddpm_v_prediction_x0_conversion")


if __name__ == "__main__":
    test_identical_is_zero()
    test_known_delta()
    test_sample_weights_scale()
    test_zero_weights_are_excluded()
    test_all_zero_weights_is_zero()
    test_gradient_flows_to_prediction()
    test_flow_matching_x0_conversion()
    test_timestep_window_excludes_sample()
    test_padding_mask_excludes_sample()
    test_per_dataset_override_enables_when_global_off()
    test_shape_mismatch_returns_zero_and_warns()
    test_encode_failure_returns_zero_and_warns()
    test_x0_prediction_model_uses_prediction_directly()
    test_ddpm_epsilon_x0_conversion()
    test_ddpm_v_prediction_x0_conversion()
    print("All restoration loss tests passed.")
