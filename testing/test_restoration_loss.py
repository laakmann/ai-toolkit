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
            cache_restoration_targets=True,
        ),
        device_torch=torch.device('cpu'),
        sd=sd,
        additional_logs={},
        _augmentation_restoration_warned=False,
        _restoration_latent_cache={},
    )
    # Bind the helper methods that the loss calls on `self`.
    trainer._encode_clean_latents_cached = lambda *args, **kwargs: SDTrainer._encode_clean_latents_cached(
        trainer, *args, **kwargs
    )
    trainer._restoration_cache_key = lambda file_item: SDTrainer._restoration_cache_key(trainer, file_item)
    return SDTrainer._compute_augmentation_restoration_loss, trainer, sd


def _make_batch(clean, *, weights, min_ts=None, max_ts=None, mask=None, file_items=None):
    count = clean.shape[0]
    return SimpleNamespace(
        unaugmented_tensor=clean,
        unaugmented_mask=torch.ones(count) if mask is None else torch.tensor(mask, dtype=torch.float32),
        augmentation_restoration_loss_weight_list=weights,
        augmentation_restoration_loss_min_t_list=min_ts if min_ts is not None else [None] * count,
        augmentation_restoration_loss_max_t_list=max_ts if max_ts is not None else [None] * count,
        file_items=file_items,
    )


def _make_file_item(path, *, random_crop=False, random_scale=False):
    config = SimpleNamespace(random_crop=random_crop, random_scale=random_scale)
    info = {
        'filename': os.path.basename(path),
        'scale_to_width': 64,
        'scale_to_height': 64,
        'crop_x': 0,
        'crop_y': 0,
        'crop_width': 64,
        'crop_height': 64,
        'latent_space_version': 1,
        'latent_version': 1,
    }
    return SimpleNamespace(
        path=path,
        dataset_config=config,
        get_latent_info_dict=lambda: dict(info),
    )


class _CountingEncode:
    def __init__(self, fn):
        self.fn = fn
        self.calls = 0
        self.batch_sizes = []

    def __call__(self, tensor):
        self.calls += 1
        self.batch_sizes.append(tensor.shape[0])
        return self.fn(tensor)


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


def test_clean_target_latent_is_cached():
    method, trainer, sd = _make_trainer()
    counter = _CountingEncode(sd.encode_images)
    sd.encode_images = counter
    noisy = torch.ones(1, 4, 2, 2)
    noise_pred = torch.ones(1, 4, 2, 2)
    clean = torch.zeros(1, 4, 2, 2)
    batch = _make_batch(clean, weights=[None], file_items=[_make_file_item('/tmp/char_a.png')])

    first = method(trainer, noise_pred, noisy, torch.tensor([250.0]), batch)
    calls_after_first = counter.calls
    second = method(trainer, noise_pred, noisy, torch.tensor([250.0]), batch)

    assert calls_after_first == 1, counter.calls
    assert counter.calls == 1, counter.calls
    assert torch.allclose(first, second), (first, second)
    print("  PASS test_clean_target_latent_is_cached")


def test_cache_disabled_reencodes_every_step():
    method, trainer, sd = _make_trainer()
    trainer.train_config.cache_restoration_targets = False
    counter = _CountingEncode(sd.encode_images)
    sd.encode_images = counter
    noisy = torch.ones(1, 4, 2, 2)
    noise_pred = torch.ones(1, 4, 2, 2)
    clean = torch.zeros(1, 4, 2, 2)
    batch = _make_batch(clean, weights=[None], file_items=[_make_file_item('/tmp/char_a.png')])

    method(trainer, noise_pred, noisy, torch.tensor([250.0]), batch)
    method(trainer, noise_pred, noisy, torch.tensor([250.0]), batch)

    assert counter.calls == 2, counter.calls
    print("  PASS test_cache_disabled_reencodes_every_step")


def test_random_crop_bypasses_cache():
    method, trainer, sd = _make_trainer()
    counter = _CountingEncode(sd.encode_images)
    sd.encode_images = counter
    noisy = torch.ones(1, 4, 2, 2)
    noise_pred = torch.ones(1, 4, 2, 2)
    clean = torch.zeros(1, 4, 2, 2)
    batch = _make_batch(
        clean,
        weights=[None],
        file_items=[_make_file_item('/tmp/char_a.png', random_crop=True)],
    )

    method(trainer, noise_pred, noisy, torch.tensor([250.0]), batch)
    method(trainer, noise_pred, noisy, torch.tensor([250.0]), batch)

    assert counter.calls == 2, counter.calls
    print("  PASS test_random_crop_bypasses_cache")


def test_cache_skips_masked_slots():
    method, trainer, sd = _make_trainer()
    counter = _CountingEncode(sd.encode_images)
    sd.encode_images = counter
    noisy = torch.ones(2, 4, 2, 2)
    noise_pred = torch.ones(2, 4, 2, 2)
    clean = torch.zeros(2, 4, 2, 2)
    batch = _make_batch(
        clean,
        weights=[None, None],
        mask=[0.0, 1.0],
        file_items=[
            _make_file_item('/tmp/char_a.png'),
            _make_file_item('/tmp/char_b.png'),
        ],
    )

    method(trainer, noise_pred, noisy, torch.tensor([250.0, 250.0]), batch)

    # Only the unmasked item needs encoding.
    assert counter.calls == 1, counter.calls
    assert counter.batch_sizes == [1], counter.batch_sizes
    print("  PASS test_cache_skips_masked_slots")


def test_cache_key_includes_path_and_preprocessing():
    method, trainer, sd = _make_trainer()
    counter = _CountingEncode(sd.encode_images)
    sd.encode_images = counter
    noisy = torch.ones(2, 4, 2, 2)
    noise_pred = torch.ones(2, 4, 2, 2)
    clean = torch.zeros(2, 4, 2, 2)
    batch = _make_batch(
        clean,
        weights=[None, None],
        file_items=[
            _make_file_item('/tmp/char_a.png'),
            _make_file_item('/tmp/char_b.png'),
        ],
    )

    method(trainer, noise_pred, noisy, torch.tensor([250.0, 250.0]), batch)
    method(trainer, noise_pred, noisy, torch.tensor([250.0, 250.0]), batch)

    # Two distinct items encoded once, then both served from cache.
    assert counter.calls == 1, counter.calls
    assert counter.batch_sizes == [2], counter.batch_sizes
    assert len(trainer._restoration_latent_cache) == 2
    print("  PASS test_cache_key_includes_path_and_preprocessing")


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
    test_clean_target_latent_is_cached()
    test_cache_disabled_reencodes_every_step()
    test_random_crop_bypasses_cache()
    test_cache_skips_masked_slots()
    test_cache_key_includes_path_and_preprocessing()
    print("All restoration loss tests passed.")
