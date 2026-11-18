#!/usr/bin/env python3
"""Tests for the per-dataset loss type (datasets[].loss_type).

Covers the config surface, the inheritance/contradiction resolution, the
path checks that keep the override from being silently ignored, and the
per-sample dispatch that lets one batch carry two metrics.

Run: .venv/bin/python testing/test_dataset_loss_type.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from toolkit.config_modules import (
    DatasetConfig,
    TrainConfig,
    effective_loss_settings,
    validate_per_dataset_loss_override,
)
from toolkit.util.losses import (
    PER_SAMPLE_LOSS_TYPES,
    assemble_per_sample_loss,
    group_batch_indices,
    highpass_residual_loss,
    pseudo_huber_residual_loss,
)


def mse(a, b):
    return torch.nn.functional.mse_loss(a.float(), b.float(), reduction="none")


def mae(a, b):
    return torch.nn.functional.l1_loss(a.float(), b.float(), reduction="none")


def ph(a, b, delta=0.1):
    return pseudo_huber_residual_loss(a, b, delta=delta)


COMPUTE = {
    "mse": lambda loss_type, p, t, ts: mse(p, t),
    "mae": lambda loss_type, p, t, ts: mae(p, t),
    "pseudo_huber": lambda loss_type, p, t, ts: ph(p, t),
}


def compute(loss_type, pred, target, timesteps):
    return COMPUTE[loss_type](loss_type, pred, target, timesteps)


def expect_raises(fn, needle):
    try:
        fn()
    except ValueError as e:
        assert needle in str(e), f"expected {needle!r} in {str(e)!r}"
        return
    raise AssertionError(f"expected ValueError containing {needle!r}")


# ---------------------------------------------------------------------------
# config surface
# ---------------------------------------------------------------------------

def test_config_defaults_and_overrides():
    assert DatasetConfig(folder_path="x").loss_type is None
    assert DatasetConfig(folder_path="x", loss_type=None).loss_type is None
    for value in PER_SAMPLE_LOSS_TYPES:
        assert DatasetConfig(folder_path="x", loss_type=value).loss_type == value
    # case is normalized like the other enum-ish dataset fields
    assert DatasetConfig(folder_path="x", loss_type="Pseudo_Huber").loss_type == "pseudo_huber"
    print("  PASS test_config_defaults_and_overrides")


def test_config_rejects_batch_level_types_with_reason():
    for value in ("wavelet", "band", "stepped", "mean_flow"):
        expect_raises(
            lambda v=value: DatasetConfig(folder_path="x", loss_type=v),
            "cannot be set per dataset",
        )
    # a genuine typo still reads as a typo
    expect_raises(
        lambda: DatasetConfig(folder_path="x", loss_type="msee"),
        "Unknown dataset loss_type",
    )
    print("  PASS test_config_rejects_batch_level_types_with_reason")


# ---------------------------------------------------------------------------
# grouping / dispatch
# ---------------------------------------------------------------------------

def test_group_batch_indices():
    assert group_batch_indices(["mse", "pseudo_huber", "mse"]) == {"mse": [0, 2], "pseudo_huber": [1]}
    assert group_batch_indices(["mse"]) == {"mse": [0]}
    assert group_batch_indices([]) == {}
    # specs are tuples, which must group as a whole
    assert group_batch_indices([("mse", 0), ("mse", 2), ("mse", 0)]) == {
        ("mse", 0): [0, 2],
        ("mse", 2): [1],
    }
    print("  PASS test_group_batch_indices")


def test_uniform_batch_matches_the_plain_path():
    torch.manual_seed(0)
    pred = torch.randn(4, 4, 8, 8)
    target = torch.randn(4, 4, 8, 8)
    timesteps = torch.tensor([100.0, 200.0, 300.0, 400.0])

    for loss_type in PER_SAMPLE_LOSS_TYPES:
        specs = [(loss_type, 0)] * 4
        mixed, bands = assemble_per_sample_loss(specs, pred, target, timesteps, compute)
        plain = COMPUTE[loss_type](loss_type, pred, target, timesteps)
        # bit-identical, not just close: the single-type path must not drift
        assert torch.equal(mixed, plain), loss_type
        assert bands == 0
    print("  PASS test_uniform_batch_matches_the_plain_path")


def test_mixed_batch_applies_each_metric_to_its_own_samples():
    torch.manual_seed(1)
    pred = torch.randn(4, 4, 8, 8)
    target = torch.randn(4, 4, 8, 8)
    timesteps = torch.tensor([10.0, 20.0, 30.0, 40.0])

    specs = [("mse", 0), ("pseudo_huber", 0), ("mae", 0), ("mse", 0)]
    mixed, bands = assemble_per_sample_loss(specs, pred, target, timesteps, compute)

    assert mixed.shape == pred.shape
    assert mixed.dtype == torch.float32
    assert bands == 0
    assert torch.equal(mixed[0], mse(pred[0:1], target[0:1])[0])
    assert torch.equal(mixed[3], mse(pred[3:4], target[3:4])[0])
    assert torch.equal(mixed[1], ph(pred[1:2], target[1:2])[0])
    assert torch.equal(mixed[2], mae(pred[2:3], target[2:3])[0])
    # the metrics really do differ on this data, so the assertions above matter
    assert not torch.allclose(mixed[0], mixed[1])
    print("  PASS test_mixed_batch_applies_each_metric_to_its_own_samples")


def test_highpass_bands_are_per_sample():
    torch.manual_seed(2)
    # smooth ramp: mostly low frequency, so the high-pass metric is much smaller
    ramp = torch.linspace(0, 1, 32).view(1, 1, 1, 32).expand(2, 4, 32, 32).clone()
    target = torch.zeros_like(ramp)
    timesteps = torch.tensor([10.0, 10.0])

    specs = [("mse", 0), ("mse", 2)]
    mixed, bands = assemble_per_sample_loss(specs, ramp, target, timesteps, compute)

    assert bands == 2
    assert torch.equal(mixed[0], mse(ramp[0:1], target[0:1])[0])
    assert torch.equal(mixed[1], highpass_residual_loss(ramp[1:2], target[1:2], 2)[0])
    assert mixed[1].mean() < mixed[0].mean()
    print("  PASS test_highpass_bands_are_per_sample")


def test_dispatch_rejects_batch_level_metric_and_empty_batch():
    pred = torch.randn(2, 4, 8, 8)
    target = torch.randn(2, 4, 8, 8)
    timesteps = torch.zeros(2)
    expect_raises(
        lambda: assemble_per_sample_loss([("wavelet", 0), ("mse", 0)], pred, target, timesteps, compute),
        "not computed elementwise",
    )
    expect_raises(
        lambda: assemble_per_sample_loss([], pred, target, timesteps, compute),
        "empty batch",
    )
    print("  PASS test_dispatch_rejects_batch_level_metric_and_empty_batch")


# ---------------------------------------------------------------------------
# inheritance and contradiction
# ---------------------------------------------------------------------------

def test_effective_loss_settings_inherits():
    train = TrainConfig()
    plain = DatasetConfig(folder_path="x")
    assert effective_loss_settings(plain, train) == ("mse", 0)

    train_ph = TrainConfig(loss_type="pseudo_huber", loss_highpass_bands=0)
    assert effective_loss_settings(plain, train_ph) == ("pseudo_huber", 0)
    assert effective_loss_settings(DatasetConfig(folder_path="x", loss_type="mae"), train_ph) == ("mae", 0)

    # inheriting bands while overriding the metric is fine as long as they agree
    assert effective_loss_settings(
        DatasetConfig(folder_path="x", loss_highpass_bands=0), train_ph
    ) == ("pseudo_huber", 0)
    assert effective_loss_settings(
        DatasetConfig(folder_path="x", loss_type="mse", loss_highpass_bands=2),
        TrainConfig(loss_type="mae"),
    ) == ("mse", 2)
    print("  PASS test_effective_loss_settings_inherits")


def test_effective_loss_settings_rejects_contradiction():
    # the dataset picks a metric that the inherited global high-pass override
    # would replace -- this is the case that used to pass every single-field check
    expect_raises(
        lambda: effective_loss_settings(
            DatasetConfig(folder_path="x", loss_type="mae"),
            TrainConfig(loss_highpass_bands=2),
        ),
        "requires loss_type: mse",
    )
    print("  PASS test_effective_loss_settings_rejects_contradiction")


def test_resolve_batch_loss_specs_per_item():
    from types import SimpleNamespace

    from toolkit.config_modules import resolve_batch_loss_specs

    concept = DatasetConfig(folder_path="concept")
    seed = DatasetConfig(folder_path="seed", loss_type="pseudo_huber")
    items = [
        SimpleNamespace(dataset_config=concept),
        SimpleNamespace(dataset_config=seed),
        SimpleNamespace(dataset_config=concept),
        SimpleNamespace(dataset_config=seed),
    ]
    train = TrainConfig()

    assert resolve_batch_loss_specs(items, train, 4) == [
        ("mse", 0),
        ("pseudo_huber", 0),
        ("mse", 0),
        ("pseudo_huber", 0),
    ]
    # a batch that does not line up with the item list falls back to the first
    # item rather than failing the run
    assert resolve_batch_loss_specs(items, train, 2) == [("mse", 0), ("mse", 0)]
    # no items at all (some video / audio batches): plain global settings
    assert resolve_batch_loss_specs([], train, 3) == [("mse", 0)] * 3
    print("  PASS test_resolve_batch_loss_specs_per_item")


def test_validate_override_on_bypass_paths():
    train = TrainConfig()
    plain = DatasetConfig(folder_path="x")
    # nothing set: no opinion
    validate_per_dataset_loss_override(plain, train)

    override = DatasetConfig(folder_path="x", loss_type="mae")
    validate_per_dataset_loss_override(override, train)

    expect_raises(
        lambda: validate_per_dataset_loss_override(override, TrainConfig(loss_type="wavelet")),
        "train.loss_type",
    )
    expect_raises(
        lambda: validate_per_dataset_loss_override(override, TrainConfig(loss_target="unaugmented")),
        "loss_target",
    )
    expect_raises(
        lambda: validate_per_dataset_loss_override(
            DatasetConfig(folder_path="x", loss_type="mae", unconditional_path="/data/blank"),
            train,
        ),
        "unconditional_path",
    )
    expect_raises(
        lambda: validate_per_dataset_loss_override(override, train, reason="the trainer uses a guided loss"),
        "guided loss",
    )
    # a bypass reason is irrelevant when nothing is overridden
    validate_per_dataset_loss_override(plain, train, reason="the trainer uses a guided loss")
    print("  PASS test_validate_override_on_bypass_paths")


if __name__ == "__main__":
    print("=== dataset loss type ===")
    test_config_defaults_and_overrides()
    test_config_rejects_batch_level_types_with_reason()
    test_group_batch_indices()
    test_uniform_batch_matches_the_plain_path()
    test_mixed_batch_applies_each_metric_to_its_own_samples()
    test_highpass_bands_are_per_sample()
    test_dispatch_rejects_batch_level_metric_and_empty_batch()
    test_effective_loss_settings_inherits()
    test_effective_loss_settings_rejects_contradiction()
    test_resolve_batch_loss_specs_per_item()
    test_validate_override_on_bypass_paths()
    print("all dataset loss type tests passed")
