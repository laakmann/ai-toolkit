#!/usr/bin/env python3
"""Tests for the per-dataset loss log (loss_by_dataset/...).

The batch is reduced to a scalar inside calculate_loss, so the log used to
report that same number once per dataset in the batch. With datasets able to
set loss_multiplier and their own loss type, that reading is wrong; this checks
the per-sample path that replaces it.

Run: .venv/bin/python testing/test_loss_by_dataset.py
"""
import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def make_trainer(per_sample, log_raw=False):
    # Imported here so the rest of the python suite does not pay for loading the
    # full trainer stack.
    from extensions_built_in.sd_trainer.SDTrainer import SDTrainer

    trainer = SimpleNamespace()
    trainer.train_config = SimpleNamespace(
        log_loss_by_dataset=True,
        log_loss_by_dataset_raw=log_raw,
    )
    trainer.additional_logs = {}
    trainer._step_per_sample_loss = per_sample
    # the real implementation walks folder paths; identity is all this needs
    trainer._dataset_metric_key = lambda file_item, include_subdir=True: file_item.key
    trainer._log_loss_by_dataset = SDTrainer._log_loss_by_dataset.__get__(trainer)
    return trainer


def test_groups_per_sample_values_by_dataset():
    per_sample = torch.tensor([1.0, 3.0, 10.0, 30.0])
    batch = SimpleNamespace(
        file_items=[
            SimpleNamespace(key="concept"),
            SimpleNamespace(key="concept"),
            SimpleNamespace(key="seed"),
            SimpleNamespace(key="seed"),
        ],
        loss_multiplier_list=[1.0, 1.0, 1.0, 1.0],
    )
    trainer = make_trainer(per_sample)
    # the scalar the caller passes must be ignored when the vector is available
    trainer._log_loss_by_dataset(batch, effective_loss=torch.tensor(11.0))

    assert trainer.additional_logs["loss_by_dataset/concept/effective"] == 2.0
    assert trainer.additional_logs["loss_by_dataset/seed/effective"] == 20.0
    # the two datasets no longer report the same number
    assert (
        trainer.additional_logs["loss_by_dataset/concept/effective"]
        != trainer.additional_logs["loss_by_dataset/seed/effective"]
    )
    print("  PASS test_groups_per_sample_values_by_dataset")


def test_unreduced_residual_shape_is_handled():
    # calculate_loss hands over the [B, C, H, W] residual, not a [B] vector.
    # Gating on numel() would silently fall back to the batch scalar.
    per_sample = torch.stack([
        torch.full((2, 2, 2), 1.0),
        torch.full((2, 2, 2), 1.0),
        torch.full((2, 2, 2), 5.0),
        torch.full((2, 2, 2), 5.0),
    ])
    batch = SimpleNamespace(
        file_items=[
            SimpleNamespace(key="concept"),
            SimpleNamespace(key="concept"),
            SimpleNamespace(key="seed"),
            SimpleNamespace(key="seed"),
        ],
        loss_multiplier_list=[1.0, 1.0, 1.0, 1.0],
    )
    trainer = make_trainer(per_sample)
    trainer._log_loss_by_dataset(batch, effective_loss=torch.tensor(3.0))

    assert trainer.additional_logs["loss_by_dataset/concept/effective"] == 1.0
    assert trainer.additional_logs["loss_by_dataset/seed/effective"] == 5.0
    print("  PASS test_unreduced_residual_shape_is_handled")


def test_applies_each_group_its_own_multiplier():
    per_sample = torch.tensor([2.0, 2.0, 2.0, 2.0])
    batch = SimpleNamespace(
        file_items=[
            SimpleNamespace(key="concept"),
            SimpleNamespace(key="concept"),
            SimpleNamespace(key="seed"),
            SimpleNamespace(key="seed"),
        ],
        loss_multiplier_list=[1.0, 1.0, 0.5, 0.5],
    )
    trainer = make_trainer(per_sample)
    trainer._log_loss_by_dataset(batch, effective_loss=torch.tensor(1.5))

    assert trainer.additional_logs["loss_by_dataset/concept/effective"] == 2.0
    # 2.0 * 0.5, not 2.0 * the batch mean (0.75)
    assert trainer.additional_logs["loss_by_dataset/seed/effective"] == 1.0
    print("  PASS test_applies_each_group_its_own_multiplier")


def test_raw_is_the_unscaled_group_mean():
    per_sample = torch.tensor([4.0, 4.0, 8.0, 8.0])
    batch = SimpleNamespace(
        file_items=[
            SimpleNamespace(key="concept"),
            SimpleNamespace(key="concept"),
            SimpleNamespace(key="seed"),
            SimpleNamespace(key="seed"),
        ],
        loss_multiplier_list=[1.0, 1.0, 0.5, 0.5],
    )
    trainer = make_trainer(per_sample, log_raw=True)
    trainer._log_loss_by_dataset(batch, effective_loss=torch.tensor(5.0), raw_loss=torch.tensor(6.0))

    assert trainer.additional_logs["loss_by_dataset/seed/raw"] == 8.0
    assert trainer.additional_logs["loss_by_dataset/seed/effective"] == 4.0
    print("  PASS test_raw_is_the_unscaled_group_mean")


def test_falls_back_to_the_scalar_without_a_vector():
    batch = SimpleNamespace(
        file_items=[SimpleNamespace(key="concept"), SimpleNamespace(key="seed")],
        loss_multiplier_list=[1.0, 1.0],
    )
    trainer = make_trainer(per_sample=None)
    trainer._log_loss_by_dataset(batch, effective_loss=torch.tensor(7.0))

    assert trainer.additional_logs["loss_by_dataset/concept/effective"] == 7.0
    assert trainer.additional_logs["loss_by_dataset/seed/effective"] == 7.0
    print("  PASS test_falls_back_to_the_scalar_without_a_vector")


def test_non_finite_group_is_skipped():
    per_sample = torch.tensor([1.0, float("nan")])
    batch = SimpleNamespace(
        file_items=[SimpleNamespace(key="concept"), SimpleNamespace(key="seed")],
        loss_multiplier_list=[1.0, 1.0],
    )
    trainer = make_trainer(per_sample)
    trainer._log_loss_by_dataset(batch, effective_loss=torch.tensor(1.0))

    assert trainer.additional_logs["loss_by_dataset/concept/effective"] == 1.0
    assert "loss_by_dataset/seed/effective" not in trainer.additional_logs
    print("  PASS test_non_finite_group_is_skipped")


if __name__ == "__main__":
    print("=== loss by dataset ===")
    test_groups_per_sample_values_by_dataset()
    test_unreduced_residual_shape_is_handled()
    test_applies_each_group_its_own_multiplier()
    test_raw_is_the_unscaled_group_mean()
    test_falls_back_to_the_scalar_without_a_vector()
    test_non_finite_group_is_skipped()
    print("all loss by dataset tests passed")
