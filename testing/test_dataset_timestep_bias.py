#!/usr/bin/env python3
"""Tests for the per-dataset timestep bias (content_or_style).

Run: .venv/bin/python testing/test_dataset_timestep_bias.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from toolkit.config_modules import DatasetConfig, TrainConfig


def test_dataset_default_is_inherit():
    assert DatasetConfig(folder_path="x").content_or_style is None
    assert DatasetConfig(folder_path="x", content_or_style=None).content_or_style is None
    print("  PASS test_dataset_default_is_inherit")


def test_dataset_accepts_values():
    for value in ('balanced', 'content', 'style'):
        assert DatasetConfig(folder_path="x", content_or_style=value).content_or_style == value
    print("  PASS test_dataset_accepts_values")


def test_dataset_rejects_unknown():
    try:
        DatasetConfig(folder_path="x", content_or_style="low")
    except ValueError as e:
        assert "content_or_style" in str(e)
    else:
        raise AssertionError("expected ValueError for unknown content_or_style")
    print("  PASS test_dataset_rejects_unknown")


def test_reg_bias_inherits_global():
    # the reg variant used to read the wrong key, so it always mirrored the
    # global value. Inheritance is kept, but it can now be set independently.
    assert TrainConfig(content_or_style='style').content_or_style_reg == 'style'
    assert TrainConfig(content_or_style='style').content_or_style == 'style'
    assert (
        TrainConfig(content_or_style='style', content_or_style_reg='balanced').content_or_style_reg
        == 'balanced'
    )
    assert TrainConfig().content_or_style_reg == 'balanced'
    print("  PASS test_reg_bias_inherits_global")


if __name__ == "__main__":
    print("=== dataset timestep bias ===")
    test_dataset_default_is_inherit()
    test_dataset_accepts_values()
    test_dataset_rejects_unknown()
    test_reg_bias_inherits_global()
    print("all dataset timestep bias tests passed")
