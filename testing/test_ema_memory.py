#!/usr/bin/env python3
"""Tests for the EMA's temporary parameter copy.

`store()` clones every trainable parameter so `copy_to()` can put the averaged weights in
place, and `restore()` puts the live weights back. The clone used to stay referenced for the
rest of the run, so after the first preview/save the process held two extra copies of the
trainable set instead of one. These tests pin the swap semantics and the release.

Run: .venv/bin/python testing/test_ema_memory.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from toolkit.ema import ExponentialMovingAverage


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Parameter(torch.arange(4, dtype=torch.float32))
        self.b = torch.nn.Parameter(torch.ones(2, 3))


def make_ema(decay=0.5):
    model = Tiny()
    ema = ExponentialMovingAverage(model.parameters(), decay=decay)
    return model, ema


def live(model):
    return [p.detach().clone() for p in model.parameters()]


def assert_params_equal(model, expected):
    for param, want in zip(model.parameters(), expected):
        assert torch.equal(param.detach(), want), (param, want)


def test_shadow_is_a_copy():
    model, ema = make_ema()
    assert len(ema.shadow_params) == len(list(model.parameters()))
    for shadow, param in zip(ema.shadow_params, model.parameters()):
        assert shadow.data_ptr() != param.data_ptr()
        assert torch.equal(shadow, param)
    assert ema.collected_params is None
    print("  PASS test_shadow_is_a_copy")


def test_update_moves_shadow_toward_live():
    model, ema = make_ema(decay=0.5)
    with torch.no_grad():
        for param in model.parameters():
            param.add_(2.0)
    ema.update()
    for shadow, param in zip(ema.shadow_params, model.parameters()):
        # shadow <- 0.5 * old_shadow + 0.5 * live
        expected = (param - 1.0)  # old shadow was param - 2.0
        assert torch.allclose(shadow, expected), (shadow, param)
    print("  PASS test_update_moves_shadow_toward_live")


def test_eval_then_train_restores_and_frees_the_copy():
    model, ema = make_ema()
    with torch.no_grad():
        for param in model.parameters():
            param.add_(1.0)
    before_swap = live(model)

    ema.eval()
    # averaged weights are in place and the live weights are held aside
    assert ema.collected_params is not None
    assert len(ema.collected_params) == len(before_swap)
    assert_params_equal(model, ema.shadow_params)

    ema.train()
    assert_params_equal(model, before_swap)
    assert ema.collected_params is None, "the stored copy outlived the swap"
    print("  PASS test_eval_then_train_restores_and_frees_the_copy")


def test_average_parameters_frees_after_use():
    model, ema = make_ema()
    with ema.average_parameters():
        assert ema.collected_params is not None
    assert ema.collected_params is None
    print("  PASS test_average_parameters_frees_after_use")


def test_second_swap_still_works():
    model, ema = make_ema()
    for step in range(2):
        with torch.no_grad():
            for param in model.parameters():
                param.add_(1.0)
        before_swap = live(model)
        ema.eval()
        ema.train()
        assert_params_equal(model, before_swap)
        assert ema.collected_params is None
    print("  PASS test_second_swap_still_works")


def test_restore_without_store_raises():
    _, ema = make_ema()
    try:
        ema.restore()
    except RuntimeError as e:
        assert "store()" in str(e)
    else:
        raise AssertionError("restore() without store() should raise")
    print("  PASS test_restore_without_store_raises")


if __name__ == "__main__":
    print("=== ema memory ===")
    test_shadow_is_a_copy()
    test_update_moves_shadow_toward_live()
    test_eval_then_train_restores_and_frees_the_copy()
    test_average_parameters_frees_after_use()
    test_second_swap_still_works()
    test_restore_without_store_raises()
    print("all ema memory tests passed")
