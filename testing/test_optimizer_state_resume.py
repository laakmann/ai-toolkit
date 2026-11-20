#!/usr/bin/env python3
"""Tests for refusing an optimizer.pt written by a different optimizer.

Switching optimizer type on resume used to load the old state verbatim: torch AdamW
stores exp_avg/exp_avg_sq, bitsandbytes stores state1/state2, and
Optimizer.load_state_dict copies keys without validating them. The job then died on the
first step with `KeyError: 'state1'` (or trained on another optimizer's moments).

Run: .venv/bin/python testing/test_optimizer_state_resume.py
"""
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from toolkit.optimizer import (
    OPTIMIZER_STATE_FORMAT,
    optimizer_class_name,
    optimizer_state_mismatch_reason,
    package_optimizer_state,
    unpack_optimizer_state,
    unwrap_optimizer,
)


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(8, 4)

    def forward(self, x):
        return self.lin(x)


class FakeBitsandbytesOptimizer(torch.optim.Optimizer):
    # only the module matters to the compatibility check; no CUDA kernels are touched
    __module__ = "bitsandbytes.optim.optimizer"

    def __init__(self, params, lr=1e-3):
        super().__init__(params, {'lr': lr})

    def step(self, closure=None):
        return None


class FakeAcceleratedOptimizer:
    """Same shape accelerate's AcceleratedOptimizer presents: the real optimizer in .optimizer."""

    def __init__(self, optimizer):
        self.optimizer = optimizer


def make_adamw(lr=1e-3):
    torch.manual_seed(0)
    model = Tiny()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model(torch.randn(2, 8)).sum().backward()
    optimizer.step()
    return model, optimizer


def test_packaged_state_round_trips_same_optimizer():
    _, optimizer = make_adamw()
    saved = optimizer.state_dict()

    packaged = package_optimizer_state(optimizer)
    assert packaged['format'] == OPTIMIZER_STATE_FORMAT
    assert packaged['optimizer'] == optimizer_class_name(optimizer)

    # the real path: torch.save + torch.load(weights_only=True) must accept the tag
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'optimizer.pt')
        torch.save(packaged, path)
        on_disk = torch.load(path, weights_only=True)
    assert optimizer_state_mismatch_reason(on_disk, optimizer) is None

    restored = unpack_optimizer_state(on_disk)
    assert restored.keys() == saved.keys()
    assert len(restored['param_groups']) == len(saved['param_groups'])
    for key in saved['state']:
        for field, value in saved['state'][key].items():
            loaded = restored['state'][key][field]
            if isinstance(value, torch.Tensor):
                assert torch.equal(loaded, value), (key, field)
            else:
                assert loaded == value, (key, field)
    assert optimizer_state_mismatch_reason(packaged, optimizer) is None
    print("  PASS test_packaged_state_round_trips_same_optimizer")


def test_packaged_state_refuses_other_optimizer():
    _, adamw = make_adamw()
    packaged = package_optimizer_state(adamw)

    _, sgd = make_adamw()
    sgd = torch.optim.SGD(sgd.param_groups[0]['params'], lr=1e-3, momentum=0.9)
    reason = optimizer_state_mismatch_reason(packaged, sgd)
    assert reason is not None and 'AdamW' in reason and 'SGD' in reason, reason

    bnb_like = FakeBitsandbytesOptimizer(sgd.param_groups[0]['params'])
    reason = optimizer_state_mismatch_reason(packaged, bnb_like)
    assert reason is not None and 'bitsandbytes' in reason, reason
    print("  PASS test_packaged_state_refuses_other_optimizer")


def test_legacy_torch_state_refused_for_bitsandbytes():
    # exactly the reported case: AdamW optimizer.pt resumed with AdamW8bit
    _, adamw = make_adamw()
    legacy = adamw.state_dict()  # untagged, as written before this fix
    assert 'format' not in legacy

    bnb_like = FakeBitsandbytesOptimizer(adamw.param_groups[0]['params'])
    reason = optimizer_state_mismatch_reason(legacy, bnb_like)
    assert reason is not None and 'torch-style' in reason, reason
    print("  PASS test_legacy_torch_state_refused_for_bitsandbytes")


def test_legacy_bitsandbytes_state_refused_for_torch():
    optimizer = FakeBitsandbytesOptimizer(Tiny().parameters())
    param = optimizer.param_groups[0]['params'][0]
    # the three keys bitsandbytes' update_step reads first
    optimizer.state[param] = {
        'step': 1,
        'state1': torch.zeros_like(param),
        'state2': torch.zeros_like(param),
    }
    legacy = optimizer.state_dict()

    _, adamw = make_adamw()
    reason = optimizer_state_mismatch_reason(legacy, adamw)
    assert reason is not None and 'state1' in reason, reason

    same = optimizer_state_mismatch_reason(legacy, optimizer)
    assert same is None, same
    print("  PASS test_legacy_bitsandbytes_state_refused_for_torch")


def test_legacy_torch_state_loads_into_adamw():
    _, adamw = make_adamw()
    _, other_adamw = make_adamw()
    legacy = other_adamw.state_dict()
    assert optimizer_state_mismatch_reason(legacy, adamw) is None
    print("  PASS test_legacy_torch_state_loads_into_adamw")


def test_real_bitsandbytes_refuses_adamw_state():
    # Reproduces the reported failure with the real library: torch's load_state_dict copies
    # exp_avg/exp_avg_sq verbatim into a bitsandbytes optimizer, which then dies on step()
    # with KeyError: 'state1'. Construction is CPU-safe; no bnb kernel is invoked.
    try:
        import bitsandbytes as bnb
        _, adamw = make_adamw()
        bnb_optimizer = bnb.optim.AdamW8bit(adamw.param_groups[0]['params'], lr=1e-3)
    except Exception as e:  # bnb missing or unsupported platform
        print(f"  SKIP test_real_bitsandbytes_refuses_adamw_state ({type(e).__name__}: {e})")
        return

    legacy = adamw.state_dict()
    bnb_optimizer.load_state_dict(legacy)
    keys = set(next(iter(bnb_optimizer.state.values())))
    assert 'state1' not in keys and 'exp_avg' in keys, keys
    assert optimizer_state_mismatch_reason(legacy, bnb_optimizer) is not None
    assert optimizer_state_mismatch_reason(package_optimizer_state(adamw), bnb_optimizer) is not None
    print("  PASS test_real_bitsandbytes_refuses_adamw_state")


def test_unwrap_uses_inner_optimizer_class():
    _, adamw = make_adamw()
    wrapped = FakeAcceleratedOptimizer(adamw)
    assert unwrap_optimizer(wrapped) is adamw
    assert unwrap_optimizer(adamw) is adamw
    assert optimizer_class_name(wrapped) == optimizer_class_name(adamw)
    assert package_optimizer_state(wrapped)['optimizer'] == optimizer_class_name(adamw)
    print("  PASS test_unwrap_uses_inner_optimizer_class")


def test_missing_state_keys_are_not_rejected():
    # an optimizer that has never stepped has empty per-param state; nothing to judge
    optimizer = FakeBitsandbytesOptimizer(Tiny().parameters())
    _, adamw = make_adamw()
    assert optimizer_state_mismatch_reason(optimizer.state_dict(), adamw) is None
    print("  PASS test_missing_state_keys_are_not_rejected")


if __name__ == "__main__":
    print("=== optimizer state resume ===")
    test_packaged_state_round_trips_same_optimizer()
    test_packaged_state_refuses_other_optimizer()
    test_legacy_torch_state_refused_for_bitsandbytes()
    test_legacy_bitsandbytes_state_refused_for_torch()
    test_legacy_torch_state_loads_into_adamw()
    test_real_bitsandbytes_refuses_adamw_state()
    test_unwrap_uses_inner_optimizer_class()
    test_missing_state_keys_are_not_rejected()
    print("all optimizer state resume tests passed")
