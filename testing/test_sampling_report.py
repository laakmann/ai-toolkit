#!/usr/bin/env python3
"""Tests for the startup sampling report (fractional repeat shares).

Run: .venv/bin/python testing/test_sampling_report.py
"""
import math
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from toolkit.data_loader import (
    build_repeat_weights,
    dataset_index_weights,
    print_sampling_report,
    sampling_report,
    uses_weighted_sampler,
)


def make_dataset(
    folder,
    weights,
    batch_size=1,
    bucket_batches=None,
    repeats=None,
    pooled_sources=None,
    is_pooled=False,
):
    items = [SimpleNamespace(repeat_weight=float(w)) for w in weights]
    source_configs = [
        SimpleNamespace(num_repeats=float(r), folder_path=f"{folder}_{i}")
        for i, r in enumerate(repeats or [repeats[0] if repeats else 1.0])
    ]
    config = SimpleNamespace(
        buckets=bucket_batches is not None,
        num_repeats=float(source_configs[0].num_repeats),
        folder_path=folder,
        dataset_path=None,
    )
    return SimpleNamespace(
        dataset_config=config,
        file_list=items,
        batch_indices=bucket_batches or [],
        batch_size=batch_size,
        source_configs=source_configs,
        is_pooled=is_pooled,
    )


def close(a, b, tol=1e-9):
    assert math.isclose(a, b, rel_tol=tol, abs_tol=tol), (a, b)


def test_weights_helper_matches_concat():
    ds_a = make_dataset("/data/character", [1.0, 1.0])
    ds_b = make_dataset("/data/seed", [0.5] * 4)
    assert dataset_index_weights(ds_a) == [1.0, 1.0]
    assert build_repeat_weights([ds_a, ds_b]) == [1.0, 1.0, 0.5, 0.5, 0.5, 0.5]
    print("  PASS test_weights_helper_matches_concat")


def test_uses_weighted_sampler():
    assert not uses_weighted_sampler([make_dataset("/a", [1.0], repeats=[1.0])])
    assert uses_weighted_sampler([make_dataset("/a", [0.5], repeats=[0.5])])
    assert uses_weighted_sampler([make_dataset("/a", [1.1], repeats=[1.1])])
    # 2.0 is a whole number even when given as a float
    assert not uses_weighted_sampler([make_dataset("/a", [1.0, 1.0], repeats=[2.0])])
    print("  PASS test_uses_weighted_sampler")


def test_plain_dataset_shares():
    ds_a = make_dataset("/data/character", [1.0, 1.0], repeats=[1.0])
    ds_b = make_dataset("/data/seed", [0.5] * 4, repeats=[0.5])
    rows = sampling_report([ds_a, ds_b], total_steps=10)
    assert [row["label"] for row in rows] == ["character", "seed"]

    char, seed = rows
    close(char["share"], 0.5)
    close(seed["share"], 0.5)
    close(char["mass"], 2.0)
    close(seed["mass"], 2.0)
    # 10 steps split evenly, 1 image per draw
    close(char["visits_per_item"], 2.5)
    close(seed["visits_per_item"], 1.25)
    close(char["never_seen"], math.exp(-2.5))
    close(seed["never_seen"], math.exp(-1.25))
    # round(total mass) = 4 draws per epoch, split 50/50
    close(char["draws_per_epoch"], 2.0)
    close(seed["draws_per_epoch"], 2.0)
    print("  PASS test_plain_dataset_shares")


def test_bucketed_batch_shares():
    ds = make_dataset(
        "/data/seed",
        [0.25] * 4,
        batch_size=2,
        bucket_batches=[[0, 1], [2, 3]],
        repeats=[0.25],
    )
    rows = sampling_report([ds], total_steps=8)
    row = rows[0]
    assert row["indices"] == 2
    assert row["items"] == 4
    close(row["mass"], 0.5)
    close(row["share"], 1.0)
    # 8 draws, 2 images each, 4 items
    close(row["visits_per_item"], 4.0)
    close(row["never_seen"], math.exp(-4.0))
    print("  PASS test_bucketed_batch_shares")


def test_batches_per_step_scales_visits():
    ds_a = make_dataset("/data/character", [1.0] * 10, repeats=[0.5])
    # 10 iterations at 6 batches each = 60 images over 10 items
    rows = sampling_report([ds_a], total_steps=10, batches_per_step=6)
    close(rows[0]["visits_per_item"], 6.0)
    close(rows[0]["never_seen"], math.exp(-6.0))

    # a reg loader takes alternate iterations: 3 training batches per step
    rows = sampling_report([ds_a], total_steps=10, batches_per_step=3)
    close(rows[0]["visits_per_item"], 3.0)
    close(rows[0]["never_seen"], math.exp(-3.0))
    print("  PASS test_batches_per_step_scales_visits")


def test_batches_per_step_with_bucketed_batches():
    ds = make_dataset(
        "/data/seed",
        [1.0] * 4,
        batch_size=2,
        bucket_batches=[[0, 1], [2, 3]],
        repeats=[0.5],
    )
    rows = sampling_report([ds], total_steps=8, batches_per_step=6)
    # 8 steps x 6 batches x 2 images over 4 items
    close(rows[0]["visits_per_item"], 24.0)
    close(rows[0]["never_seen"], math.exp(-24.0))
    print("  PASS test_batches_per_step_with_bucketed_batches")


def test_integer_repeats_report_exact_coverage():
    ds_a = make_dataset("/data/character", [1.0, 1.0], repeats=[1.0])
    ds_b = make_dataset("/data/seed", [1.0, 1.0, 1.0, 1.0], repeats=[1.0])
    rows = sampling_report([ds_a, ds_b], total_steps=10)
    assert all(row["never_seen"] == 0.0 for row in rows)
    assert rows[0]["draws_per_epoch"] == 2
    assert rows[1]["draws_per_epoch"] == 4
    close(rows[0]["share"], 1 / 3)
    close(rows[1]["share"], 2 / 3)
    print("  PASS test_integer_repeats_report_exact_coverage")


def test_pooled_label_and_unknown_run_length():
    ds = make_dataset(
        "/data/mix",
        [1.0, 1.0],
        repeats=[1.0, 0.5],
        pooled_sources=2,
        is_pooled=True,
    )
    rows = sampling_report([ds], total_steps=None)
    assert rows[0]["label"] == "mix (pooled x2)"
    assert rows[0]["visits_per_item"] is None
    assert rows[0]["never_seen"] is None
    print("  PASS test_pooled_label_and_unknown_run_length")


def test_print_does_not_raise():
    ds_a = make_dataset("/data/character", [1.0, 1.0], repeats=[1.0])
    ds_b = make_dataset("/data/seed", [0.1] * 4, repeats=[0.1])
    print_sampling_report([ds_a, ds_b], total_steps=100, batches_per_step=3)
    print("  PASS test_print_does_not_raise")


if __name__ == "__main__":
    print("=== sampling report ===")
    test_weights_helper_matches_concat()
    test_uses_weighted_sampler()
    test_plain_dataset_shares()
    test_bucketed_batch_shares()
    test_batches_per_step_scales_visits()
    test_batches_per_step_with_bucketed_batches()
    test_integer_repeats_report_exact_coverage()
    test_pooled_label_and_unknown_run_length()
    test_print_does_not_raise()
    print("all sampling report tests passed")
