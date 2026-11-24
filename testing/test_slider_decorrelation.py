#!/usr/bin/env python3
"""Tests for correlated-trait decorrelation in the Concept Slider trainer.

The slider direction is ``d_A = F(positive) - F(negative)``. A correlated trait
adds a second direction ``d_i``. ``hold`` removes the projection of ``d_A`` on
``d_i``; ``push`` adds a signed offset along ``d_i``.

Run: .venv/bin/python testing/test_slider_decorrelation.py
"""
import math
import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from extensions_built_in.concept_slider.ConceptSliderTrainer import (
    ConceptSliderTrainer,
    ConceptSliderTrainerConfig,
    CorrelatedTraitConfig,
    slice_prompt_embeds,
)
from toolkit.prompt_utils import PromptEmbeds, concat_prompt_embeds
from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds
from toolkit.config_modules import DatasetConfig

LATENT_SHAPE = (4, 8, 8)
EMBED_DIM = LATENT_SHAPE[0] * LATENT_SHAPE[1] * LATENT_SHAPE[2]


class FakeUnet:
    def __init__(self):
        self.training = True

    def eval(self):
        self.training = False

    def train(self):
        self.training = True


class FakeSD:
    def __init__(self):
        self.unet = FakeUnet()
        # A dummy trainable parameter so backward() has a graph, like the LoRA.
        self.param = torch.nn.Parameter(torch.zeros(1))
        self.training_calls = 0
        self.frozen_calls = 0
        self.frozen_rows = None
        self.frozen_rows_list = []

    def predict_noise(
        self,
        latents=None,
        conditional_embeddings=None,
        timestep=None,
        **kwargs,
    ):
        text = conditional_embeddings.text_embeds
        if isinstance(text, (list, tuple)):
            # AdvancedPromptEmbeds-style: one 2D tensor per prompt row.
            rows = len(text)
            out = torch.stack(
                [t.reshape(-1)[:EMBED_DIM] for t in text], dim=0
            ).view(rows, *LATENT_SHAPE)
        else:
            rows = text.shape[0]
            # The fake model returns the prompt embedding itself, reshaped to a
            # latent. That makes the prompt directions exactly controllable.
            out = text[:, 0, :].view(rows, *LATENT_SHAPE)
        if self.unet.training:
            self.training_calls += 1
            return out + self.param
        self.frozen_calls += 1
        self.frozen_rows = rows
        self.frozen_rows_list.append(rows)
        return out.detach()


class FakeNetwork:
    def __init__(self):
        self.is_active = True
        self.multiplier = 1.0

    def set_multiplier(self, value):
        self.multiplier = value


def vector(*values):
    out = torch.zeros(EMBED_DIM)
    for index, value in values:
        out[index] = value
    return out


def embeds(vec):
    return PromptEmbeds(vec.view(1, 1, EMBED_DIM))


def advanced_embeds(vec):
    # AdvancedPromptEmbeds stores one 2D tensor per prompt row.
    return AdvancedPromptEmbeds(text_embeds=[vec.view(1, EMBED_DIM)])


def make_trainer(
    trait=None,
    *,
    mode="hold",
    strength=1.0,
    target_correlation=None,
    strength_range=None,
    frozen_chunk_groups=None,
    per_dataset_traits=False,
    traits=None,
):
    trainer = object.__new__(ConceptSliderTrainer)
    trainer.train_config = SimpleNamespace(
        dtype="float32",
        blank_prompt_preservation=False,
        blank_prompt_preservation_multiplier=1.0,
    )
    trainer.slider = SimpleNamespace(
        guidance_strength=1.0,
        anchor_strength=0.5,
        frozen_chunk_groups=frozen_chunk_groups,
        per_dataset_traits=per_dataset_traits,
    )
    trainer.anchor_class = None
    trainer.anchor_class_embeds = None
    trainer.positive_prompt_embeds = embeds(vector((0, 1.0)))
    trainer.target_class_embeds = embeds(vector())
    trainer.negative_prompt_embeds = embeds(vector())
    trainer.cached_blank_embeds = None
    trainer.device_torch = torch.device("cpu")
    trainer.network = FakeNetwork()
    trainer.sd = FakeSD()
    trainer.additional_logs = {}
    trainer._corr_warned = set()
    trainer._trait_gate_warned = False
    trainer.print = lambda *args: None

    trainer.correlated_trait_embeds = []
    if traits is not None:
        # traits: list of (name, direction). Defaults to hold/1.0.
        for name, direction in traits:
            trait_config = CorrelatedTraitConfig(
                name=name,
                positive=f"{name} positive",
                negative=f"{name} negative",
                mode=mode,
                strength=strength,
                target_correlation=target_correlation,
                strength_range=strength_range,
            )
            trainer.correlated_trait_embeds.append(
                (trait_config, embeds(vector(*direction)), embeds(vector()))
            )
    elif trait is not None:
        trait_config = CorrelatedTraitConfig(
            name=trait,
            positive="trait positive",
            negative="trait negative",
            mode=mode,
            strength=strength,
            target_correlation=target_correlation,
            strength_range=strength_range,
        )
        # d_i = e0 + e1, while d_A = e0, so cos(d_A, d_i) = 1/sqrt(2).
        trainer.correlated_trait_embeds.append(
            (trait_config, embeds(vector((0, 1.0), (1, 1.0))), embeds(vector()))
        )
    return trainer


def make_batch(dataset_traits, batch_size=2):
    """One dataset config per batch item, each with its own slider_traits."""
    items = []
    for i in range(batch_size):
        traits = dataset_traits[i] if isinstance(dataset_traits, (list, tuple)) else dataset_traits
        items.append(
            SimpleNamespace(dataset_config=SimpleNamespace(slider_traits=traits))
        )
    return SimpleNamespace(file_items=items)


def run_loss(trainer, batch_size=2, batch=None):
    return trainer.get_guided_loss(
        noisy_latents=torch.zeros(batch_size, *LATENT_SHAPE),
        conditional_embeds=None,
        match_adapter_assist=False,
        network_weight_list=[1.0] * batch_size,
        timesteps=torch.zeros(batch_size),
        pred_kwargs={},
        batch=batch,
        noise=None,
    )


def test_hold_strength_one_removes_component():
    trainer = make_trainer("eyebrows", mode="hold", strength=1.0)
    run_loss(trainer)
    before = trainer.additional_logs["slider/corr/eyebrows"]
    after = trainer.additional_logs["slider/corr_left/eyebrows"]
    assert abs(before - 1 / math.sqrt(2)) < 1e-5, before
    assert abs(after) < 1e-5, after
    print("  PASS test_hold_strength_one_removes_component")


def test_hold_strength_zero_is_noop():
    trainer = make_trainer("eyebrows", mode="hold", strength=0.0)
    run_loss(trainer)
    before = trainer.additional_logs["slider/corr/eyebrows"]
    after = trainer.additional_logs["slider/corr_left/eyebrows"]
    assert abs(before - after) < 1e-5, (before, after)
    print("  PASS test_hold_strength_zero_is_noop")


def test_hold_strength_two_pushes_opposite():
    trainer = make_trainer("eyebrows", mode="hold", strength=2.0)
    run_loss(trainer)
    after = trainer.additional_logs["slider/corr_left/eyebrows"]
    assert abs(after + 1 / math.sqrt(2)) < 1e-5, after
    print("  PASS test_hold_strength_two_pushes_opposite")


def test_push_mode_adds_signed_offset():
    trainer = make_trainer("eyebrows", mode="push", strength=-1.0)
    run_loss(trainer)
    after = trainer.additional_logs["slider/corr_left/eyebrows"]
    assert after < -0.3, after
    print("  PASS test_push_mode_adds_signed_offset")


def test_target_zero_matches_full_hold():
    trainer = make_trainer("eyebrows", target_correlation=0.0)
    run_loss(trainer)
    after = trainer.additional_logs["slider/corr_left/eyebrows"]
    strength = trainer.additional_logs["slider/strength/eyebrows"]
    assert abs(after) < 1e-5, after
    assert abs(strength - 1.0) < 1e-5, strength
    print("  PASS test_target_zero_matches_full_hold")


def test_target_partial_lands_on_target():
    trainer = make_trainer("eyebrows", target_correlation=0.05)
    run_loss(trainer)
    after = trainer.additional_logs["slider/corr_left/eyebrows"]
    assert abs(after - 0.05) < 1e-4, after
    print("  PASS test_target_partial_lands_on_target")


def test_target_above_current_is_noop():
    current = 1 / math.sqrt(2)
    trainer = make_trainer("eyebrows", target_correlation=0.9)
    run_loss(trainer)
    after = trainer.additional_logs["slider/corr_left/eyebrows"]
    strength = trainer.additional_logs["slider/strength/eyebrows"]
    assert abs(after - current) < 1e-5, after
    assert abs(strength) < 1e-6, strength
    print("  PASS test_target_above_current_is_noop")


def test_target_negative_over_removes():
    trainer = make_trainer("eyebrows", target_correlation=-0.2)
    run_loss(trainer)
    after = trainer.additional_logs["slider/corr_left/eyebrows"]
    strength = trainer.additional_logs["slider/strength/eyebrows"]
    assert abs(after + 0.2) < 1e-4, after
    assert strength > 1.0, strength
    print("  PASS test_target_negative_over_removes")


def test_target_push_mode_lands_on_target():
    trainer = make_trainer("eyebrows", mode="push", target_correlation=0.0)
    run_loss(trainer)
    after = trainer.additional_logs["slider/corr_left/eyebrows"]
    assert abs(after) < 1e-5, after
    print("  PASS test_target_push_mode_lands_on_target")


def test_target_strength_range_clamps():
    trainer = make_trainer(
        "eyebrows", target_correlation=-0.2, strength_range=(0.0, 0.5)
    )
    run_loss(trainer)
    after = trainer.additional_logs["slider/corr_left/eyebrows"]
    strength = trainer.additional_logs["slider/strength/eyebrows"]
    assert abs(strength - 0.5) < 1e-5, strength
    # Clamped short of the negative target, so the residual stays positive.
    assert after > 0.0, after
    print("  PASS test_target_strength_range_clamps")


def test_target_config_parsing():
    trait = CorrelatedTraitConfig(
        positive="a",
        negative="b",
        target_correlation=0.1,
        strength_range=[0.0, 1.5],
    )
    assert abs(trait.target_correlation - 0.1) < 1e-9, trait.target_correlation
    assert trait.strength_range == (0.0, 1.5), trait.strength_range

    plain = CorrelatedTraitConfig(positive="a", negative="b")
    assert plain.target_correlation is None
    assert plain.strength_range is None
    print("  PASS test_target_config_parsing")


def test_traits_add_frozen_rows_but_no_lora_pass():
    plain = make_trainer()
    run_loss(plain)
    assert plain.sd.training_calls == 2, plain.sd.training_calls
    assert plain.sd.frozen_rows == 6, plain.sd.frozen_rows  # 3 prompts * batch 2

    decorated = make_trainer("eyebrows")
    run_loss(decorated)
    assert decorated.sd.training_calls == 2, decorated.sd.training_calls
    assert decorated.sd.frozen_rows == 10, decorated.sd.frozen_rows  # 5 prompts * batch 2
    print("  PASS test_traits_add_frozen_rows_but_no_lora_pass")


def test_collinear_hold_falls_back():
    trainer = make_trainer("eyebrows", mode="hold", strength=1.0)
    # Make the trait direction exactly the slider direction. A full hold would
    # zero the target, so the trainer must keep the previous direction.
    trainer.correlated_trait_embeds = [
        (
            trainer.correlated_trait_embeds[0][0],
            embeds(vector((0, 1.0))),
            embeds(vector()),
        )
    ]
    messages = []
    trainer.print = lambda *args: messages.append(args[0] if args else "")
    run_loss(trainer)
    after = trainer.additional_logs["slider/corr_left/eyebrows"]
    assert abs(after - 1.0) < 1e-5, after
    assert messages, messages
    print("  PASS test_collinear_hold_falls_back")


def test_config_accepts_list_and_single_dict():
    single = ConceptSliderTrainerConfig(
        correlated_traits={"positive": "a", "negative": "b"}
    )
    assert len(single.correlated_traits) == 1, single.correlated_traits
    mixed = ConceptSliderTrainerConfig(
        correlated_traits=[
            {"positive": "a", "negative": "b"},
            None,
            CorrelatedTraitConfig(positive="c", negative="d"),
        ]
    )
    assert len(mixed.correlated_traits) == 2, mixed.correlated_traits
    print("  PASS test_config_accepts_list_and_single_dict")


def test_empty_trait_list_is_a_noop():
    trainer = make_trainer()
    run_loss(trainer)
    assert not any(key.startswith("slider/corr/") for key in trainer.additional_logs)
    assert "loss/slider" in trainer.additional_logs
    print("  PASS test_empty_trait_list_is_a_noop")


def test_chunking_splits_frozen_pass():
    trainer = make_trainer("eyebrows", frozen_chunk_groups=1)
    run_loss(trainer)
    # 3 base prompts + 2 trait prompts = 5 groups, one call each.
    assert len(trainer.sd.frozen_rows_list) == 5, trainer.sd.frozen_rows_list
    assert all(rows == 2 for rows in trainer.sd.frozen_rows_list)
    print("  PASS test_chunking_splits_frozen_pass")


def test_chunking_matches_unchunked():
    plain = make_trainer("eyebrows")
    chunked = make_trainer("eyebrows", frozen_chunk_groups=2)
    run_loss(plain)
    run_loss(chunked)
    for key in ("slider/corr/eyebrows", "slider/corr_left/eyebrows"):
        assert abs(plain.additional_logs[key] - chunked.additional_logs[key]) < 1e-6
    print("  PASS test_chunking_matches_unchunked")


def test_chunking_larger_than_prompts_is_one_call():
    trainer = make_trainer("eyebrows", frozen_chunk_groups=99)
    run_loss(trainer)
    assert len(trainer.sd.frozen_rows_list) == 1, trainer.sd.frozen_rows_list
    assert trainer.sd.frozen_rows_list[0] == 10  # 5 groups * batch 2
    print("  PASS test_chunking_larger_than_prompts_is_one_call")


def test_config_parses_frozen_chunk_groups():
    default = ConceptSliderTrainerConfig()
    assert default.frozen_chunk_groups is None, default.frozen_chunk_groups
    zero = ConceptSliderTrainerConfig(frozen_chunk_groups=0)
    assert zero.frozen_chunk_groups is None, zero.frozen_chunk_groups
    one = ConceptSliderTrainerConfig(frozen_chunk_groups=1)
    assert one.frozen_chunk_groups == 1, one.frozen_chunk_groups
    print("  PASS test_config_parses_frozen_chunk_groups")


def test_slice_prompt_embeds_preserves_global_padding():
    # One prompt of length 1, one of length 3; the global concat pads to 3.
    short = PromptEmbeds(torch.zeros(1, 1, EMBED_DIM))
    long = PromptEmbeds(torch.zeros(1, 3, EMBED_DIM))
    combo = concat_prompt_embeds([short, long])
    assert combo.text_embeds.shape[1] == 3
    first = slice_prompt_embeds(combo, 0, 1, 2)
    # A chunk must keep the global padding, not re-pad to its own max.
    assert first.text_embeds.shape[1] == 3, first.text_embeds.shape
    assert torch.equal(first.text_embeds, combo.text_embeds[0:1])
    second = slice_prompt_embeds(combo, 1, 2, 2)
    assert torch.equal(second.text_embeds, combo.text_embeds[1:2])
    print("  PASS test_slice_prompt_embeds_preserves_global_padding")


def test_slice_prompt_embeds_handles_advanced_prompt_embeds():
    first = advanced_embeds(vector((0, 1.0)))
    second = advanced_embeds(vector())
    combo = concat_prompt_embeds([first, second])
    assert len(combo.text_embeds) == 2
    sliced = slice_prompt_embeds(combo, 0, 1, 2)
    assert sliced is not None
    assert len(sliced.text_embeds) == 1
    assert torch.equal(sliced.text_embeds[0], combo.text_embeds[0])
    # frozen keys survive the slice
    assert list(sliced.frozen_dtype_keys) == list(combo.frozen_dtype_keys)
    print("  PASS test_slice_prompt_embeds_handles_advanced_prompt_embeds")


def test_advanced_prompt_embeds_works_chunked_and_unchunked():
    for chunk in (None, 1):
        trainer = make_trainer("eyebrows", frozen_chunk_groups=chunk)
        trainer.positive_prompt_embeds = advanced_embeds(vector((0, 1.0)))
        trainer.target_class_embeds = advanced_embeds(vector())
        trainer.negative_prompt_embeds = advanced_embeds(vector())
        trait_config = trainer.correlated_trait_embeds[0][0]
        trainer.correlated_trait_embeds = [
            (
                trait_config,
                advanced_embeds(vector((0, 1.0), (1, 1.0))),
                advanced_embeds(vector()),
            )
        ]
        run_loss(trainer)
        before = trainer.additional_logs["slider/corr/eyebrows"]
        after = trainer.additional_logs["slider/corr_left/eyebrows"]
        assert abs(before - 1 / math.sqrt(2)) < 1e-5, (chunk, before)
        assert abs(after) < 1e-5, (chunk, after)
    print("  PASS test_advanced_prompt_embeds_works_chunked_and_unchunked")


def test_per_dataset_traits_off_ignores_dataset_lists():
    # Gating is off by default, so a dataset that names another trait must not
    # change anything.
    trainer = make_trainer("eyebrows")
    run_loss(trainer, batch=make_batch([["other"], []]))
    before = trainer.additional_logs["slider/corr/eyebrows"]
    assert abs(before - 1 / math.sqrt(2)) < 1e-5, before
    print("  PASS test_per_dataset_traits_off_ignores_dataset_lists")


def test_per_dataset_traits_builds_per_item_gates():
    trainer = make_trainer("eyebrows", per_dataset_traits=True)
    gates = trainer._build_trait_gates(make_batch([["eyebrows"], []]), 2)
    assert gates is not None and len(gates) == 1, gates
    assert gates[0][1].tolist() == [True, False], gates[0][1].tolist()
    # null means "all traits"
    gates = trainer._build_trait_gates(make_batch([None, None]), 2)
    assert gates[0][1].tolist() == [True, True], gates[0][1].tolist()
    print("  PASS test_per_dataset_traits_builds_per_item_gates")


def test_per_dataset_traits_skips_trait_absent_from_batch():
    trainer = make_trainer("eyebrows", per_dataset_traits=True)
    run_loss(trainer, batch=make_batch([[], []]))
    # No item carries the trait, so its two frozen rows are dropped entirely.
    assert trainer.sd.frozen_rows == 6, trainer.sd.frozen_rows
    assert not any(key.startswith("slider/corr/") for key in trainer.additional_logs)
    print("  PASS test_per_dataset_traits_skips_trait_absent_from_batch")


def test_per_dataset_traits_none_matches_gating_off():
    plain = make_trainer("eyebrows")
    gated = make_trainer("eyebrows", per_dataset_traits=True)
    run_loss(plain, batch=make_batch([None, None]))
    run_loss(gated, batch=make_batch([None, None]))
    for key in ("slider/corr/eyebrows", "slider/corr_left/eyebrows"):
        assert abs(plain.additional_logs[key] - gated.additional_logs[key]) < 1e-6
    print("  PASS test_per_dataset_traits_none_matches_gating_off")


def test_per_dataset_traits_logs_only_active_items():
    trainer = make_trainer("eyebrows", per_dataset_traits=True)
    # Item 1 has no trait, so the diagnostics must come from item 0 alone.
    run_loss(trainer, batch=make_batch([["eyebrows"], []]))
    before = trainer.additional_logs["slider/corr/eyebrows"]
    after = trainer.additional_logs["slider/corr_left/eyebrows"]
    assert abs(before - 1 / math.sqrt(2)) < 1e-5, before
    assert abs(after) < 1e-5, after
    print("  PASS test_per_dataset_traits_logs_only_active_items")


def test_per_dataset_traits_skips_only_unused_trait():
    trainer = make_trainer(
        traits=[
            ("eyebrows", [(0, 1.0), (1, 1.0)]),
            ("freckles", [(0, 1.0), (2, 1.0)]),
        ],
        per_dataset_traits=True,
    )
    run_loss(trainer, batch=make_batch([["eyebrows"], ["eyebrows"]]))
    # 3 base prompts + 2 for the used trait, at batch 2.
    assert trainer.sd.frozen_rows == 10, trainer.sd.frozen_rows
    assert "slider/corr/eyebrows" in trainer.additional_logs
    assert "slider/corr/freckles" not in trainer.additional_logs
    print("  PASS test_per_dataset_traits_skips_only_unused_trait")


def test_trait_order_changes_result():
    # Directions at different angles to the slider, so order is observable.
    first = ("first", [(0, 1.0), (1, 1.0)])  # cos(d_A, d) = 1/sqrt(2)
    second = ("second", [(0, 1.0), (2, 2.0)])  # cos(d_A, d) = 1/sqrt(5)
    forward = make_trainer(traits=[first, second])
    backward = make_trainer(traits=[second, first])
    run_loss(forward)
    run_loss(backward)

    # "second" is measured against the already-corrected direction when it runs
    # second, and against the untouched slider direction when it runs first.
    # That is why the UI exposes the order.
    assert (
        abs(backward.additional_logs["slider/corr/second"] - 1 / math.sqrt(5))
        < 1e-5
    ), backward.additional_logs["slider/corr/second"]
    assert (
        abs(
            forward.additional_logs["slider/corr/second"]
            - backward.additional_logs["slider/corr/second"]
        )
        > 0.1
    ), forward.additional_logs["slider/corr/second"]
    print("  PASS test_trait_order_changes_result")


def test_config_parses_per_dataset_traits():
    assert ConceptSliderTrainerConfig().per_dataset_traits is False
    assert (
        ConceptSliderTrainerConfig(per_dataset_traits=True).per_dataset_traits
        is True
    )
    print("  PASS test_config_parses_per_dataset_traits")


def test_dataset_config_parses_slider_traits():
    assert DatasetConfig(folder_path="/tmp/x").slider_traits is None
    assert DatasetConfig(folder_path="/tmp/x", slider_traits=[]).slider_traits == []
    assert DatasetConfig(folder_path="/tmp/x", slider_traits=["a", " b "]).slider_traits == [
        "a",
        "b",
    ]
    assert DatasetConfig(folder_path="/tmp/x", slider_traits="a").slider_traits == ["a"]
    print("  PASS test_dataset_config_parses_slider_traits")


if __name__ == "__main__":
    test_hold_strength_one_removes_component()
    test_hold_strength_zero_is_noop()
    test_hold_strength_two_pushes_opposite()
    test_push_mode_adds_signed_offset()
    test_target_zero_matches_full_hold()
    test_target_partial_lands_on_target()
    test_target_above_current_is_noop()
    test_target_negative_over_removes()
    test_target_push_mode_lands_on_target()
    test_target_strength_range_clamps()
    test_target_config_parsing()
    test_traits_add_frozen_rows_but_no_lora_pass()
    test_collinear_hold_falls_back()
    test_config_accepts_list_and_single_dict()
    test_empty_trait_list_is_a_noop()
    test_chunking_splits_frozen_pass()
    test_chunking_matches_unchunked()
    test_chunking_larger_than_prompts_is_one_call()
    test_config_parses_frozen_chunk_groups()
    test_slice_prompt_embeds_preserves_global_padding()
    test_slice_prompt_embeds_handles_advanced_prompt_embeds()
    test_advanced_prompt_embeds_works_chunked_and_unchunked()
    test_per_dataset_traits_off_ignores_dataset_lists()
    test_per_dataset_traits_builds_per_item_gates()
    test_per_dataset_traits_skips_trait_absent_from_batch()
    test_per_dataset_traits_none_matches_gating_off()
    test_per_dataset_traits_logs_only_active_items()
    test_per_dataset_traits_skips_only_unused_trait()
    test_trait_order_changes_result()
    test_config_parses_per_dataset_traits()
    test_dataset_config_parses_slider_traits()
    print("All slider decorrelation tests passed.")
