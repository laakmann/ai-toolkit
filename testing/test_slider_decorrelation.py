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
)
from toolkit.prompt_utils import PromptEmbeds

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

    def predict_noise(
        self,
        latents=None,
        conditional_embeddings=None,
        timestep=None,
        **kwargs,
    ):
        rows = conditional_embeddings.text_embeds.shape[0]
        # The fake model returns the prompt embedding itself, reshaped to a
        # latent. That makes the prompt directions exactly controllable.
        out = conditional_embeddings.text_embeds[:, 0, :].view(rows, *LATENT_SHAPE)
        if self.unet.training:
            self.training_calls += 1
            return out + self.param
        self.frozen_calls += 1
        self.frozen_rows = rows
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


def make_trainer(
    trait=None,
    *,
    mode="hold",
    strength=1.0,
    target_correlation=None,
    strength_range=None,
):
    trainer = object.__new__(ConceptSliderTrainer)
    trainer.train_config = SimpleNamespace(
        dtype="float32",
        blank_prompt_preservation=False,
        blank_prompt_preservation_multiplier=1.0,
    )
    trainer.slider = SimpleNamespace(guidance_strength=1.0, anchor_strength=0.5)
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
    trainer.print = lambda *args: None

    trainer.correlated_trait_embeds = []
    if trait is not None:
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


def run_loss(trainer, batch_size=2):
    return trainer.get_guided_loss(
        noisy_latents=torch.zeros(batch_size, *LATENT_SHAPE),
        conditional_embeds=None,
        match_adapter_assist=False,
        network_weight_list=[1.0] * batch_size,
        timesteps=torch.zeros(batch_size),
        pred_kwargs={},
        batch=None,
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
    print("All slider decorrelation tests passed.")
