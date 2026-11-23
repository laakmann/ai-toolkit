#!/usr/bin/env python3
"""Tests for Blank Prompt Preservation in the Concept Slider trainer.

The slider replaces the normal diffusion loss, so BPP is applied as an
independent additive term inside ``ConceptSliderTrainer.get_guided_loss``.
These tests exercise that wiring with a fake model.

Run: .venv/bin/python testing/test_slider_bpp.py
"""
import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from extensions_built_in.concept_slider.ConceptSliderTrainer import (
    ConceptSliderTrainer,
)
from toolkit.prompt_utils import PromptEmbeds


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

    def predict_noise(self, latents=None, conditional_embeddings=None, timestep=None, **kwargs):
        rows = conditional_embeddings.text_embeds.shape[0]
        # Frozen (eval) passes return 0; LoRA-active passes return 1. That makes
        # every preservation/target MSE exactly 1.0, so the logged value is just
        # the multiplier.
        value = 1.0 if self.unet.training else 0.0
        # LoRA-active passes need a graph so backward() works, like the real model.
        return torch.full((rows, 1, 1, 1), value, requires_grad=self.unet.training)


class FakeNetwork:
    def __init__(self):
        self.is_active = True
        self.multiplier = 1.0

    def set_multiplier(self, value):
        self.multiplier = value


def make_trainer(*, bpp, bpp_multiplier=2.0, anchor_class=None, anchor_embeds=None):
    trainer = object.__new__(ConceptSliderTrainer)
    trainer.train_config = SimpleNamespace(
        dtype='float32',
        blank_prompt_preservation=bpp,
        blank_prompt_preservation_multiplier=bpp_multiplier,
    )
    trainer.slider = SimpleNamespace(guidance_strength=1.0, anchor_strength=0.5)
    trainer.anchor_class = anchor_class
    trainer.anchor_class_embeds = anchor_embeds
    trainer.positive_prompt_embeds = PromptEmbeds(torch.randn(1, 4, 8))
    trainer.target_class_embeds = PromptEmbeds(torch.randn(1, 4, 8))
    trainer.negative_prompt_embeds = PromptEmbeds(torch.randn(1, 4, 8))
    trainer.cached_blank_embeds = PromptEmbeds(torch.randn(1, 4, 8))
    trainer.correlated_trait_embeds = []
    trainer.device_torch = torch.device('cpu')
    trainer.network = FakeNetwork()
    trainer.sd = FakeSD()
    trainer.additional_logs = {}
    return trainer


def run_loss(trainer, batch_size=2):
    return trainer.get_guided_loss(
        noisy_latents=torch.zeros(batch_size, 4, 8, 8),
        conditional_embeds=None,
        match_adapter_assist=False,
        network_weight_list=[1.0] * batch_size,
        timesteps=torch.zeros(batch_size),
        pred_kwargs={},
        batch=None,
        noise=None,
    )


def test_bpp_off_adds_nothing():
    trainer = make_trainer(bpp=False)
    run_loss(trainer)
    assert 'loss/preservation' not in trainer.additional_logs, trainer.additional_logs
    print("  PASS test_bpp_off_adds_nothing")


def test_bpp_on_adds_scaled_term():
    trainer = make_trainer(bpp=True, bpp_multiplier=2.0)
    run_loss(trainer)
    value = trainer.additional_logs['loss/preservation']
    assert abs(value - 2.0) < 1e-6, value
    assert 'loss/anchor' not in trainer.additional_logs, trainer.additional_logs
    print("  PASS test_bpp_on_adds_scaled_term")


def test_bpp_uses_blank_anchor_without_extra_embeds():
    blank_embeds = PromptEmbeds(torch.randn(1, 4, 8))
    trainer = make_trainer(
        bpp=True,
        bpp_multiplier=2.0,
        anchor_class='',
        anchor_embeds=blank_embeds,
    )
    run_loss(trainer)
    value = trainer.additional_logs['loss/preservation']
    assert abs(value - 2.0) < 1e-6, value
    assert 'loss/anchor' in trainer.additional_logs, trainer.additional_logs
    print("  PASS test_bpp_uses_blank_anchor_without_extra_embeds")


def test_component_logs_present():
    trainer = make_trainer(bpp=True)
    run_loss(trainer)
    assert 'loss/slider' in trainer.additional_logs, trainer.additional_logs
    assert trainer.additional_logs['loss/slider'] > 0.0
    print("  PASS test_component_logs_present")


if __name__ == '__main__':
    test_bpp_off_adds_nothing()
    test_bpp_on_adds_scaled_term()
    test_bpp_uses_blank_anchor_without_extra_embeds()
    test_component_logs_present()
    print("All slider BPP tests passed.")
