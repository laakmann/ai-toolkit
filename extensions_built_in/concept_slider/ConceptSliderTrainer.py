import copy
from collections import OrderedDict
from typing import Optional

import torch

from extensions_built_in.sd_trainer.DiffusionTrainer import DiffusionTrainer
from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds
from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO
from toolkit.prompt_utils import PromptEmbeds, concat_prompt_embeds
from toolkit.train_tools import get_torch_dtype


class CorrelatedTraitConfig:
    def __init__(self, **kwargs):
        self.name: str = kwargs.get("name", "")
        self.positive: str = kwargs.get("positive", "")
        self.negative: str = kwargs.get("negative", "")
        # hold: remove the trait's component from the slider direction
        # push: add a signed offset along the trait direction
        self.mode: str = kwargs.get("mode", "hold") or "hold"
        strength = kwargs.get("strength", 1.0)
        self.strength: float = float(1.0 if strength is None else strength)
        # When set, the per-step strength is solved so the residual cosine
        # between the slider and trait directions equals this value. `strength`
        # is ignored for that trait in that case.
        target_correlation = kwargs.get("target_correlation", None)
        self.target_correlation: Optional[float] = (
            None if target_correlation is None else float(target_correlation)
        )
        # Optional (min, max) clamp on the solved strength. Defaults are chosen
        # per mode in solve_decorrelation_strength when left unset.
        strength_range = kwargs.get("strength_range", None)
        if strength_range is None:
            self.strength_range = None
        else:
            low, high = strength_range
            self.strength_range = (float(low), float(high))


class ConceptSliderTrainerConfig:
    def __init__(self, **kwargs):
        self.guidance_strength: float = kwargs.get("guidance_strength", 3.0)
        self.anchor_strength: float = kwargs.get("anchor_strength", 1.0)
        self.positive_prompt: str = kwargs.get("positive_prompt", "")
        self.negative_prompt: str = kwargs.get("negative_prompt", "")
        self.target_class: str = kwargs.get("target_class", "")
        self.anchor_class: Optional[str] = kwargs.get("anchor_class", None)
        # Prompt groups pushed through the frozen model per forward. Each group
        # is one row per batch item, so this caps the frozen-pass peak. The pass
        # is the only part of a step whose memory grows with the trait count
        # (two rows per trait). None/0 keeps the current single batched call.
        frozen_chunk_groups = kwargs.get("frozen_chunk_groups", None)
        self.frozen_chunk_groups: Optional[int] = (
            None
            if frozen_chunk_groups in (None, 0)
            else max(1, int(frozen_chunk_groups))
        )
        correlated_traits = kwargs.get("correlated_traits", []) or []
        if isinstance(correlated_traits, dict):
            correlated_traits = [correlated_traits]
        self.correlated_traits = [
            trait
            if isinstance(trait, CorrelatedTraitConfig)
            else CorrelatedTraitConfig(**trait)
            for trait in correlated_traits
            if isinstance(trait, (dict, CorrelatedTraitConfig))
        ]
        # When set, a dataset's `slider_traits` list selects which correlated
        # traits apply to its images. Off by default: every trait applies to
        # every sample, as before.
        self.per_dataset_traits: bool = bool(
            kwargs.get("per_dataset_traits", False)
        )


def norm_like_tensor(tensor: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Normalize the tensor to have the same mean and std as the target tensor."""
    tensor_mean = tensor.mean()
    tensor_std = tensor.std()
    target_mean = target.mean()
    target_std = target.std()
    normalized_tensor = (tensor - tensor_mean) / (
        tensor_std + 1e-8
    ) * target_std + target_mean
    return normalized_tensor


def slice_prompt_embeds(
    prompt_embeds, begin: int, end: int, total_rows: int
):
    """Return rows ``[begin:end]`` of an already-concatenated prompt embeds.

    Slicing one global concatenation keeps padding identical to the unchunked
    path. Returns ``None`` when the container layout is not known well enough to
    slice by prompt row, so the caller can fall back to a single full call.
    """
    if isinstance(prompt_embeds, AdvancedPromptEmbeds):
        # One tensor per prompt row under each key; there is no padding to keep.
        sliced = AdvancedPromptEmbeds()
        sliced.frozen_dtype_keys = list(prompt_embeds.frozen_dtype_keys)
        for key in prompt_embeds.keys():
            values = prompt_embeds[key]
            if not isinstance(values, list):
                return None
            sliced.set(key, list(values[begin:end]))
        return sliced

    if isinstance(prompt_embeds, PromptEmbeds):
        text = prompt_embeds.text_embeds
        mask = prompt_embeds.attention_mask
        if isinstance(text, (list, tuple)) or isinstance(mask, (list, tuple)):
            # Multi-encoder layouts store one tensor per prompt, not per row.
            return None
        pooled = prompt_embeds.pooled_embeds
        sliced = PromptEmbeds(
            [text[begin:end], None if pooled is None else pooled[begin:end]]
        )
        sliced.attention_mask = None if mask is None else mask[begin:end]
        return sliced

    # Unknown container: shallow copy it and slice attributes that look like
    # prompt rows (AnimaPromptEmbeds and similar fixed-layout classes).
    try:
        sliced = copy.copy(prompt_embeds)
        for name, value in vars(prompt_embeds).items():
            if name.startswith("__"):
                continue
            if isinstance(value, torch.Tensor) and value.shape[0] == total_rows:
                setattr(sliced, name, value[begin:end])
            elif (
                isinstance(value, (list, tuple))
                and len(value) == total_rows
                and all(isinstance(item, torch.Tensor) for item in value)
            ):
                setattr(sliced, name, [item[begin:end] for item in value])
        return sliced
    except Exception:
        return None


def solve_decorrelation_strength(
    cosine: torch.Tensor,
    target: float,
    mode: str,
    strength_range=None,
) -> torch.Tensor:
    """Solve for the per-item strength that gives a target residual cosine.

    ``cosine`` is the signed cosine between the slider direction and the trait
    direction before correction, one value per batch item. The residual cosine
    is an analytic function of the strength:

        hold: corr(s) = r * (1 - s) / sqrt(1 - r^2 * (2s - s^2))
        push: corr(s) = (r + s) / sqrt(1 + 2 * r * s + s^2)

    Inverting each gives the closed form used here, so a target is hit exactly
    without feedback, a running average, or a controller. ``strength_range``
    bounds the result; when it is None a conservative default is used per mode.
    """
    r = cosine.float()
    t = float(target)
    is_push = str(mode).lower() == "push"
    eps = 1e-6
    zero = torch.zeros_like(r)

    # A target of +/-1 is fully coupled or fully inverted; neither is a useful
    # residual to solve for, so leave the direction alone.
    if abs(t) >= 1.0 - eps:
        return zero

    # sqrt((1 - r^2) / (1 - t^2)), guarded against round-off outside [0, 1].
    factor = ((1.0 - r * r).clamp_min(0.0) / max(1.0 - t * t, eps)).sqrt()

    if is_push:
        strength = -r + t * factor
    else:
        r_safe = torch.where(r.abs() < eps, torch.full_like(r, eps), r)
        strength = 1.0 - (t / r_safe) * factor
        # If the coupling is already at or below a same-signed target, there is
        # nothing to remove. Do not amplify it into an overshoot.
        same_sign = (r * t) >= 0
        already_within = same_sign & (r.abs() <= abs(t) + eps)
        strength = torch.where(already_within, zero, strength)

    if strength_range is None:
        low, high = (-2.0, 2.0) if is_push else (0.0, 2.0)
    else:
        low, high = strength_range
    return strength.clamp(min=float(low), max=float(high))


class ConceptSliderTrainer(DiffusionTrainer):
    def __init__(self, process_id: int, job, config: OrderedDict, **kwargs):
        super().__init__(process_id, job, config, **kwargs)
        self.do_guided_loss = True
        self.reject_per_dataset_loss_on_bypass_path(
            'this trainer replaces the diffusion residual with a guided loss'
        )

        self.slider: ConceptSliderTrainerConfig = ConceptSliderTrainerConfig(
            **self.config.get("slider", {})
        )

        self.positive_prompt = self.slider.positive_prompt
        self.positive_prompt_embeds: Optional[PromptEmbeds] = None
        self.negative_prompt = self.slider.negative_prompt
        self.negative_prompt_embeds: Optional[PromptEmbeds] = None
        self.target_class = self.slider.target_class
        self.target_class_embeds: Optional[PromptEmbeds] = None
        self.anchor_class = self.slider.anchor_class
        self.anchor_class_embeds: Optional[PromptEmbeds] = None
        self.correlated_traits = self.slider.correlated_traits
        # list of (CorrelatedTraitConfig, positive_embeds, negative_embeds)
        self.correlated_trait_embeds = []
        self._corr_warned = set()
        self._trait_gate_warned = False

    def hook_before_train_loop(self):
        # do this before calling parent as it unloads the text encoder if requested
        if self.is_caching_text_embeddings:
            # make sure model is on cpu for this part so we don't oom.
            self.sd.unet.to("cpu")

        # cache unconditional embeds (blank prompt)
        with torch.no_grad():
            self.positive_prompt_embeds = (
                self.sd.encode_prompt(
                    [self.positive_prompt],
                )
                .to(self.device_torch, dtype=self.sd.torch_dtype)
                .detach()
            )

            self.target_class_embeds = (
                self.sd.encode_prompt(
                    [self.target_class],
                )
                .to(self.device_torch, dtype=self.sd.torch_dtype)
                .detach()
            )

            self.negative_prompt_embeds = (
                self.sd.encode_prompt(
                    [self.negative_prompt],
                )
                .to(self.device_torch, dtype=self.sd.torch_dtype)
                .detach()
            )

            if self.anchor_class is not None:
                self.anchor_class_embeds = (
                    self.sd.encode_prompt(
                        [self.anchor_class],
                    )
                    .to(self.device_torch, dtype=self.sd.torch_dtype)
                    .detach()
                )

            self.correlated_trait_embeds = []
            for trait in self.correlated_traits:
                label = trait.name or "unnamed"
                positive_prompt = (trait.positive or "").strip()
                negative_prompt = (trait.negative or "").strip()
                if not positive_prompt or not negative_prompt:
                    self.print(
                        f"Correlated trait '{label}' is missing a positive or "
                        f"negative prompt; skipping it."
                    )
                    continue
                if positive_prompt == negative_prompt:
                    self.print(
                        f"Correlated trait '{label}' has identical positive and "
                        f"negative prompts; skipping it."
                    )
                    continue

                trait_positive_embeds = (
                    self.sd.encode_prompt(
                        [positive_prompt],
                    )
                    .to(self.device_torch, dtype=self.sd.torch_dtype)
                    .detach()
                )
                trait_negative_embeds = (
                    self.sd.encode_prompt(
                        [negative_prompt],
                    )
                    .to(self.device_torch, dtype=self.sd.torch_dtype)
                    .detach()
                )
                self.correlated_trait_embeds.append(
                    (trait, trait_positive_embeds, trait_negative_embeds)
                )

            if self.correlated_trait_embeds:
                names = ", ".join(
                    trait.name or "unnamed"
                    for trait, _, _ in self.correlated_trait_embeds
                )
                self.print(
                    f"Using {len(self.correlated_trait_embeds)} correlated trait(s) "
                    f"for decorrelation: {names}"
                )

            if self.slider.frozen_chunk_groups:
                self.print(
                    f"Frozen prompt pass chunked at "
                    f"{self.slider.frozen_chunk_groups} prompt group(s) per forward."
                )

            if self.slider.per_dataset_traits:
                self.print(
                    "Per-dataset traits are enabled: each dataset's "
                    "'slider_traits' list selects which correlated traits apply "
                    "to its images."
                )
                self._validate_per_dataset_traits()

        # call parent
        super().hook_before_train_loop()

    def _iter_datasets(self):
        for attr in ("datasets", "datasets_reg"):
            for dataset in getattr(self, attr, None) or []:
                yield dataset

    def _validate_per_dataset_traits(self):
        """Warn about per-dataset trait lists that can never take effect."""
        known = []
        for trait, _, _ in self.correlated_trait_embeds:
            name = (trait.name or "").strip()
            if name and name not in known:
                known.append(name)
        if not self.correlated_trait_embeds:
            self.print(
                "Per-dataset traits are enabled but no correlated traits are "
                "configured; the setting has no effect."
            )
            return

        if any(not (trait.name or "").strip() for trait, _, _ in self.correlated_trait_embeds):
            self.print(
                "Per-dataset traits: correlated traits without a name cannot be "
                "selected per dataset, so they apply to every dataset."
            )

        referenced = set()
        for dataset in self._iter_datasets():
            label = (
                getattr(dataset, "name", None)
                or getattr(dataset, "folder_path", None)
                or "dataset"
            )
            selected = getattr(dataset, "slider_traits", None)
            if selected is None:
                # null means "all traits", so every trait is reachable here.
                referenced.update(known)
                continue
            for raw in selected:
                name = str(raw).strip()
                if name in known:
                    referenced.add(name)
                else:
                    self.print(
                        f"Per-dataset traits: {label} selects unknown trait "
                        f"'{name}'; it will be ignored."
                    )

        unused = [name for name in known if name not in referenced]
        if unused:
            self.print(
                "Per-dataset traits: no dataset selects "
                f"{', '.join(unused)}; those traits will never be applied. "
                "Use slider_traits: null on a dataset to apply every trait there."
            )

    def _build_trait_gates(self, batch, batch_size):
        """Per-item masks selecting which correlated traits apply this step.

        Returns ``None`` when per-dataset gating is off, or a list aligned with
        ``self.correlated_trait_embeds`` of ``(trait, gate)`` where ``gate`` is
        a bool tensor of shape ``(batch_size,)``.
        """
        if not getattr(self.slider, "per_dataset_traits", False):
            return None
        file_items = getattr(batch, "file_items", None)
        if not file_items or len(file_items) != batch_size:
            if not getattr(self, "_trait_gate_warned", False):
                self._trait_gate_warned = True
                self.print(
                    "Per-dataset traits are enabled but the batch does not "
                    "expose one dataset config per item; every trait applies "
                    "to every sample."
                )
            return None

        gates = []
        for trait, _, _ in self.correlated_trait_embeds:
            name = (trait.name or "").strip()
            gate = torch.zeros(batch_size, dtype=torch.bool, device=self.device_torch)
            if not name:
                # Unnamed traits cannot be addressed, so keep the old behaviour.
                gate.fill_(True)
                gates.append((trait, gate))
                continue
            for i, item in enumerate(file_items):
                selected = getattr(
                    getattr(item, "dataset_config", None), "slider_traits", None
                )
                if selected is None:
                    gate[i] = True
                else:
                    gate[i] = name in {str(s).strip() for s in selected}
            gates.append((trait, gate))
        return gates


    def get_guided_loss(
        self,
        noisy_latents: torch.Tensor,
        conditional_embeds: PromptEmbeds,
        match_adapter_assist: bool,
        network_weight_list: list,
        timesteps: torch.Tensor,
        pred_kwargs: dict,
        batch: "DataLoaderBatchDTO",
        noise: torch.Tensor,
        unconditional_embeds: Optional[PromptEmbeds] = None,
        **kwargs,
    ):
        # todo for embeddings, we need to run without trigger words
        was_unet_training = self.sd.unet.training
        was_network_active = False
        if self.network is not None:
            was_network_active = self.network.is_active
            self.network.is_active = False

        # Blank Prompt Preservation (BPP). The normal diffusion-loss path is
        # bypassed for sliders (do_guided_loss=True), so apply it here as an
        # independent additive term instead of folding it into the /3 average.
        bpp_on = bool(getattr(self.train_config, 'blank_prompt_preservation', False))
        bpp_multiplier = float(
            getattr(self.train_config, 'blank_prompt_preservation_multiplier', 1.0) or 0.0
        )
        # A blank anchor_class already preserves the unconditional prompt, so we
        # reuse its target/prediction instead of paying for another pass.
        anchor_is_blank = (
            self.anchor_class is not None
            and self.anchor_class.strip() == ''
            and self.anchor_class_embeds is not None
        )
        bpp_needs_own_embeds = bpp_on and not anchor_is_blank
        if bpp_needs_own_embeds and self.cached_blank_embeds is None:
            raise ValueError(
                "blank_prompt_preservation is enabled but cached blank embeddings "
                "are missing. This should not happen; please report it."
            )

        # do out prior preds first
        with torch.no_grad():
            dtype = get_torch_dtype(self.train_config.dtype)
            self.sd.unet.eval()
            noisy_latents = noisy_latents.to(self.device_torch, dtype=dtype).detach()

            batch_size = noisy_latents.shape[0]

            positive_embeds = concat_prompt_embeds(
                [self.positive_prompt_embeds] * batch_size
            ).to(self.device_torch, dtype=dtype)
            target_class_embeds = concat_prompt_embeds(
                [self.target_class_embeds] * batch_size
            ).to(self.device_torch, dtype=dtype)
            negative_embeds = concat_prompt_embeds(
                [self.negative_prompt_embeds] * batch_size
            ).to(self.device_torch, dtype=dtype)

            anchor_embeds = None
            if self.anchor_class_embeds is not None:
                anchor_embeds = concat_prompt_embeds(
                    [self.anchor_class_embeds] * batch_size
                ).to(self.device_torch, dtype=dtype)

            blank_embeds = None
            if bpp_needs_own_embeds:
                blank_embeds = concat_prompt_embeds(
                    [self.cached_blank_embeds] * batch_size
                ).to(self.device_torch, dtype=dtype)

            trait_gates = self._build_trait_gates(batch, batch_size)
            trait_embeds = []
            for idx, (
                trait,
                trait_positive_embeds,
                trait_negative_embeds,
            ) in enumerate(self.correlated_trait_embeds):
                gate = None
                if trait_gates is not None:
                    gate = trait_gates[idx][1]
                    if not bool(gate.any().item()):
                        # No sample in this batch carries the trait. Its two
                        # frozen rows would only add VRAM and noise, so skip it.
                        continue
                trait_positive = concat_prompt_embeds(
                    [trait_positive_embeds] * batch_size
                ).to(self.device_torch, dtype=dtype)
                trait_negative = concat_prompt_embeds(
                    [trait_negative_embeds] * batch_size
                ).to(self.device_torch, dtype=dtype)
                trait_embeds.append((trait, trait_positive, trait_negative, gate))

            combo_embeds_list = [positive_embeds, target_class_embeds, negative_embeds]
            if anchor_embeds is not None:
                combo_embeds_list.append(anchor_embeds)
            if blank_embeds is not None:
                combo_embeds_list.append(blank_embeds)
            for _, trait_positive, trait_negative, _ in trait_embeds:
                combo_embeds_list.append(trait_positive)
                combo_embeds_list.append(trait_negative)
            num_embeds = len(combo_embeds_list)
            combo_embeds = concat_prompt_embeds(combo_embeds_list)
            # Run the frozen prompt pass in chunks to cap activation memory.
            # The UNet forward is per-sample (GroupNorm and attention do not mix
            # across the batch), so chunked and batched predictions are equal up
            # to kernel nondeterminism. This trades a little throughput for a
            # peak that does not grow with the trait count.
            chunk_groups = getattr(self.slider, "frozen_chunk_groups", None)
            if not chunk_groups or chunk_groups >= num_embeds:
                chunk_groups = num_embeds
            total_rows = num_embeds * batch_size
            chunk_plan = []
            for start in range(0, num_embeds, chunk_groups):
                rows = min(chunk_groups, num_embeds - start)
                if rows == num_embeds:
                    # Unchanged path: pass the full embeds straight through.
                    chunk_plan.append((combo_embeds, rows))
                    continue
                chunk_embeds = slice_prompt_embeds(
                    combo_embeds,
                    start * batch_size,
                    (start + rows) * batch_size,
                    total_rows,
                )
                if chunk_embeds is None:
                    # This model's prompt-embedding layout cannot be sliced by
                    # prompt row; keep the old single call rather than guess.
                    if not getattr(self, "_frozen_chunk_warned", False):
                        self._frozen_chunk_warned = True
                        self.print(
                            "Frozen prompt chunking is not supported for this "
                            "model's prompt-embedding layout; running one full "
                            "frozen pass."
                        )
                    chunk_plan = [(combo_embeds, num_embeds)]
                    break
                chunk_plan.append((chunk_embeds, rows))
            combo_preds = [
                self.sd.predict_noise(
                    latents=torch.cat([noisy_latents] * rows, dim=0),
                    conditional_embeddings=chunk_embeds,
                    timestep=torch.cat([timesteps] * rows, dim=0),
                    guidance_scale=1.0,
                    guidance_embedding_scale=1.0,
                    batch=batch,
                )
                for chunk_embeds, rows in chunk_plan
            ]
            combo_pred = (
                combo_preds[0]
                if len(combo_preds) == 1
                else torch.cat(combo_preds, dim=0)
            )

            combo_pred_chunks = combo_pred.chunk(num_embeds, dim=0)
            positive_pred, neutral_pred, negative_pred = combo_pred_chunks[:3]
            chunk_idx = 3
            anchor_target = None
            if anchor_embeds is not None:
                anchor_target = combo_pred_chunks[chunk_idx]
                chunk_idx += 1
            blank_target = None
            if blank_embeds is not None:
                blank_target = combo_pred_chunks[chunk_idx]
                chunk_idx += 1
            if anchor_is_blank:
                # The blank anchor's target is already the unconditional target.
                blank_target = anchor_target

            trait_predictions = []
            for trait, _, _, gate in trait_embeds:
                trait_positive_pred = combo_pred_chunks[chunk_idx]
                chunk_idx += 1
                trait_negative_pred = combo_pred_chunks[chunk_idx]
                chunk_idx += 1
                trait_predictions.append(
                    (trait, trait_positive_pred, trait_negative_pred, gate)
                )

            # calculate the targets
            guidance_scale = self.slider.guidance_strength

            # enhance_positive_target = neutral_pred + guidance_scale * (
            #     positive_pred - negative_pred
            # )
            # enhance_negative_target = neutral_pred + guidance_scale * (
            #     negative_pred - positive_pred
            # )
            # erase_negative_target = neutral_pred - guidance_scale * (
            #     negative_pred - positive_pred
            # )
            # erase_positive_target = neutral_pred - guidance_scale * (
            #     positive_pred - negative_pred
            # )

            positive = (positive_pred - neutral_pred) - (negative_pred - neutral_pred)
            negative = -positive

            # Decorrelate the slider direction from traits that move with it.
            # This is the training-time equivalent of subtracting a second slider
            # at inference: hold removes the trait component from the direction,
            # push adds a signed offset along it.
            if trait_predictions:
                direction_norm = (
                    positive.flatten(1).float().norm(dim=1).clamp_min(1e-6)
                )

                def masked_mean(values, active):
                    # Per-dataset gating: average the diagnostics over the items
                    # the trait actually applies to, so a mixed batch does not
                    # blend a legible crop with a frame that has no trait.
                    if active is None:
                        return float(values.mean().item())
                    if not bool(active.any().item()):
                        return None
                    return float(values[active].mean().item())

                for idx, (
                    trait,
                    trait_positive_pred,
                    trait_negative_pred,
                    gate,
                ) in enumerate(trait_predictions):
                    name = trait.name or f"trait_{idx}"
                    gate_view = None
                    if gate is not None:
                        gate_view = gate.view(-1, 1, 1, 1).to(dtype)
                    before_trait = positive
                    before_norm = (
                        before_trait.flatten(1).float().norm(dim=1).clamp_min(1e-6)
                    )
                    trait_direction = trait_positive_pred - trait_negative_pred
                    trait_norm = (
                        trait_direction.flatten(1).float().norm(dim=1).clamp_min(1e-6)
                    )
                    trait_unit = (
                        trait_direction.float() / trait_norm.view(-1, 1, 1, 1)
                    ).to(dtype)
                    projection = (
                        (positive.float() * trait_unit.float())
                        .flatten(1)
                        .sum(dim=1, keepdim=True)
                    )
                    current_norm = (
                        positive.flatten(1).float().norm(dim=1).clamp_min(1e-6)
                    )
                    cosine = projection.squeeze(1) / current_norm

                    mode = str(trait.mode).lower()
                    target_correlation = getattr(
                        trait, "target_correlation", None
                    )
                    if target_correlation is not None:
                        strength = solve_decorrelation_strength(
                            cosine,
                            target_correlation,
                            mode,
                            getattr(trait, "strength_range", None),
                        ).to(dtype)
                        strength_mean = masked_mean(strength, gate)
                        if strength_mean is not None:
                            self.additional_logs[f"slider/strength/{name}"] = (
                                strength_mean
                            )
                        strength_view = strength.view(-1, 1, 1, 1)
                    else:
                        strength_view = float(trait.strength)

                    if mode == "push":
                        offset = (
                            strength_view
                            * direction_norm.view(-1, 1, 1, 1)
                            * trait_unit.float()
                        ).to(dtype)
                        if gate_view is not None:
                            offset = offset * gate_view
                        positive = positive + offset
                    else:
                        offset = (
                            strength_view
                            * projection.view(-1, 1, 1, 1)
                            * trait_unit.float()
                        ).to(dtype)
                        if gate_view is not None:
                            offset = offset * gate_view
                        positive = positive - offset

                    residual_norm = (
                        positive.flatten(1).float().norm(dim=1).clamp_min(1e-6)
                    )
                    # A near-collinear trait plus a full hold can remove almost
                    # the whole slider direction. Keep the previous direction for
                    # those batch items instead of training on a degenerate target.
                    too_small = residual_norm < 0.05 * before_norm
                    if bool(too_small.any().item()):
                        positive = torch.where(
                            too_small.view(-1, 1, 1, 1),
                            before_trait,
                            positive,
                        )
                        residual_norm = (
                            positive.flatten(1).float().norm(dim=1).clamp_min(1e-6)
                        )
                        warned = getattr(self, "_corr_warned", None)
                        if warned is None:
                            warned = set()
                            self._corr_warned = warned
                        if name not in warned:
                            warned.add(name)
                            self.print(
                                f"Correlated trait '{name}' is nearly collinear with "
                                f"the slider direction; decorrelation was skipped for "
                                f"the steps where it would remove almost all of it."
                            )

                    residual = (
                        (positive.float() * trait_unit.float())
                        .flatten(1)
                        .sum(dim=1, keepdim=True)
                    ).squeeze(1) / residual_norm

                    corr_value = masked_mean(cosine, gate)
                    if corr_value is not None:
                        self.additional_logs[f"slider/corr/{name}"] = corr_value
                    corr_left_value = masked_mean(residual, gate)
                    if corr_left_value is not None:
                        self.additional_logs[f"slider/corr_left/{name}"] = (
                            corr_left_value
                        )
                negative = -positive

            enhance_positive_target = neutral_pred + guidance_scale * positive
            enhance_negative_target = neutral_pred + guidance_scale * negative
            erase_negative_target = neutral_pred - guidance_scale * negative
            erase_positive_target = neutral_pred - guidance_scale * positive
            
            # normalize to neutral std/mean
            enhance_positive_target = norm_like_tensor(
                enhance_positive_target, neutral_pred
            )
            enhance_negative_target = norm_like_tensor(
                enhance_negative_target, neutral_pred
            )
            erase_negative_target = norm_like_tensor(
                erase_negative_target, neutral_pred
            )
            erase_positive_target = norm_like_tensor(
                erase_positive_target, neutral_pred
            )

            if was_unet_training:
                self.sd.unet.train()

            # restore network
            if self.network is not None:
                self.network.is_active = was_network_active

            # Build the LoRA-active pass. Reuse the anchor prediction as the
            # blank prediction when the anchor is blank, so the common case does
            # not add an extra forward pass.
            pred_embeds_list = [target_class_embeds]
            if anchor_embeds is not None:
                pred_embeds_list.append(anchor_embeds)
            if blank_embeds is not None:
                pred_embeds_list.append(blank_embeds)
            num_pred_embeds = len(pred_embeds_list)
            embeds = concat_prompt_embeds(pred_embeds_list).to(
                self.device_torch, dtype=dtype
            )

            noisy_latents = torch.cat([noisy_latents] * num_pred_embeds, dim=0).to(
                self.device_torch, dtype=dtype
            )
            timesteps = torch.cat([timesteps] * num_pred_embeds, dim=0)

        def split_pred(pred):
            chunks = pred.chunk(num_pred_embeds, dim=0)
            class_pred = chunks[0]
            idx = 1
            anchor_pred = None
            if anchor_embeds is not None:
                anchor_pred = chunks[idx]
                idx += 1
            blank_pred = None
            if blank_embeds is not None:
                blank_pred = chunks[idx]
                idx += 1
            if anchor_is_blank:
                blank_pred = anchor_pred
            return class_pred, anchor_pred, blank_pred

        def bpp_term(blank_pred):
            if not bpp_on:
                return torch.zeros((), device=self.device_torch, dtype=dtype)
            return torch.nn.functional.mse_loss(blank_pred, blank_target) * bpp_multiplier

        slider_terms = []
        anchor_terms = []
        bpp_terms = []

        # do positive first
        self.network.set_multiplier(1.0)
        pred = self.sd.predict_noise(
            latents=noisy_latents,
            conditional_embeddings=embeds,
            timestep=timesteps,
            guidance_scale=1.0,
            guidance_embedding_scale=1.0,
            batch=batch,
        )

        class_pred, anchor_pred, blank_pred = split_pred(pred)

        # enhance positive loss
        enhance_loss = torch.nn.functional.mse_loss(class_pred, enhance_positive_target)

        erase_loss = torch.nn.functional.mse_loss(class_pred, erase_negative_target)

        if anchor_target is None:
            anchor_loss = torch.zeros_like(erase_loss)
        else:
            anchor_loss = torch.nn.functional.mse_loss(anchor_pred, anchor_target)

        anchor_loss = anchor_loss * self.slider.anchor_strength

        bpp_loss = bpp_term(blank_pred)

        slider_terms.append(((enhance_loss + erase_loss) / 2.0).detach())
        if anchor_target is not None:
            anchor_terms.append(anchor_loss.detach())
        if bpp_on:
            bpp_terms.append(bpp_loss.detach())

        # send backward now because gradient checkpointing needs network polarity intact
        total_pos_loss = (enhance_loss + erase_loss + anchor_loss) / 3.0 + bpp_loss
        total_pos_loss.backward()
        total_pos_loss = total_pos_loss.detach()

        # now do negative
        self.network.set_multiplier(-1.0)
        pred = self.sd.predict_noise(
            latents=noisy_latents,
            conditional_embeddings=embeds,
            timestep=timesteps,
            guidance_scale=1.0,
            guidance_embedding_scale=1.0,
            batch=batch,
        )

        class_pred, anchor_pred, blank_pred = split_pred(pred)

        # enhance negative loss
        enhance_loss = torch.nn.functional.mse_loss(class_pred, enhance_negative_target)
        erase_loss = torch.nn.functional.mse_loss(class_pred, erase_positive_target)

        if anchor_target is None:
            anchor_loss = torch.zeros_like(erase_loss)
        else:
            anchor_loss = torch.nn.functional.mse_loss(anchor_pred, anchor_target)
        anchor_loss = anchor_loss * self.slider.anchor_strength

        bpp_loss = bpp_term(blank_pred)

        slider_terms.append(((enhance_loss + erase_loss) / 2.0).detach())
        if anchor_target is not None:
            anchor_terms.append(anchor_loss.detach())
        if bpp_on:
            bpp_terms.append(bpp_loss.detach())

        total_neg_loss = (enhance_loss + erase_loss + anchor_loss) / 3.0 + bpp_loss
        total_neg_loss.backward()
        total_neg_loss = total_neg_loss.detach()

        self.network.set_multiplier(1.0)

        total_loss = (total_pos_loss + total_neg_loss) / 2.0

        # log the components separately so the loss graph can show the
        # decomposition instead of one blended curve
        self.additional_logs['loss/slider'] = float(
            torch.stack(slider_terms).mean().item()
        )
        if anchor_terms:
            self.additional_logs['loss/anchor'] = float(
                torch.stack(anchor_terms).mean().item()
            )
        if bpp_terms:
            self.additional_logs['loss/preservation'] = float(
                torch.stack(bpp_terms).mean().item()
            )

        # add a grad so backward works right
        total_loss.requires_grad_(True)
        return total_loss
