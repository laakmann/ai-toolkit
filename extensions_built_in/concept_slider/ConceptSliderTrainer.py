import copy
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional

import torch

from extensions_built_in.sd_trainer.DiffusionTrainer import DiffusionTrainer
from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds
from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO
from toolkit.prompt_utils import PromptEmbeds, concat_prompt_embeds
from toolkit.train_tools import get_torch_dtype


# Decorrelation solver modes. `auto` resolves at startup to `joint` for full
# holds and `iterative` otherwise.
DECORR_MODES = ("auto", "sequential", "iterative", "joint")
DECORR_MAX_PASSES = 24
DECORR_TOLERANCE = 0.005
DECORR_RANK_TOL = 1e-3
DECORR_MIN_RESIDUAL = 0.05
DECORR_CALIBRATION_STEPS = 8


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
        # How correlated traits are removed. `auto` picks the best solver for
        # the configured holds; `sequential` is the original one-pass loop.
        mode = str(kwargs.get("decorrelation_mode", "auto") or "auto").lower()
        self.decorrelation_mode: str = mode if mode in DECORR_MODES else "auto"
        # Sort iterative corrections by measured coupling instead of list order.
        # `sequential` always uses list order; `joint` ignores order entirely.
        self.decorrelation_auto_order: bool = bool(
            kwargs.get("decorrelation_auto_order", True)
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


def solve_decorrelation_strength_tensor(
    cosine: torch.Tensor,
    target,
    mode: str,
    strength_range=None,
) -> torch.Tensor:
    """Solve for the per-item strength that gives a target residual cosine.

    ``cosine`` is the signed cosine between the slider direction and the trait
    direction before correction, one value per batch item. ``target`` may be a
    scalar or a tensor broadcastable to ``cosine``; the latter is what lets the
    iterative solver hit a per-item target derived from a fixed strength.

    The residual cosine is an analytic function of the strength:

        hold: corr(s) = r * (1 - s) / sqrt(1 - r^2 * (2s - s^2))
        push: corr(s) = (r + s) / sqrt(1 + 2 * r * s + s^2)

    Inverting each gives the closed form used here, so a target is hit exactly
    without feedback, a running average, or a controller. ``strength_range``
    bounds the result; when it is None a conservative default is used per mode.
    """
    r = cosine.float()
    if isinstance(target, torch.Tensor):
        t = target.float().to(r.device)
        if t.shape != r.shape:
            t = t.expand_as(r)
    else:
        t = torch.full_like(r, float(target))
    is_push = str(mode).lower() == "push"
    eps = 1e-6
    zero = torch.zeros_like(r)

    # A target of +/-1 is fully coupled or fully inverted; neither is a useful
    # residual to solve for, so leave the direction alone.
    valid = t.abs() < 1.0 - eps

    # sqrt((1 - r^2) / (1 - t^2)), guarded against round-off outside [0, 1].
    factor = ((1.0 - r * r).clamp_min(0.0) / (1.0 - t * t).clamp_min(eps)).sqrt()

    if is_push:
        strength = -r + t * factor
    else:
        r_safe = torch.where(r.abs() < eps, torch.full_like(r, eps), r)
        strength = 1.0 - (t / r_safe) * factor
        # If the coupling is already at or below a same-signed target, there is
        # nothing to remove. Do not amplify it into an overshoot.
        same_sign = (r * t) >= 0
        already_within = same_sign & (r.abs() <= t.abs() + eps)
        strength = torch.where(already_within, zero, strength)

    strength = torch.where(valid, strength, zero)
    if strength_range is None:
        low, high = (-2.0, 2.0) if is_push else (0.0, 2.0)
    else:
        low, high = strength_range
    return strength.clamp(min=float(low), max=float(high))


def solve_decorrelation_strength(
    cosine: torch.Tensor,
    target: float,
    mode: str,
    strength_range=None,
) -> torch.Tensor:
    """Scalar-target wrapper kept for callers and tests."""
    return solve_decorrelation_strength_tensor(
        cosine, target, mode, strength_range
    )


def corr_after_hold(r: torch.Tensor, strength: float) -> torch.Tensor:
    """Residual cosine after one hold with a fixed strength.

    This is the forward form of :func:`solve_decorrelation_strength`. Turning a
    fixed strength into a target once is what stops a repeated pass from
    compounding ``strength: 0.5`` into full removal.
    """
    s = float(strength)
    r = r.float().clamp(-1.0, 1.0)
    denom = (1.0 - r * r * (2.0 * s - s * s)).clamp_min(1e-12).sqrt()
    return (r * (1.0 - s) / denom).clamp(-1.0, 1.0)


def is_exact_hold(spec) -> bool:
    """True when a hold removes the whole projection (strength 1 / target 0)."""
    target = getattr(spec, "target_correlation", None)
    if target is not None:
        return abs(float(target)) <= 1e-6
    return abs(float(getattr(spec, "strength", 1.0)) - 1.0) <= 1e-6


def _masked_mean_value(values: torch.Tensor, mask) -> Optional[float]:
    if values.numel() == 0:
        return None
    if mask is None:
        return float(values.mean().item())
    if not bool(mask.any().item()):
        return None
    return float(values[mask].mean().item())


@dataclass
class DecorrelationResult:
    direction: torch.Tensor
    solver: str
    corr_raw: dict = field(default_factory=dict)
    corr_final: dict = field(default_factory=dict)
    corr_applied: dict = field(default_factory=dict)
    corr_after: dict = field(default_factory=dict)
    strength_used: dict = field(default_factory=dict)
    residual_fraction: Optional[torch.Tensor] = None
    max_corr: Optional[torch.Tensor] = None
    overlap_max: Optional[torch.Tensor] = None
    overlap_pair: Optional[tuple] = None
    converged: Optional[torch.Tensor] = None
    rank: Optional[torch.Tensor] = None
    skipped: Optional[torch.Tensor] = None
    direction_norm: Optional[torch.Tensor] = None
    final_norm: Optional[torch.Tensor] = None
    proj_raw: dict = field(default_factory=dict)
    proj_final: dict = field(default_factory=dict)
    passes: int = 1
    warnings: list = field(default_factory=list)


def decorrelate_direction(
    direction: torch.Tensor,
    trait_directions: list,
    trait_specs: list,
    gates=None,
    solver: str = "auto",
    auto_order: bool = True,
    max_passes: int = DECORR_MAX_PASSES,
    tolerance: float = DECORR_TOLERANCE,
    rank_tolerance: float = DECORR_RANK_TOL,
    min_residual_fraction: float = DECORR_MIN_RESIDUAL,
) -> DecorrelationResult:
    """Remove correlated-trait components from the slider direction.

    ``direction`` and every trait direction are ``(B, D)``. Trait directions
    are normalised per item; a zero direction or a false gate makes a trait
    inactive for that item. Returns the corrected direction plus per-item
    diagnostics. Pure: no model calls, so the modes are directly comparable.
    """
    eps = 1e-8
    v0 = direction.float()
    b = v0.shape[0]
    n0 = v0.norm(dim=1).clamp_min(eps)
    n_traits = len(trait_specs)
    names = [
        getattr(spec, "name", "") or f"trait_{i}"
        for i, spec in enumerate(trait_specs)
    ]
    modes = [
        str(getattr(spec, "mode", "hold") or "hold").lower()
        for spec in trait_specs
    ]

    if gates is None:
        gates = [None] * n_traits
    norm_gates = []
    for gate in gates:
        if gate is None:
            norm_gates.append(torch.ones(b, dtype=torch.bool, device=v0.device))
        else:
            norm_gates.append(
                gate.to(device=v0.device, dtype=torch.bool).reshape(b)
            )

    units = []
    active = []
    for direction_i, gate in zip(trait_directions, norm_gates):
        flat = direction_i.float()
        norm = flat.norm(dim=1, keepdim=True).clamp_min(eps)
        unit = flat / norm
        is_active = gate & (norm.squeeze(1) > eps)
        units.append(unit * is_active.unsqueeze(1).float())
        active.append(is_active)

    if n_traits:
        corr_raw_t = torch.stack(
            [(v0 * unit).sum(dim=1) / n0 for unit in units], dim=1
        )
        active_mask = torch.stack(active, dim=1)
    else:
        corr_raw_t = torch.zeros(b, 0, device=v0.device)
        active_mask = torch.zeros(b, 0, dtype=torch.bool, device=v0.device)

    # Derive a target for every hold. Explicit targets win; a fixed strength is
    # converted once from the raw coupling so repeated passes cannot compound.
    targets = []
    ranges = []
    for i, spec in enumerate(trait_specs):
        target = getattr(spec, "target_correlation", None)
        if modes[i] == "push":
            targets.append(None if target is None else float(target))
            ranges.append(getattr(spec, "strength_range", None))
        elif target is not None:
            targets.append(float(target))
            ranges.append(getattr(spec, "strength_range", None))
        else:
            targets.append(
                corr_after_hold(
                    corr_raw_t[:, i], getattr(spec, "strength", 1.0)
                )
            )
            # A derived target must not be clamped, or strength 3 would become
            # strength 2 the moment it is expressed as a target.
            ranges.append((-1e6, 1e6))

    hold_indices = [i for i, mode in enumerate(modes) if mode != "push"]
    push_indices = [i for i, mode in enumerate(modes) if mode == "push"]
    warnings = []

    resolved = str(solver or "auto").lower()
    if resolved == "auto":
        resolved = (
            "joint"
            if all(is_exact_hold(trait_specs[i]) for i in hold_indices)
            else "iterative"
        )
    elif resolved == "joint" and not all(
        is_exact_hold(trait_specs[i]) for i in hold_indices
    ):
        warnings.append(
            "joint requires full holds; falling back to iterative."
        )
        resolved = "iterative"
    if resolved not in ("sequential", "iterative", "joint"):
        warnings.append(
            f"unknown decorrelation solver '{solver}'; using iterative."
        )
        resolved = "iterative"

    order = list(range(n_traits))
    if resolved == "iterative" and auto_order and hold_indices:
        scores = []
        for i in hold_indices:
            score = _masked_mean_value(corr_raw_t[:, i].abs(), active[i])
            scores.append((score if score is not None else 0.0, i))
        scores.sort(key=lambda item: (-item[0], item[1]))
        order = [i for _, i in scores] + push_indices

    v = v0.clone()
    corr_applied = {}
    corr_after = {}
    strength_used = {}
    skipped = torch.zeros(b, dtype=torch.bool, device=v0.device)
    converged = torch.ones(b, dtype=torch.bool, device=v0.device)
    rank = active_mask.sum(dim=1).long()
    passes = 1

    if resolved == "sequential":
        for i in range(n_traits):
            unit = units[i]
            gate = active[i].unsqueeze(1).float()
            projection = (v * unit).sum(dim=1, keepdim=True)
            current_norm = v.norm(dim=1, keepdim=True).clamp_min(eps)
            cosine = projection / current_norm
            corr_applied[names[i]] = cosine.squeeze(1)
            target = getattr(trait_specs[i], "target_correlation", None)
            trait_range = getattr(trait_specs[i], "strength_range", None)
            if modes[i] == "push":
                if target is not None:
                    strength = solve_decorrelation_strength_tensor(
                        cosine.squeeze(1), float(target), "push", trait_range
                    ).unsqueeze(1)
                else:
                    strength = torch.full_like(
                        cosine, float(getattr(trait_specs[i], "strength", 1.0))
                    )
                strength_used[names[i]] = strength.squeeze(1)
                offset = strength * n0.unsqueeze(1) * unit
                v = v + offset * gate
            else:
                if target is not None:
                    strength = solve_decorrelation_strength_tensor(
                        cosine.squeeze(1), float(target), "hold", trait_range
                    ).unsqueeze(1)
                else:
                    strength = torch.full_like(
                        cosine, float(getattr(trait_specs[i], "strength", 1.0))
                    )
                strength_used[names[i]] = strength.squeeze(1)
                before = v
                before_norm = current_norm
                offset = strength * projection * unit
                v = v - offset * gate
                residual_norm = v.norm(dim=1, keepdim=True).clamp_min(eps)
                too_small = (
                    residual_norm.squeeze(1)
                    < min_residual_fraction * before_norm.squeeze(1)
                )
                if bool(too_small.any().item()):
                    v = torch.where(too_small.unsqueeze(1), before, v)
                    skipped |= too_small
                    warnings.append(
                        f"correlated trait '{names[i]}' is nearly collinear with "
                        "the slider direction; decorrelation was skipped for the "
                        "steps where it would remove almost all of it."
                    )
            corr_after[names[i]] = (v * unit).sum(dim=1) / v.norm(
                dim=1
            ).clamp_min(eps)

    elif resolved == "iterative":
        hold_order = [i for i in order if modes[i] != "push"]
        # A target clamped short of its value must be applied once, not on every
        # pass, or a clamped strength would compound into full removal.
        iter_flags = {}
        unreachable = torch.zeros(b, dtype=torch.bool, device=v0.device)
        for i in hold_order:
            explicit = getattr(trait_specs[i], "target_correlation", None)
            trait_range = getattr(trait_specs[i], "strength_range", None)
            if explicit is not None and trait_range is not None:
                raw = solve_decorrelation_strength_tensor(
                    corr_raw_t[:, i], float(explicit), "hold", (-1e6, 1e6)
                )
                clamped = solve_decorrelation_strength_tensor(
                    corr_raw_t[:, i], float(explicit), "hold", trait_range
                )
                flags = (raw - clamped).abs() <= 1e-5
                iter_flags[i] = flags
                unreachable |= active[i] & ~flags
            else:
                iter_flags[i] = torch.ones(
                    b, dtype=torch.bool, device=v0.device
                )

        max_err = torch.full((b,), float("inf"), device=v0.device)
        for pass_idx in range(1, max(1, int(max_passes)) + 1):
            passes = pass_idx
            for i in hold_order:
                unit = units[i]
                if pass_idx == 1:
                    do = active[i]
                else:
                    do = active[i] & iter_flags[i]
                projection = (v * unit).sum(dim=1, keepdim=True)
                current_norm = v.norm(dim=1, keepdim=True).clamp_min(eps)
                cosine = (projection / current_norm).squeeze(1)
                target = targets[i]
                if isinstance(target, torch.Tensor):
                    target_vec = target.to(v0.device)
                else:
                    target_vec = torch.full_like(cosine, float(target))
                strength = solve_decorrelation_strength_tensor(
                    cosine, target_vec, "hold", ranges[i]
                )
                offset = strength.unsqueeze(1) * projection * unit
                v = v - offset * do.unsqueeze(1).float()
                if pass_idx == 1:
                    strength_used[names[i]] = strength
                    # If a target needed a strength outside its range, freeze
                    # the trait after this first application. Re-applying the
                    # clamped strength on later passes would compound it.
                    after_first = (v * unit).sum(dim=1) / v.norm(
                        dim=1
                    ).clamp_min(eps)
                    missed = (after_first - target_vec).abs() > tolerance
                    already_ok = ((cosine * target_vec) >= 0) & (
                        cosine.abs() <= target_vec.abs() + 1e-6
                    )
                    low, high = (
                        ranges[i] if ranges[i] is not None else (0.0, 2.0)
                    )
                    at_bound = (strength <= float(low) + 1e-6) | (
                        strength >= float(high) - 1e-6
                    )
                    freeze = active[i] & missed & at_bound & ~already_ok
                    if bool(freeze.any().item()):
                        iter_flags[i] = iter_flags[i] & ~freeze
                        unreachable |= freeze
            # Recompute every residual after the full pass. Checking each trait
            # immediately after its own correction hides the re-contamination
            # that a later trait in the same pass causes.
            max_err = torch.zeros(b, device=v0.device)
            for i in hold_order:
                if not bool(active[i].any().item()):
                    continue
                after = (v * units[i]).sum(dim=1) / v.norm(
                    dim=1
                ).clamp_min(eps)
                target = targets[i]
                if isinstance(target, torch.Tensor):
                    target_vec = target.to(v0.device)
                else:
                    target_vec = torch.full_like(after, float(target))
                error = (after - target_vec).abs()
                # A coupling already inside a same-signed target counts as
                # satisfied; the solver intentionally leaves it alone.
                within = ((after * target_vec) >= 0) & (
                    after.abs() <= target_vec.abs() + 1e-6
                )
                error = torch.where(
                    within, torch.zeros_like(error), error
                )
                error = torch.where(
                    active[i], error, torch.zeros_like(error)
                )
                max_err = torch.maximum(max_err, error)
            if float(max_err.max().item()) < tolerance:
                break
        converged = (max_err <= tolerance) & ~unreachable
        if bool(unreachable.any().item()):
            warnings.append(
                "one or more targets were clamped by strength_range and could "
                "not be reached; the clamped correction was applied once."
            )

    else:  # joint
        hold_order = [i for i in order if modes[i] != "push"]
        if hold_order:
            stacked = torch.stack([units[i] for i in hold_order], dim=1)
            gram = stacked @ stacked.transpose(1, 2)
            evals, evecs = torch.linalg.eigh(gram)
            max_eval = evals[:, -1].clamp_min(eps)
            keep = evals > (rank_tolerance * max_eval).unsqueeze(1)
            inverse = torch.where(
                keep, 1.0 / evals.clamp_min(eps), torch.zeros_like(evals)
            )
            coeff = (stacked @ v.unsqueeze(-1)).squeeze(-1)
            projected = evecs @ (
                inverse.unsqueeze(-1)
                * (evecs.transpose(1, 2) @ coeff.unsqueeze(-1))
            )
            v = v - (stacked.transpose(1, 2) @ projected).squeeze(-1)
            rank = keep.sum(dim=1).long()
            if bool((rank < active_mask.sum(dim=1)).any().item()):
                warnings.append(
                    "some trait directions are nearly collinear; the redundant "
                    "direction was dropped from the joint solve."
                )
            for i in hold_order:
                strength_used[names[i]] = torch.ones(
                    b, device=v0.device, dtype=torch.float32
                )
        # Reverting to the original direction is the honest answer when the
        # traits span almost all of it: no strength can separate them.
        residual_norm = v.norm(dim=1)
        too_small = residual_norm < min_residual_fraction * n0
        if bool(too_small.any().item()):
            v = torch.where(too_small.unsqueeze(1), v0, v)
            skipped |= too_small
            warnings.append(
                "the correlated traits span almost all of the slider direction; "
                "keeping the original direction for the affected items. This is "
                "a base-model separation problem, not a strength problem."
            )

    if resolved in ("iterative", "joint"):
        push_order = [i for i in order if modes[i] == "push"]
        for i in push_order:
            unit = units[i]
            gate = active[i].unsqueeze(1).float()
            projection = (v * unit).sum(dim=1, keepdim=True)
            current_norm = v.norm(dim=1, keepdim=True).clamp_min(eps)
            cosine = (projection / current_norm).squeeze(1)
            target = targets[i]
            if target is not None:
                strength = solve_decorrelation_strength_tensor(
                    cosine, float(target), "push", ranges[i]
                )
            else:
                strength = torch.full_like(
                    cosine, float(getattr(trait_specs[i], "strength", 1.0))
                )
            strength_used[names[i]] = strength
            offset = strength.unsqueeze(1) * n0.unsqueeze(1) * unit
            v = v + offset * gate

    corr_raw = {}
    corr_final = {}
    for i in range(n_traits):
        corr_raw[names[i]] = corr_raw_t[:, i]
        corr_final[names[i]] = (v * units[i]).sum(dim=1) / v.norm(
            dim=1
        ).clamp_min(eps)

    residual_fraction = v.norm(dim=1) / n0
    if n_traits:
        stacked_corr = torch.stack(
            [corr_final[names[i]].abs() for i in range(n_traits)], dim=1
        )
        max_corr = torch.where(
            active_mask, stacked_corr, torch.zeros_like(stacked_corr)
        ).max(dim=1).values
        unit_matrix = torch.stack(units, dim=1)
        pairwise = (unit_matrix @ unit_matrix.transpose(1, 2)).abs()
        overlap_max = torch.zeros(b, device=v0.device)
        overlap_pair = None
        best = -1.0
        for a in range(n_traits):
            for c in range(a + 1, n_traits):
                pair_mask = active[a] & active[c]
                pair_value = _masked_mean_value(pairwise[:, a, c], pair_mask)
                if pair_value is None:
                    continue
                overlap_max = torch.maximum(
                    overlap_max,
                    torch.where(
                        pair_mask,
                        pairwise[:, a, c],
                        torch.zeros(b, device=v0.device),
                    ),
                )
                if pair_value > best:
                    best = pair_value
                    overlap_pair = (names[a], names[c])
    else:
        max_corr = torch.zeros(b, device=v0.device)
        overlap_max = torch.zeros(b, device=v0.device)
        overlap_pair = None

    # Signed projections give the absolute shift along each trait axis; the
    # cosines alone say nothing about how large the direction is.
    proj_raw = {names[i]: (v0 * units[i]).sum(dim=1) for i in range(n_traits)}
    proj_final = {names[i]: (v * units[i]).sum(dim=1) for i in range(n_traits)}

    return DecorrelationResult(
        direction=v,
        solver=resolved,
        corr_raw=corr_raw,
        corr_final=corr_final,
        corr_applied=corr_applied,
        corr_after=corr_after,
        strength_used=strength_used,
        residual_fraction=residual_fraction,
        max_corr=max_corr,
        overlap_max=overlap_max,
        overlap_pair=overlap_pair,
        converged=converged,
        rank=rank,
        skipped=skipped,
        direction_norm=n0,
        final_norm=v.norm(dim=1),
        proj_raw=proj_raw,
        proj_final=proj_final,
        passes=passes,
        warnings=list(dict.fromkeys(warnings)),
    )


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
        self._decorr_mode = self.slider.decorrelation_mode
        self._decorr_calibration = None
        self._decorr_calibrated = False
        self._decorr_warned = set()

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
                self._resolve_decorrelation_mode()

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

    def _resolve_decorrelation_mode(self):
        """Resolve ``auto`` once so every step uses the same solver."""
        configured = getattr(self.slider, "decorrelation_mode", "auto")
        holds = [
            trait
            for trait, _, _ in self.correlated_trait_embeds
            if str(getattr(trait, "mode", "hold")).lower() != "push"
        ]
        exact = all(is_exact_hold(trait) for trait in holds)
        if configured == "auto":
            resolved = "joint" if exact else "iterative"
        elif configured == "joint" and not exact:
            resolved = "iterative"
            self.print(
                "Decorrelator: joint requires full holds (strength 1 or "
                "target_correlation 0); falling back to iterative."
            )
        elif configured in DECORR_MODES:
            resolved = configured
        else:
            resolved = "iterative"
            self.print(
                f"Decorrelator: unknown mode '{configured}'; using iterative."
            )
        self._decorr_mode = resolved
        self.print(
            f"Decorrelator: mode={configured} -> {resolved}, "
            f"order="
            f"{'auto' if getattr(self.slider, 'decorrelation_auto_order', True) else 'manual'}, "
            f"{len(self.correlated_trait_embeds)} trait(s), {len(holds)} hold(s)."
        )

    def _print_decorrelation_warnings(self, warnings):
        for message in warnings:
            if message in self._decorr_warned:
                continue
            self._decorr_warned.add(message)
            self.print(message)

    def _record_decorrelation_calibration(
        self, result, names, gates, masked_mean
    ):
        """Accumulate the first few steps and print one calibration summary."""
        if self._decorr_calibrated or DECORR_CALIBRATION_STEPS <= 0:
            return
        if self._decorr_calibration is None:
            self._decorr_calibration = {
                "steps": 0,
                "corr": {},
                "counts": {},
                "overlap": 0.0,
                "overlap_pair": None,
                "residual": 0.0,
                "converged": 0.0,
                "solver": result.solver,
            }
        state = self._decorr_calibration
        any_active = None
        for gate in gates:
            active = (
                gate
                if gate is not None
                else torch.ones(
                    result.direction.shape[0],
                    dtype=torch.bool,
                    device=result.direction.device,
                )
            )
            any_active = active if any_active is None else (any_active | active)
        if any_active is None or not bool(any_active.any().item()):
            return
        for i, name in enumerate(names):
            value = masked_mean(result.corr_raw.get(name), gates[i])
            if value is None:
                continue
            state["corr"][name] = state["corr"].get(name, 0.0) + abs(value)
            state["counts"][name] = state["counts"].get(name, 0) + 1
        state["steps"] += 1
        state["overlap"] += masked_mean(result.overlap_max, any_active) or 0.0
        state["residual"] += (
            masked_mean(result.residual_fraction, any_active) or 0.0
        )
        state["converged"] += (
            masked_mean(result.converged.float(), any_active) or 0.0
        )
        if result.overlap_pair is not None:
            state["overlap_pair"] = result.overlap_pair
        if state["steps"] < DECORR_CALIBRATION_STEPS:
            return
        self._decorr_calibrated = True
        steps = max(1, state["steps"])
        traits = ", ".join(
            f"{name} r={state['corr'][name] / max(1, state['counts'][name]):.2f}"
            for name in state["corr"]
        )
        pair = state["overlap_pair"]
        pair_text = f" ({pair[0]}/{pair[1]})" if pair else ""
        overlap = state["overlap"] / steps
        residual = state["residual"] / steps
        converged = state["converged"] / steps
        self.print(
            f"Decorrelator calibration ({state['steps']} steps):\n"
            f"  mode: {getattr(self.slider, 'decorrelation_mode', 'auto')} "
            f"-> {state['solver']}\n"
            f"  traits: {traits or 'none'}\n"
            f"  max pairwise overlap: {overlap:.2f}{pair_text}\n"
            f"  mean residual after removal: {residual:.2f} of |v| "
            f"({(1.0 - residual) * 100:.0f}% removed)"
        )
        if overlap > 0.95:
            self.print(
                "  warning: two traits are nearly collinear. Merge them, or "
                "supply paired images where the direction comes from the edit."
            )
        for name, total in state["corr"].items():
            mean = total / max(1, state["counts"].get(name, 1))
            if mean > 0.98:
                self.print(
                    f"  warning: trait '{name}' is nearly collinear with the "
                    "slider direction; it cannot be separated by projection."
                )
        if residual < 0.5:
            self.print(
                "  warning: more than half of the slider direction was removed; "
                "the traits may be broader than intended. Check the trait list "
                "and strengths."
            )
        if converged < 0.8:
            self.print(
                "  warning: some targets could not be reached; check for "
                "conflicting targets or a strength_range clamp."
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

            # The model's own estimate of the slider shift, in noise space.
            # The norm is scale-dependent, so also log it relative to the
            # neutral prediction, which is comparable across steps and models.
            slider_norm_before = positive.flatten(1).float().norm(dim=1)
            neutral_norm = (
                neutral_pred.flatten(1).float().norm(dim=1).clamp_min(1e-8)
            )
            self.additional_logs["slider/shift_norm"] = float(
                slider_norm_before.mean().item()
            )
            self.additional_logs["slider/shift_ratio"] = float(
                (slider_norm_before / neutral_norm).mean().item()
            )
            final_norm_for_shift = slider_norm_before

            # Decorrelate the slider direction from traits that move with it.
            # The solver is pure: it takes the flattened direction and returns
            # the corrected one plus diagnostics, so `sequential`, `iterative`,
            # and `joint` are directly comparable.
            if trait_predictions:

                def masked_mean(values, active):
                    # Per-dataset gating: average the diagnostics over the items
                    # the trait actually applies to, so a mixed batch does not
                    # blend a legible crop with a frame that has no trait.
                    if values is None:
                        return None
                    if active is None:
                        return float(values.mean().item())
                    if not bool(active.any().item()):
                        return None
                    return float(values[active].mean().item())

                flat_positive = positive.flatten(1).float()
                trait_dirs = [
                    (trait_positive_pred - trait_negative_pred).flatten(1)
                    for _, trait_positive_pred, trait_negative_pred, _ in trait_predictions
                ]
                trait_specs = [trait for trait, _, _, _ in trait_predictions]
                trait_gates = [gate for _, _, _, gate in trait_predictions]
                result = decorrelate_direction(
                    flat_positive,
                    trait_dirs,
                    trait_specs,
                    trait_gates,
                    solver=getattr(self, "_decorr_mode", None)
                    or getattr(self.slider, "decorrelation_mode", "auto"),
                    auto_order=getattr(
                        self.slider, "decorrelation_auto_order", True
                    ),
                )
                positive = result.direction.reshape_as(positive).to(dtype)
                final_norm_for_shift = result.final_norm
                self._print_decorrelation_warnings(result.warnings)

                for idx, spec in enumerate(trait_specs):
                    name = spec.name or f"trait_{idx}"
                    gate = trait_gates[idx]
                    for key, table in (
                        ("slider/corr_raw", result.corr_raw),
                        ("slider/corr_final", result.corr_final),
                    ):
                        value = masked_mean(table.get(name), gate)
                        if value is not None:
                            self.additional_logs[f"{key}/{name}"] = value
                    for key, table in (
                        ("slider/proj_raw", result.proj_raw),
                        ("slider/proj_final", result.proj_final),
                    ):
                        value = masked_mean(table.get(name), gate)
                        if value is not None:
                            self.additional_logs[f"{key}/{name}"] = value
                    # `corr` / `corr_left` stay as the legacy pair in
                    # sequential mode; in the new modes they alias raw/final
                    # so existing graphs keep a consistent pair of series.
                    if result.corr_applied:
                        corr_value = masked_mean(
                            result.corr_applied.get(name), gate
                        )
                        corr_left = masked_mean(
                            result.corr_after.get(name), gate
                        )
                    else:
                        corr_value = masked_mean(
                            result.corr_raw.get(name), gate
                        )
                        corr_left = masked_mean(
                            result.corr_final.get(name), gate
                        )
                    if corr_value is not None:
                        self.additional_logs[f"slider/corr/{name}"] = corr_value
                    if corr_left is not None:
                        self.additional_logs[f"slider/corr_left/{name}"] = corr_left
                    if getattr(spec, "target_correlation", None) is not None:
                        strength_mean = masked_mean(
                            result.strength_used.get(name), gate
                        )
                        if strength_mean is not None:
                            self.additional_logs[f"slider/strength/{name}"] = (
                                strength_mean
                            )

                any_active = None
                for gate in trait_gates:
                    active = (
                        gate
                        if gate is not None
                        else torch.ones(
                            result.direction.shape[0],
                            dtype=torch.bool,
                            device=result.direction.device,
                        )
                    )
                    any_active = (
                        active if any_active is None else (any_active | active)
                    )
                self.additional_logs["slider/shift_norm_final"] = float(
                    result.final_norm.mean().item()
                )
                self.additional_logs["slider/shift_ratio_final"] = float(
                    (result.final_norm / neutral_norm).mean().item()
                )
                for key, values in (
                    ("slider/decorr_residual", result.residual_fraction),
                    ("slider/decorr_max_corr", result.max_corr),
                    ("slider/trait_overlap_max", result.overlap_max),
                    ("slider/decorr_converged", result.converged.float()),
                ):
                    value = masked_mean(values, any_active)
                    if value is not None:
                        self.additional_logs[key] = value
                self.additional_logs["slider/decorr_passes"] = float(
                    result.passes
                )
                self._record_decorrelation_calibration(
                    result,
                    [
                        spec.name or f"trait_{i}"
                        for i, spec in enumerate(trait_specs)
                    ],
                    trait_gates,
                    masked_mean,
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
        class_pred_positive = class_pred.detach()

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
        class_pred_negative = class_pred.detach()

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

        # How much of the requested shift the LoRA actually delivers. The target
        # difference between the +1 and -1 passes is 2 * guidance * direction,
        # using the decorrelated direction when traits are active.
        learned_norm = (
            (class_pred_positive - class_pred_negative)
            .flatten(1)
            .float()
            .norm(dim=1)
        )
        target_norm = (
            2.0 * guidance_scale * final_norm_for_shift
        ).clamp_min(1e-8)
        self.additional_logs['slider/learned_shift_ratio'] = float(
            (learned_norm / target_norm).mean().item()
        )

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
