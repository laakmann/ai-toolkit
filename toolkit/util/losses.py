import torch
import torch.nn.functional as F


# Loss types a single dataset may select for itself. They share the property the
# per-dataset override depends on: the loss is computed elementwise from
# (pred, target), so it can be applied to any subset of a batch. A batch can mix
# datasets (pooled datasets, or buckets disabled), so anything that needs batch
# statistics or replaces the whole step is excluded.
PER_SAMPLE_LOSS_TYPES = ("mse", "mae", "pseudo_huber")

# Recognized loss types that cannot be chosen per dataset. Kept separate from
# unknown values so validation can say why instead of calling them typos.
BATCH_ONLY_LOSS_TYPES = ("wavelet", "band", "stepped", "mean_flow")


def group_batch_indices(keys):
    """Map each distinct key to the batch indices that use it.

    ``group_batch_indices(['mse', 'pseudo_huber', 'mse'])`` returns
    ``{'mse': [0, 2], 'pseudo_huber': [1]}``. Keys may be any hashable value,
    including the (loss_type, highpass_bands) tuple the trainer dispatches on.
    Insertion order is first-seen, so a uniform batch yields exactly one group
    and can take the plain code path.
    """
    groups = {}
    for index, key in enumerate(keys):
        groups.setdefault(key, []).append(index)
    return groups


def assemble_per_sample_loss(specs, pred, target, timesteps, compute):
    """Build one per-sample loss tensor from per-sample (loss_type, bands) specs.

    ``specs[i]`` is what sample ``i`` trains with. ``compute(loss_type,
    pred_slice, target_slice, timesteps_slice)`` returns the elementwise residual
    loss for that subset, which is why only metrics that read nothing but
    (pred, target, t) can be mixed this way.

    A spec with ``bands > 0`` uses the high-pass metric instead of ``compute``,
    since that override replaces the metric for the samples that ask for it.
    Returns ``(loss, max_bands_used)``; the caller keeps the log channel.
    """
    loss = None
    bands_used = 0
    for (loss_type, highpass_bands), indices in group_batch_indices(specs).items():
        if loss_type not in PER_SAMPLE_LOSS_TYPES:
            # validation rejects this at job start; belt and braces for a config
            # that reached here some other way
            raise ValueError(
                f"Cannot mix loss_type={loss_type!r} per dataset: it is not "
                "computed elementwise from (pred, target). Allowed per dataset: "
                f"{', '.join(PER_SAMPLE_LOSS_TYPES)}."
            )
        pred_slice = pred[indices]
        target_slice = target[indices]
        if highpass_bands > 0:
            term = highpass_residual_loss(pred_slice, target_slice, highpass_bands)
            bands_used = max(bands_used, highpass_bands)
        else:
            term = compute(loss_type, pred_slice, target_slice, timesteps[indices])
        if loss is None:
            # allocate from the full residual, not from this group's slice: term
            # has the group's batch dimension, which is usually smaller
            loss = torch.empty_like(pred, dtype=term.dtype, device=term.device)
        loss[indices] = term

    if loss is None:
        raise ValueError("assemble_per_sample_loss received an empty batch")
    return loss, bands_used



_dwt = None


def _get_wavelet_loss(device, dtype):
    global _dwt
    if _dwt is not None:
        return _dwt

    # init wavelets
    from pytorch_wavelets import DWTForward

    # wave='db1'  wave='haar'
    dwt = DWTForward(J=1, mode="zero", wave="haar").to(device=device, dtype=dtype)
    _dwt = dwt
    return dwt


def wavelet_loss(model_pred, latents, noise):
    model_pred = model_pred.float()
    latents = latents.float()
    noise = noise.float()
    dwt = _get_wavelet_loss(model_pred.device, model_pred.dtype)
    with torch.no_grad():
        model_input_xll, model_input_xh = dwt(latents)
        model_input_xlh, model_input_xhl, model_input_xhh = torch.unbind(
            model_input_xh[0], dim=2
        )
        model_input = torch.cat(
            [model_input_xll, model_input_xlh, model_input_xhl, model_input_xhh], dim=1
        )

    # reverse the noise to get the model prediction of the pure latents
    model_pred = noise - model_pred

    model_pred_xll, model_pred_xh = dwt(model_pred)
    model_pred_xlh, model_pred_xhl, model_pred_xhh = torch.unbind(
        model_pred_xh[0], dim=2
    )
    model_pred = torch.cat(
        [model_pred_xll, model_pred_xlh, model_pred_xhl, model_pred_xhh], dim=1
    )

    return torch.nn.functional.mse_loss(model_pred, model_input, reduction="none")


def stepped_loss(model_pred, latents, noise, noisy_latents, timesteps, scheduler):
    # this steps the on a 20 step timescale from the current step (50 idx steps ahead)
    # and then reconstructs the original image at that timestep. This should lessen the error
    # possible in high noise timesteps and make the flow smoother.
    bs = model_pred.shape[0]

    noise_pred_chunks = torch.chunk(model_pred, bs)
    timestep_chunks = torch.chunk(timesteps, bs)
    noisy_latent_chunks = torch.chunk(noisy_latents, bs)
    noise_chunks = torch.chunk(noise, bs)

    x0_pred_chunks = []

    for idx in range(bs):
        model_output = noise_pred_chunks[idx]  # predicted noise (same shape as latent)
        timestep = timestep_chunks[idx]  # scalar tensor per sample (e.g., [t])
        sample = noisy_latent_chunks[idx].to(torch.float32)
        noise_i = noise_chunks[idx].to(sample.dtype).to(sample.device)

        # Initialize scheduler step index for this sample
        scheduler._step_index = None
        scheduler._init_step_index(timestep)

        # ---- Step +50 indices (or to the end) in sigma-space ----
        sigma = scheduler.sigmas[scheduler.step_index]
        target_idx = min(scheduler.step_index + 50, len(scheduler.sigmas) - 1)
        sigma_next = scheduler.sigmas[target_idx]

        # One-step update along the model-predicted direction
        stepped = sample + (sigma_next - sigma) * model_output

        # ---- Inverse-Gaussian recovery at the target timestep ----
        t_01 = (
            (scheduler.sigmas[target_idx]).to(stepped.device).to(stepped.dtype)
        )
        original_samples = (stepped - t_01 * noise_i) / (1.0 - t_01)
        x0_pred_chunks.append(original_samples)

    predicted_images = torch.cat(x0_pred_chunks, dim=0)

    return torch.nn.functional.mse_loss(
        predicted_images.float(),
        latents.float().to(device=predicted_images.device),
        reduction="none",
    )


def _band_lows(x: torch.Tensor, levels: int) -> list:
    """Gaussian-pyramid low-passes of (N, C, H, W) at the input size: lows[0] = x, lows[k] = x
    averaged over 2^k x 2^k cells and bilinearly resampled back."""
    lows = [x]
    cur = x
    for _ in range(levels):
        cur = F.avg_pool2d(cur, 2, ceil_mode=True)
        lows.append(F.interpolate(cur, size=x.shape[-2:], mode="bilinear", align_corners=False))
    return lows


def _bands(x: torch.Tensor, levels: int) -> list:
    """Laplacian bands at the input size, fine to coarse; they sum back to x."""
    lows = _band_lows(x, levels)
    return [lows[k] - lows[k + 1] for k in range(levels)] + [lows[levels]]


def _flatten_frames(x: torch.Tensor) -> torch.Tensor:
    """(N, C, H, W) stays as-is; (N, C, T, H, W) becomes (N*T, C, H, W)."""
    if x.dim() == 5:
        return x.float().transpose(1, 2).flatten(0, 1)
    return x.float()


def highpass_residual_loss(pred, target, bands: int = 1):
    """MSE on the finest ``bands`` Laplacian bands of the residual.

    Low-passing the residual ``bands`` times and subtracting that leaves only
    detail finer than 2**bands cells. Coarse structure (layout, identity,
    large shapes) contributes no gradient, so this trains texture and edges
    without reinforcing content. The filter is linear, so it works on x0,
    velocity or epsilon residuals alike; they differ by a per-sample scalar.

    ``bands <= 0`` or a non-image tensor falls back to plain MSE. Returns an
    elementwise loss shaped like ``pred``.
    """
    if pred.shape != target.shape:
        raise ValueError(
            f"highpass_residual_loss shape mismatch: {tuple(pred.shape)} vs {tuple(target.shape)}"
        )
    bands = int(bands)
    if bands <= 0 or pred.dim() not in (4, 5):
        return F.mse_loss(pred.float(), target.float(), reduction="none")

    shape = pred.shape
    residual = _flatten_frames(pred - target)
    lows = _band_lows(residual, bands)
    loss = (residual - lows[-1]).pow(2)
    if pred.dim() == 5:
        loss = loss.view(shape[0], shape[2], shape[1], *shape[-2:]).transpose(1, 2)
    return loss


def pseudo_huber_delta(delta: float, sigma=None, sigma_scale: float = 0.0):
    """Per-sample pseudo-Huber delta, optionally scaled by the noise level.

    ``sigma`` is a noise fraction in [0, 1] per sample (0 = clean, 1 = pure
    noise). With ``sigma_scale > 0`` the delta becomes
    ``delta * (1 + sigma_scale * sigma)``: small at low noise, where the only
    residual left is unlearnable grain, and large at high noise, where the
    residual is real structure that should be pushed like MSE. ``sigma_scale``
    of 0 leaves the delta fixed.
    """
    delta = float(delta)
    if sigma is None or sigma_scale <= 0.0:
        return delta
    return delta * (1.0 + float(sigma_scale) * sigma)


def pseudo_huber_residual_loss(pred, target, delta: float = 0.01, sigma=None, sigma_scale: float = 0.0):
    """Pseudo-Huber on the residual, elementwise.

    ``delta`` is the residual magnitude at which the loss stops being quadratic
    (MSE-like, strong gradient for real detail) and becomes linear (MAE-like, so
    an unlearnable grain/compression tail cannot steer the step). A large delta
    approaches MSE; a tiny one approaches MAE.

    ``sigma`` / ``sigma_scale`` apply the per-sample delta from
    :func:`pseudo_huber_delta`. The scalar ``delta`` is subtracted rather than
    the per-sample value so the logged loss stays comparable between samples;
    that term carries no gradient either way.
    """
    if pred.shape != target.shape:
        raise ValueError(
            f"pseudo_huber_residual_loss shape mismatch: {tuple(pred.shape)} vs {tuple(target.shape)}"
        )
    diff = pred.float() - target.float()
    base = float(delta)
    scaled = pseudo_huber_delta(base, sigma=sigma, sigma_scale=sigma_scale)
    if isinstance(scaled, float):
        d_sq = scaled * scaled
    else:
        d = scaled.to(device=diff.device, dtype=diff.dtype).flatten()
        if d.numel() != diff.shape[0]:
            raise ValueError(
                f"pseudo_huber_residual_loss expected {diff.shape[0]} sigmas, got {d.numel()}"
            )
        d_sq = d.view(-1, *([1] * (diff.dim() - 1))).pow(2)
    return torch.sqrt(diff.pow(2) + d_sq) - base


def band_loss(pred, target, latents, noise, timesteps, is_flow_matching, scheduler, levels: int = 3):
    """MSE on a per-sample frequency-filtered residual: each Laplacian band of the residual is
    weighted by how recoverable that band is at the sample's noise level, snr_k / (1 + snr_k) with
    snr_k = snr(t) * band power of the clean latents / band power of the noise (both measured on
    the batch). At t -> 0 every weight is 1 and this is the plain MSE; at high t the bands the
    noise has buried drop out instead of adding gradient noise. The filter is linear, so it
    applies to pred / target as they are (x0, velocity or epsilon residuals differ only by a
    scalar in t). Returns an elementwise loss, pred's shape."""
    pred, target = pred.float(), target.float()
    shape = pred.shape
    if pred.dim() not in (4, 5):
        return F.mse_loss(pred, target, reduction="none")
    n = shape[0]
    # video: bands over (H, W) of every frame
    flat = _flatten_frames
    with torch.no_grad():
        clean_b = _bands(flat(latents.to(pred.device)), levels)
        noise_b = _bands(flat(noise.to(pred.device)), levels)
        # band power over the whole batch: a prior-level quantity, not per image
        p_clean = torch.stack([b.pow(2).mean() for b in clean_b])
        p_noise = torch.stack([b.pow(2).mean() for b in noise_b]).clamp_min(1e-12)
        ts = timesteps.to(pred.device).float().flatten()
        if is_flow_matching:
            t = (ts / 1000.0).clamp(1e-4, 1 - 1e-4)
            snr = ((1 - t) / t) ** 2
        else:
            ac = scheduler.alphas_cumprod.to(pred.device, torch.float32)[ts.long().clamp(0, scheduler.alphas_cumprod.shape[0] - 1)]
            snr = ac / (1 - ac).clamp_min(1e-8)
        s = snr.view(n, 1) * (p_clean / p_noise).view(1, -1)  # (N, levels + 1)
        w = s / (1 + s)
        if pred.dim() == 5:
            w = w.repeat_interleave(shape[2], dim=0)  # per frame row
        w = w.t().reshape(levels + 1, -1, 1, 1, 1)
    pb, tb = _bands(flat(pred), levels), _bands(flat(target), levels)
    filtered = sum(w[k] * (pb[k] - tb[k]) for k in range(levels + 1))
    loss = filtered.pow(2)
    if pred.dim() == 5:
        loss = loss.view(n, shape[2], shape[1], *shape[-2:]).transpose(1, 2)
    return loss


def augmentation_restoration_loss(x0_pred, clean_latents, sample_weights=None):
    """Weighted MSE between an x0 prediction and the clean (unaugmented) latents.

    This is deliberately a plain, bounded MSE. The target is a different image
    than the one the noisy input was built from, so the x0 -> velocity
    conversion (sigma^-2 weighting) used for source targets does not apply.

    `sample_weights` holds the per-sample effective weight (already combining
    the per-dataset override, the timestep window, and the clean-target mask).
    The result is scaled by those weights, so a dataset at 0.5 contributes
    more than one at 0.1, and items without a clean target contribute nothing.
    """
    diff = x0_pred.float() - clean_latents.float()
    per_sample = diff.pow(2).mean(dim=tuple(range(1, diff.dim())))
    if sample_weights is None:
        return per_sample.mean()
    weights = sample_weights.to(device=per_sample.device, dtype=per_sample.dtype)
    active = (weights > 0).to(dtype=per_sample.dtype).sum().clamp(min=1.0)
    return (per_sample * weights).sum() / active
