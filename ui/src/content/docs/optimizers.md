---
title: Choosing an optimizer, and when the default is wrong
summary: AdamW8bit is the default for most LoRA runs. What each menu option changes, what it costs in VRAM, how each treats the Learning Rate, and a reference for the config-only values.
tags: [optimizer, training, vram, prodigy, adafactor, automagic]
order: 15
---

The Optimizer menu is one field with ten values and a lot of hidden differences. Most runs should stay on **AdamW8bit**. This page is about the cases where that is wrong, what each alternative costs, and how the Learning Rate field changes meaning when you switch.

If you only read one line: **AdamW8bit at `lr: 1e-4` is the right first run for almost every LoRA.** Change it when you have a specific reason, not because another name sounds more advanced.

## The short answer

| If you want | Pick | Why |
| --- | --- | --- |
| The default for a 24 GB LoRA | **AdamW8bit** | AdamW quality with about 2 bytes per parameter of state instead of 8 |
| The reference implementation, or you are not on CUDA | **AdamW** | fp32 moments, no bitsandbytes dependency |
| A full fine-tune | **Adafactor** | Factored state grows with rows + columns, not rows × columns |
| To stop tuning the learning rate | **Prodigy** or **Prodigy8Bit** | Estimates its own step size; leave Learning Rate at 1 |
| A long run where layers want different rates | **Automagic v3** or **v4** | One adaptive rate per parameter group, very little state |
| Compatibility with an old config | **Adam**, **Automagic v1/v2** | They work, but newer options are better |

## What the optimizer actually stores

The optimizer is not part of the model file. It keeps extra tensors next to each **trainable** parameter, updated once per optimizer step. On a LoRA that is a small number of parameters compared with the base model, which is why the differences here are usually a few hundred MB rather than tens of GB.

| Optimizer | State per trainable parameter | What it is |
| --- | --- | --- |
| `adamw` | 8.00 B | `exp_avg` + `exp_avg_sq`, fp32 |
| `adamw8bit` | 2.03 B | The same two moments, quantized to 8 bits plus a per-block scale |
| `adam` | 8.00 B | Same two moments, with L2 weight decay |
| `adafactor` | ~4 × (rows + cols) B per matrix | Factored second moment only; no first moment |
| `prodigy` | ~16 B | Four fp32 buffers: `s`, `p0`, `exp_avg`, `exp_avg_sq` |
| `prodigy8bit` | ~4 B | The same four buffers in 8 bits, plus scalars |
| `automagic3` / `automagic4` | ~1 B + small vectors | One sign bit per element per history slot, plus row/column second moments |
| `automagic` / `automagic2` | ~1 B + small vectors | Legacy layouts of the same idea |
| `lion` / `lion8bit` | 4 B / 1 B | One momentum buffer |

The AdamW → AdamW8bit saving is measured, not theoretical: **8.00 B → 2.03 B per parameter, a 3.94× reduction**, with the update math still in fp32 and the parameters themselves untouched. The full memory budget is in [Where the VRAM goes](/docs?a=vram).

## The menu options

### AdamW8bit (the default)

bitsandbytes AdamW. It stores the two moment buffers in 8 bits, keeps the parameters and the update math in their normal precision, and behaves like AdamW for every other purpose: gradient clipping, gradient accumulation, EMA, and the LR scheduler all work normally.

- **Pick it when** you are training a LoRA and want the default. On 24 GB it is the option that fits without giving up much.
- **Tradeoff** the quantized moments are an approximation. On LoRA the quality difference is generally negligible; the only way to be sure on your data is an A/B, which is cheap at these step counts.
- **Requirement** bitsandbytes is installed with the toolkit. It is a CUDA-oriented path; on CPU or Mac, prefer `adamw`.

### AdamW

The reference `torch.optim.AdamW`. Two fp32 moments per parameter, decoupled weight decay.

- **Pick it when** you have the VRAM headroom, want the implementation everything else is compared against, or are not training on CUDA.
- **Tradeoff** four times the optimizer state of AdamW8bit. That is the only meaningful difference for a LoRA.

### Adam

`torch.optim.Adam`, the non-decoupled version: weight decay is added to the gradient instead of applied to the weights.

- **Pick it when** an old config or a preset names it.
- **Tradeoff** same memory as AdamW, and for LoRA there is rarely a reason to prefer L2 decay over AdamW's decoupled decay. Keep it for compatibility, not as a first choice.

### Adafactor

Adafactor keeps no first moment and factors the second moment into a row vector and a column vector. For a matrix the state is proportional to `rows + cols` instead of `rows × cols`, which is what makes full fine-tunes possible on a single GPU.

- **Pick it when** you are fine-tuning the whole model rather than a LoRA. The example full fine-tune configs use it with `lr: 3e-5`.
- **Tradeoff** no momentum, and the factored second moment is an approximation. It can be less forgiving than AdamW on a small LoRA; if you try it, treat the learning rate as a new value to tune, not as a drop-in replacement.
- **Two details** the toolkit disables Adafactor's internal `relative_step`, `scale_parameter` and `warmup_init`, so the Learning Rate field is the real external rate and the scheduler works. The trainer also skips its own gradient clipping for Adafactor, because Adafactor has an internal `clip_threshold`.
- **Config-only extra** `do_paramiter_swapping: true` keeps only a fraction of the parameters active per step (see `paramiter_swapping_factor`). It is not in the form and is mainly a full-fine-tune memory tool.

### Prodigy and Prodigy8Bit

Prodigy estimates a global step size `d` from the gradient history, so you do not have to know a good learning rate in advance. The Learning Rate field is **a multiplier on that estimate, not the step size**.

- **Pick them when** the model or dataset is unfamiliar and you do not want to spend runs finding an LR, or when a preset recommends Prodigy.
- **Set Learning Rate to 1.** Any value below `0.1` is raised to `1.0` at startup (the log shows the rate it actually uses), so entering `1e-4` does not do what it does on AdamW.
- **Prodigy** is the upstream `prodigyopt` implementation. **Prodigy8Bit** is the local 8-bit variant, with roughly a quarter of Prodigy's state.
- **Tradeoff** more state than AdamW8bit, and the estimate needs some steps to settle. `d_coef` is the main tuning knob (default `1.0`; `0.5` and `2.0` are the usual alternatives).
- **Scheduler** a decay schedule multiplies the estimate, so `constant` (or a warmup) is the safe default.

### Automagic v1 and v2 (legacy)

The first two Automagic controllers. v1 keeps a per-element learning-rate mask in 8 bits; v2 keeps one rate per tensor and fuses the update into the backward pass. Both force a start LR above `1e-3` down to `1e-6`.

- **Pick them when** an old config names them.
- **Tradeoff** v2's controller has no upper fixed point: a parameter that is still descending keeps agreeing at any rate, so the LR can ratchet up on a long run. That is the specific problem v3 was written to fix. New runs should use v3 or v4.

### Automagic v3

One adaptive learning rate per parameter group. Each element records the sign of its update in a short history window (default 8 steps, 1 bit per element per step). The group votes: when the whole window agrees, the rate rises; when it perfectly alternates — the overshoot signature — the rate falls; everything in between is treated as noise. The rate moves multiplicatively, so a full up move and a full down move cancel exactly.

- **Pick it when** you want a long run where different layers would otherwise want different rates, and you want a small optimizer state without 8-bit quantization.
- **Learning Rate is a launch point**, not a target. A start above `1e-3` only prints a note; the controller walks it down.
- **State** about 1 byte per element at the default window, plus row/column second moments.
- **Fused by default.** The update runs inside the backward pass, which lowers peak VRAM but has two consequences: `Max Grad Norm` cannot see the gradients in time, and both `Gradient Accumulation` and `Accumulation Steps` update per micro-batch instead of once per accumulated step. If you rely on either, set `optimizer_params: {fused: false}`.
- **Tradeoff** no bias correction; the trust region clips the early updates instead. It is also marked experimental, so treat the controller as something to watch rather than a guarantee.

### Automagic v4

v3 plus sensitivity balancing. A single shared rate cannot fit tensors whose output sensitivity differs by orders of magnitude — a head reading a huge residual, or a modulation shared by every layer. v4 scales each element's update by `min(1, reference / sensitivity)`, so the sensitive tensors take a Newton-like step while the rest keep v3's normalized step.

- **Pick it when** v3 is unstable because one head or modulation is much more sensitive than the bulk of the LoRA.
- **Knobs** `sensitivity_quantile` (default `0.9`) and `step_target` (default `0.1`).
- **Tradeoff** same state and same fused/accumulation caveats as v3, and also experimental.

## What the Learning Rate means

This is the part that causes the most silent surprises. The same number in the same field means different things depending on the optimizer.

| Option | What `lr` is | Does the LR Scheduler do anything? |
| --- | --- | --- |
| `adam`, `adamw`, `adamw8bit` | The actual step size | Yes |
| `adafactor` | The actual step size (internal schedules are disabled) | Yes |
| `prodigy`, `prodigy8bit` | A multiplier on the estimated `d`; use `1.0`; values below `0.1` become `1.0` at startup | Yes, it multiplies `d` |
| `automagic`, `automagic2` | The starting rate; a value above `1e-3` is forced to `1e-6` | No |
| `automagic3`, `automagic4` | The starting rate; the controller owns it after that | No |
| `lion`, `lion8bit` | The actual step size, usually smaller than AdamW's | Yes |
| `adagrad` | The actual step size, often larger than AdamW's | Yes |
| `automagicEXPERIMENT` | The starting rate; the controller owns it | No |
| `adamconvrot` | The actual step size | Yes |

For Automagic, "no" is literal: the optimizer stores its adapted rate in its own state and reads it from there. The scheduler writes `param_groups`, which the optimizer only reads when it first creates its state, so a cosine schedule has no effect on the updates. Leave the scheduler at constant and let the controller do its job.

**Weight decay** is passed to every optimizer and is exposed in the form. AdamW, AdamW8bit and Prodigy use decoupled decay; `adam` adds L2 to the gradient; Adafactor applies its own L2 penalty. The default `1e-4` is a reasonable starting point for LoRA.

## Things that surprise people

### Fused Automagic and gradient accumulation

Automagic v3/v4 fuse the update into the backward pass by default. That means the parameters change as each micro-batch finishes, before the trainer's accumulation logic decides whether this is an optimizer step. With `Gradient Accumulation` above 1, or `Accumulation Steps` above 1, you get several updates per intended step instead of one accumulated update. Set `fused: false` in `optimizer_params`, or keep both accumulation fields at 1.

### Adafactor and gradient clipping

The trainer explicitly skips `clip_grad_norm_` for Adafactor. That is not a bug: Adafactor has its own `clip_threshold` on the update, and the two clipping schemes would fight. If you switch from AdamW to Adafactor, do not expect `Max Grad Norm` to protect the run.

### Switching optimizer on resume

`optimizer.pt` now records which optimizer class produced it. If you resume with a different optimizer, the state file is skipped, the log says why, and the new optimizer starts from fresh moments. Model weights and the step count still resume. That is the intended behavior: loading Adam moments into Lion, or fp32 moments into an 8-bit optimizer, would train on the wrong state. Changing the LoRA rank also drops the optimizer state.

### 8-bit is state, not weights

`adamw8bit` and `prodigy8bit` quantize the optimizer's moments, not the model or the LoRA. The parameters stay in their training dtype, the update math runs in fp32, and the file you ship is unchanged. The saving is in the state bucket, which is exactly the bucket that decides whether a 24 GB run fits.

### `adam8` is not Adam

In the config file, `adam8` and `adamw8` both construct the local 8-bit Adam with **decoupled** weight decay, so they behave like AdamW. `adam8bit` is the bitsandbytes Adam with L2 decay. The names are close enough to be worth checking before you copy a config.

## Full backend reference

This is the complete list of values the backend accepts. The ten marked **Yes** are in the job form; the rest are config-file only. Several need packages that are not installed by default, and the experimental ones can change without notice. Use them only when you have a reason to.

| Value | In menu | Implementation | Notes |
| --- | --- | --- | --- |
| `adamw8bit` | Yes | bitsandbytes `AdamW8bit` | Default; decoupled decay; ~2.03 B/param |
| `adamw` | Yes | `torch.optim.AdamW` | Reference; 8 B/param |
| `adam` | Yes | `torch.optim.Adam` | L2 decay; 8 B/param |
| `adafactor` | Yes | local `Adafactor` | Factored second moment; skips trainer clipping |
| `prodigyopt` | Yes | `prodigyopt.Prodigy` | Menu value; `prodigy` is also accepted; LR is a multiplier, set it to 1 |
| `prodigy8bit` | Yes | local `Prodigy8bit` | 8-bit moments plus `d` |
| `automagic` | Yes | v1 | Legacy; per-element rate mask |
| `automagic2` | Yes | v2 | Legacy; per-tensor rate |
| `automagic3` | Yes | v3 | Per-group adaptive rate; fused by default |
| `automagic4` | Yes | v4 | v3 plus sensitivity balancing |
| `adam8` | No | local `Adam8bit` | Decoupled decay; behaves like AdamW |
| `adamw8` | No | local `Adam8bit` | Same as `adam8` |
| `adam8bit` | No | bitsandbytes `Adam8bit` | L2 decay, not decoupled |
| `ademamix8bit` | No | bitsandbytes `AdEMAMix8bit` | Two EMA horizons; needs a recent bitsandbytes |
| `lion8bit` | No | bitsandbytes `Lion8bit` | One moment; sign-based; smaller LR |
| `lion` | No | `lion_pytorch.Lion` | Needs `pip install lion-pytorch` |
| `adagrad` | No | `torch.optim.Adagrad` | Accumulated squared grads; no momentum |
| `dadaptation` | No | `dadaptation.DAdaptAdam` | Needs `pip install dadaptation`; LR forced to 1 |
| `dadaptationlion` | No | `dadaptation.DAdaptLion` | Same LR rule |
| `dadaptationadam` | No | currently `DAdaptLion` | The branch maps it to Lion; prefer `dadaptation` |
| `automagicEXPERIMENT` | No | v3 controller + ConvRot int8 moments | No momentum; fused by default; experimental |
| `adamconvrot` | No | `AdamConvRot` | ConvRot n-bit moments; `qtype` picks the width |

Unknown values raise `ValueError: Unknown optimizer type …`. A few branches match by prefix: anything starting with `dadaptation` enters the D-Adaptation branch, `prodigy8bit` is checked before the general `prodigy` prefix, and anything ending in `8bit` goes to bitsandbytes.

### The 8-bit Adam family

- **`adam8` / `adamw8`** use the toolkit's local `Adam8bit` with `decouple=True`, so both are AdamW-style. They are the same optimizer under two names. The local implementation uses stochastic rounding when writing the quantized state back.
- **`adam8bit`** is bitsandbytes Adam, which applies weight decay as L2 rather than decoupled. **`adamw8bit`** is the decoupled one and the menu default.
- **`ademamix8bit`** is bitsandbytes AdEMAMix: two gradient EMAs with different horizons, intended for long runs where a single EMA horizon is too short. It needs a bitsandbytes version that ships it (the bundled one does).
- **`lion8bit`** is bitsandbytes Lion. Lion is sign-based and keeps one moment, so its state is half of Adam's; it usually wants a smaller learning rate than AdamW.

### DAdaptation

`dadaptation` is the predecessor of Prodigy. Like Prodigy, it estimates its own step size and expects the Learning Rate field to be `1`; any value below `0.1` is raised to `1.0`. The package is not installed by default, so the import fails until you `pip install dadaptation`.

`dadaptationlion` selects `DAdaptLion`. `dadaptationadam` is currently routed to `DAdaptLion` as well — if you want D-Adapt Adam, use `dadaptation`, and if you want Lion, use `dadaptationlion`.

### Lion and Adagrad

`lion` is the upstream `lion_pytorch` implementation, which is not in the requirements; without it the optimizer raises an install hint. Lion keeps one momentum buffer and takes a sign-based step, which is cheap in memory but usually needs a smaller LR than AdamW.

`adagrad` is `torch.optim.Adagrad`. It accumulates squared gradients for the whole run and has no momentum, so its state is 4 bytes per parameter but its behaviour on a diffusion LoRA is very different from AdamW. It is included for completeness rather than recommended.

### AutomagicEXPERIMENT

Automagic v3's controller with a **full per-element second moment** stored in ConvRot int8, instead of Adafactor's factored approximation. It has no momentum — `beta1` must be 0, because momentum breaks the sign-window overshoot detector. It is fused by default and marked experimental; the implementation says it was validated to settle where v3 settles.

### AdamConvRot

Adam or AdamW with both moments stored in ConvRot n-bit codes. `qtype` chooses the width: `convrot8` (the default, 2.03 B/element), `convrotint4` (1.03 B/element), or `convrotint2` (0.53 B/element). `adamw: true` is the default; `fused: false` is the default. On CUDA it uses a fused Triton kernel; other devices fall back to the same algorithm in torch. It is an experimental memory optimization, not a general-purpose default.

### Passing extra options

`optimizer_params` is passed straight to the optimizer constructor, which is how you reach the knobs the form does not show. `lr` is passed separately, so keep it out of `optimizer_params`.

```yaml
train:
  optimizer: automagic3
  lr: 1e-6
  optimizer_params:
    fused: false
    polarity_history: 8
```

```yaml
train:
  optimizer: adamconvrot
  optimizer_params:
    qtype: convrotint4
    fused: true
```

```yaml
train:
  optimizer: prodigy
  lr: 1.0
  optimizer_params:
    d_coef: 0.5
```

## Recipes

### 24 GB LoRA

AdamW8bit, `lr: 1e-4`, `weight_decay: 1e-4`, constant schedule, EMA on. This is the default for a reason: it fits, it is stable, and the state saving is the one that matters at this size.

### Full fine-tune

Adafactor, `lr: 3e-5`, constant or cosine. Do not rely on `Max Grad Norm` — the trainer skips it for Adafactor. If VRAM is still tight, look at `do_paramiter_swapping` before dropping the model to a smaller precision.

### Unfamiliar model or dataset

Prodigy8Bit, `lr: 1.0`, constant. Let `d` settle for a few hundred steps before judging the previews. If it is unstable, lower `d_coef` or move to the fp32 Prodigy for a run.

### Long run with uneven layers

Automagic v3 first. If a head or modulation is clearly overshooting while the rest is stable, try v4. Keep both accumulation fields at 1, or set `fused: false`; start at `lr: 1e-6` and leave the scheduler on constant.

## FAQ

### Which optimizer should I use for a LoRA?

AdamW8bit. It is the default, it uses about a quarter of AdamW's optimizer state, and the quality difference on LoRA is generally negligible.

### Does 8-bit hurt quality?

The moments are quantized, not the weights, and the update math still runs in fp32. The measured state is 3.94× smaller. On LoRA the quality trade is generally negligible, but an A/B on your own data is the only definitive answer.

### Why is my learning rate ignored?

Two common reasons: Prodigy treats `lr` as a multiplier and raises anything below `0.1` to `1.0`; Automagic owns its rate after construction, so the LR Scheduler has no effect. See the table above under "What the Learning Rate means".

### Can I switch optimizer on resume?

Yes. The old `optimizer.pt` is skipped with a log line, the new optimizer starts with fresh moments, and the model weights and step count continue. Do not expect the moments to carry across a switch.

### What about full fine-tunes?

Adafactor is the usual choice because its state grows with rows + columns instead of rows × columns. The example full fine-tune configs use it.

### Is Automagic compatible with gradient accumulation?

Only with `fused: false`. In the default fused mode it updates during the backward pass, so both `Gradient Accumulation` and `Accumulation Steps` become multiple updates per step.

### Is Automagic v3/v4 experimental?

Yes. Both are marked experimental in the source. They are usable, but watch the previews and keep a known-good AdamW8bit run to compare against.

### Does the optimizer change the LoRA file?

No. It changes the training trajectory and the optimizer state that is saved next to the checkpoint, not the format of the LoRA you ship.
