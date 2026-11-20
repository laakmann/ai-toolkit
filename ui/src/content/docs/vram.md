---
title: Where the VRAM goes, and what Low VRAM really does
summary: Every memory switch targets one of five buckets. What AdamW8bit saves over AdamW, why EMA is a full extra copy, and the difference between the Low VRAM load flag and layer offloading's per-step streaming.
tags: [vram, memory, optimizer, offloading, low-vram, ema]
order: 30
---

When a run OOMs, the useful question is which bucket overflowed. The total is roughly:

```
weights + gradients + optimizer state + EMA + activations + parked components
```

Each switch targets exactly one of those, and two of the most misunderstood ones — `AdamW8Bit`
and `Low VRAM` — are not interchangeable: the first shrinks a bucket that grows with the
*trainable* parameter count, the second mostly changes where the model is *loaded*.

## The buckets

**Weights.** The base model sits at its load dtype (`bf16`/`fp16`, or smaller if quantized).
Trainable weights follow the training code, not the load dtype: LoRA layers are forced to
`float32` (`BaseSDTrainProcess.py`, `network.force_to(..., dtype=torch.float32)`), so a LoRA
costs 4 bytes per parameter even when the base model is bf16.

**Gradients.** One tensor per trainable parameter, in that parameter's dtype. LoRA gradients
are therefore also fp32.

**Optimizer state.** The big variable. Adam keeps two moment buffers per parameter; the
optimizer decides their precision (next section).

**EMA.** With `ema_config.use_ema`, a shadow copy of every trainable parameter is kept for the
whole run. Sampling and saving need one *temporary* additional copy while the averaged weights
are swapped in; it is released when the live weights are restored. See the EMA article.

**Activations.** The largest and most variable bucket: resolution × batch × model depth, plus
whatever the loss adds. Gradient checkpointing trades recompute for memory here, and only here.
Gradient accumulation does **not** multiply this: micro-batches run one after another, so peak
activation memory is one micro-batch. Accumulation holds N batches in host RAM, not VRAM.

**Parked components.** A text encoder or VAE that is not needed during the training step can
live on CPU. Whether it does is decided by the device-state preset, not by `low_vram` (see
below).

## Optimizer state: 4× is real

Measured from the two implementations on LoRA-shaped tensors:

| optimizer | state per parameter | notes |
| --- | --- | --- |
| `torch.optim.AdamW` | **8.00 B** | `exp_avg` + `exp_avg_sq`, fp32 |
| `bitsandbytes.optim.AdamW8bit` | **2.03 B** | `state1`/`state2` uint8, plus a 4 B absmax per 256-element block |

That is **3.94× smaller**, or about 6 bytes saved per trainable parameter. The bnb update math
still runs in fp32, and the parameters themselves are untouched — only the moments are stored
quantized. Parameters smaller than `min_8bit_size` (4096 elements) keep fp32 state even in the
8-bit optimizer, which rarely matters for LoRA matrices.

You can read the saving straight off the file you ship. A LoRA checkpoint is bf16, so a file of
`S` bytes is `S / 2` parameters:

```
AdamW state      ≈ 4 × S
AdamW8bit state  ≈ 1 × S
```

so 8-bit frees about `3 × S` — roughly 3.4 GB for a 1.1 GB rank-128 LoRA.

When is unquantized worth it? For LoRA, the quality difference is inside run-to-run variance:
the moments are already noisy estimates, and the update divides one by the square root of the
other, which cancels much of the correlated quantization error. torch AdamW is also usually as
fast or faster per step, since bnb's kernel quantizes and dequantizes both moments every step,
but the optimizer is a small slice of LoRA step time either way. The real reasons to prefer
unquantized are portability and simplicity: plain, version-stable state, and it works on
MPS/CPU where bitsandbytes' kernels do not. Use 8-bit when the state is what is keeping you
from fitting; use fp32 AdamW when you have the headroom and want the least machinery. The other
optimizer families and their tradeoffs are in [Choosing an optimizer](/docs?a=optimizers).

## A worked example: rank-128 LoRA on a 12B transformer

Approximate, for an all-linear rank-128 LoRA (~0.55–0.6B parameters) on a Flux-sized
transformer:

| bucket | size |
| --- | --- |
| LoRA weights (fp32) | 2.3 GB |
| gradients (fp32) | 2.3 GB |
| AdamW state | 4.5 GB |
| AdamW8bit state | 1.2 GB |
| EMA shadow (fp32) | 2.3 GB |
| **trainable subtotal, AdamW + EMA** | **~11.4 GB** |
| **trainable subtotal, AdamW8bit + EMA** | **~8.1 GB** |

Add the base model, activations, and any parked components on top. Three observations follow:
rank is linear in all four trainable buckets (halving rank halves the whole subtotal), the
optimizer choice is worth more than 3 GB, and EMA is a full copy of the weights, not a rounding
error. During a preview or save there is briefly one more copy of the trainable set for the
swap.

## Low VRAM is a load-time flag

`model.low_vram` changes how the model is *placed while loading and quantizing*; it does not
unload anything during training.

- On the older diffusers-style loaders the transformer stays on CPU while it is quantized —
  slower, but it avoids a second full model on the GPU alongside the copy being quantized.
- On the v2 loaders the transformer and text encoder are loaded on CPU
  (`component_load_kwargs`), and quantized blocks round-trip to CPU instead of staying resident
  (`quantize.py`, `keep_on_device=False`).
- Reference/assistant LoRAs are fused block-by-block instead of all at once, which avoids the
  transient merge copy.
- With text-embedding caching it parks the encoder before `accelerator.prepare`.

After startup, placement comes from the device-state preset. For a LoRA run that means: the
transformer on the GPU, the VAE on CPU **only if latents are cached**, and the text encoder on
the GPU **unless `unload_text_encoder` is set or text embeddings are being cached**. That last
point surprises people: turning on Low VRAM does not by itself keep T5/CLIP off the GPU while
training.

The only per-step cost `low_vram` adds is a `torch.cuda.empty_cache()` between accumulation
micro-batches (`SDTrainer.py`), which trades a little allocator churn for fragmentation
headroom.

## Layer offloading is the per-step swap

`model.layer_offloading` (and `network.layer_offloading`) is the switch that actually moves
weights during training. Managed Linear/Conv weights are pinned in host RAM and streamed to the
GPU inside a custom autograd function:

- forward stages the weight, runs the matmul, releases the slot;
- backward stages the weight again to compute the input gradient;
- a ring of `AI_TOOLKIT_OFFLOAD_DEPTH` slots (default 4) lets transfers overlap with compute;
- gradients for trained offloaded layers are staged back to CPU asynchronously and joined before
  clipping and the optimizer step.

So the cost is per managed layer per micro-batch, twice. It scales with the bytes offloaded: a
12B bf16 transformer is roughly 24 GB crossing PCIe per forward+backward, which is bandwidth
bound no matter how well it overlaps. `layer_offloading_transformer_percent` and
`layer_offloading_text_encoder_percent` keep a fraction of modules resident — the further from
100%, the faster and the more VRAM.

VRAM saved is the offloaded weight bytes minus the ring buffers (about four of the largest
layer) minus whatever fraction stays resident. Layers already quantized stream their quantized
buffers, not a dequantized weight, which is why quantization and offloading combine well.

## When things actually reload

| moment | frequency | what moves |
| --- | --- | --- |
| startup | once | load, quantize, fuse, place the transformer |
| training step | every step | nothing, unless layer offloading is on |
| preview sample | `sample_every`, default 100 | VAE, transformer, text encoder and adapter move to GPU; pipeline is dropped and the training placement is restored afterwards |
| checkpoint save | `save_every` | no model move; weights and the EMA swap only |
| validation | `validate_every_n_steps` | no model move; uses cached latents and embeddings |

That is why a run can train happily for thousands of steps and then OOM on a preview: the
sample path is the one moment the text encoder and VAE are guaranteed to be resident at the
same time as the training weights.

## Levers, in the order that usually helps

1. **Rank.** Linear in weights, gradients, optimizer state and EMA. Halving rank halves all
   four.
2. **Optimizer.** AdamW8bit removes about three quarters of the optimizer bucket — roughly
   3 GB at rank 128.
3. **EMA.** One more full copy of the trainable set. Worth it for the artifact; know what it
   costs.
4. **Base-model quantization.** Shrinks the weight bucket, which is usually the largest single
   item for a 12B model.
5. **Cache latents and unload the text encoder.** Keeps the VAE and encoder off the GPU between
   previews. Costs a reload at each preview.
6. **Gradient checkpointing.** Trades compute for activation memory; no effect on the other
   buckets.
7. **Layer offloading.** Biggest VRAM win, biggest throughput cost. Reach for it after the
   free/cheap levers.
8. **Resolution and batch.** Activations only, but they dominate once the weights fit.
9. **Preview settings.** Smaller sample resolution and a longer `sample_every` reduce the
   frequency and size of the peak where everything is resident at once.
