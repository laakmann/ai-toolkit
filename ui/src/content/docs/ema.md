---
title: EMA, and what ema_decay does to the file you ship
summary: The Exponential Moving Average keeps a second copy of the weights and saves that instead. What decay controls, why the averaged weights are usually better, and where it can surprise you.
tags: [ema, checkpoints, training]
order: 20
---

The EMA checkbox is one of the few training options whose effect you only see after the run, in the file you load. It is a small amount of code doing something with a clean mathematical description, so it is worth one page.

## What it is

While training, the toolkit keeps a **second copy of the trainable weights** (`toolkit/ema.py`). After every optimizer step, that copy is nudged toward the live weights:

```
shadow ← decay · shadow + (1 − decay) · live
```

Nothing reads the shadow while training. When a checkpoint is saved, the shadow is swapped into the weights, the file is written, and the live weights are swapped back (`BaseSDTrainProcess.py`, `save()`). Preview samples do the same swap, so **what you eyeball during training and what you ship are the same thing**. Validation is the exception: `val/loss` is computed on the live weights.

The option lives at `train.ema_config` in the job config:

```yaml
ema_config:
  use_ema: true
  ema_decay: 0.99
```

## Decay maps to the artifact

The whole parameter has three consequences, and they are all functions of the same number:

- the newest step contributes weight `1 − decay`, a step *k* back contributes `(1 − decay) · decay^k`;
- the effective window is about `1 / (1 − decay)` steps;
- independent per-step noise comes out with variance multiplied by `(1 − decay) / (1 + decay)`;
- under steady movement, the shadow trails the live weights by `decay / (1 − decay)` steps.

| `ema_decay` | window | noise variance | lag |
| --- | --- | --- | --- |
| 0.99 | ~100 steps | 1/199 | ~99 steps |
| 0.995 | ~200 steps | 1/399 | ~199 steps |
| 0.999 | ~1000 steps | 1/1999 | ~999 steps |

So the artifact is not "the model at this step". It is **a weighted average of the recent path**, sitting roughly `lag` steps behind the live weights. That is the entire trade: more decay buys cleaner weights and pays for them with staleness.

## Doing the arithmetic

Everything above is one division. For a run of `steps` optimizer steps over a training stream of `sum(items × repeats)` samples:

```
window (steps)  = 1 / (1 - decay)
lag (steps)     = decay / (1 - decay)          ≈ window
noise variance  = (1 - decay) / (1 + decay)
images          = window × batch_size × gradient_accumulation
steps/epoch     = sum(items × repeats) / (batch_size × gradient_accumulation)   ×2 when a reg dataset is set
```

The decay that puts the window at 1% of the run is `1 - 1 / (0.01 × steps)`, which is worth remembering as a table because it is the whole recommendation:

| steps | decay for a 1% window |
| --- | --- |
| 1,000 | 0.9 |
| 5,000 | 0.98 |
| 10,000 | 0.99 |
| 40,000 | 0.998 |
| 100,000 | 0.999 |

The job form prints these numbers under the decay field — window in steps, share of the run, images covered, and share of an epoch — and warns when the window passes 2% of the run. Treat the epoch figure as approximate: a reg dataset means only every other step draws from training (so an epoch takes twice the steps), fractional repeats draw with replacement, bucket padding adds a few per cent of batches, and per-dataset batch sizes only exist when pooling is off.

The 1–2% band is a **lag budget**, not a law. It matters most mid-run at full learning rate, where every step of lag is real progress. Near the end of a cosine schedule the live weights have almost stopped moving, so a long window costs nearly nothing there and still removes the end-of-run jitter.

## First principles: a low-pass filter

### Noise goes down

With a fixed learning rate, gradient descent never settles. It random-walks inside a small region around the minimum, and the iterate you stop on is one arbitrary member of that region. Averaging the last N iterates lands you near its centre instead of on a random edge. That is the classical reason averaging helps (Polyak and Ruppert both described it), and it is why EMA tends to produce calmer, less grainy results at the same step count.

LoRA makes it more valuable than in a full fine-tune: the trainable delta is a small, low-rank addition on top of a frozen model, so the same *absolute* noise is a much larger *relative* perturbation of the weights that actually carry the concept. Averaging is how you keep a large learning rate — and therefore fast movement — without shipping the jitter that comes with it.

### Lag goes up

Nothing is free. Every step of averaging is a step of delay, and every step of delay is progress you are not shipping. At `0.99` on a 10,000-step run the artifact is about 100 steps (1%) old, which is nothing. At `0.999` it is about 1,000 steps (10%) old, which is a visible amount of learning thrown away and a common reason people conclude "EMA made it worse".

A usable rule: **keep the window at or below 1–2% of total steps.** For 5k–20k steps that means `0.99`. Reach for `0.995` when the run is 40k+ steps, and `0.999` only for 100k+.

## Three things that surprise people

**1. There is no bias correction, so early checkpoints in a fresh run are weak.** The shadow starts at the initial weights — for LoRA, zero — and is never corrected for that (unlike Adam's bias correction). Early artifacts are therefore damped by roughly `1 − decay^t`:

| `ema_decay` | step 100 | step 300 | step 1000 |
| --- | --- | --- | --- |
| 0.99 | 63% | 95% | ~100% |
| 0.999 | 10% | 26% | 63% |

If a preview at step 100–300 looks like nothing is happening, this is usually why, not slow learning.

**2. Decay counts optimizer steps, not images.** EMA is updated once per optimizer step, after `optimizer.step()`. With `gradient_accumulation: 6` and `batch_size: 2`, a `0.99` window covers about 1,200 images, not 200. Changing accumulation changes the wall-clock meaning of a given decay.

**3. The checkpoint is the average, not the live weights.** `save()` swaps the shadow into the parameters, writes the file, then swaps the live weights back — so the artifact *is* the moving average. Resuming loads that file before `setup_ema()` runs, which re-creates the shadow from it, so the average carries across a restart instead of restarting. What does not survive is the live, un-averaged state: training continues from the averaged point, which is the point you wanted anyway.

## The extra knobs

Both are off by default and rarely needed.

- `use_feedback` pulls the *live* weights toward the shadow on every update, which is a weak restoring force that damps oscillation. Keep `feedback_rate` well below `1 − decay`, or the feedback dominates the optimizer.
- `param_multiplier` multiplies the live weights on every update, which behaves like weight decay for parameters that have no bias term. `1.0` disables it.

## Stopping and resuming

A restart is cheaper than it looks, and none of the cost is the EMA lag:

- `optimizer.pt` next to the checkpoint is restored, and the step number comes from the file's metadata, so Adam's moments and the LR schedule continue where they left off instead of warming up again.
- The average is what was saved, so it carries over — see gotcha 3 above.
- Stopping is not a save. Everything after the last periodic checkpoint is discarded (up to `save_every` steps if you stop mid-interval), which is the real cost of an interruption.
- Adam's moments were computed at the live point while the parameters now sit at the averaged one. That mismatch is noise-scale: a one-step transient, not steps you need to re-train.
- The exception is changing the LoRA rank on resume: that drops `optimizer.pt` and does restart Adam cold.

## Picking a value

1. Leave `use_ema` on. The cost is one extra copy of the trainable weights in their training dtype — for a LoRA that is `float32`, so about twice the size of the bf16 file you ship — and one elementwise update per step. A preview or save also needs a temporary second copy while the averaged weights are swapped in. See [Where the VRAM goes](/docs?a=vram) for the sizes.
2. Set `ema_decay` so the window is ~1% of your step count: `0.99` for 10k steps, `0.995` for 40k.
3. Do not raise decay to "make it smoother". If results are grainy, the EMA window is rarely the cause at 0.99 — loss shape, learning rate and data are.
4. Evaluate the saved file, not the live progress bar. Sampling already uses the EMA, so previews are a fair preview.
5. If you are unsure, compare artifacts from the same run: keep a copy without EMA (`use_ema: false`) for a few hundred steps, or branch from a checkpoint.
