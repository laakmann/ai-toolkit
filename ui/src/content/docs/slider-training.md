---
title: How slider training learns, and how to keep it surgical
summary: The text prompts define the direction; the images define where it is applied. What that means for dataset design, anchors, correlated-trait decorrelation, Blank Prompt Preservation, cropping, and timestep bias.
tags: [slider, training, dataset]
order: 30
---

A slider LoRA is a directional knob: positive multipliers push a concept one way, negative the other, and zero leaves the base model alone. The training objective is comparative rather than reconstructive, which changes what the dataset is for.

## One step

The Concept Slider (`extensions_built_in/concept_slider/ConceptSliderTrainer.py`) does this each step:

1. Take a dataset image, VAE-encode it, pick a random timestep, and noise it.
2. With the LoRA disabled, run the frozen model on those noisy latents for `positive`, `target_class`, `negative`, and any correlated-trait prompt pairs.
3. Build the target: `neutral + guidance_strength * (positive − negative)`, with correlated-trait components removed or pushed, then rescaled to the neutral prediction's mean and std.
4. Run the LoRA at multiplier `+1` and `−1`, and regress each prediction onto the matching target.
5. If an anchor is set, also regress the anchor prompt's prediction onto the frozen model's anchor prediction.

The image never supplies the direction. It supplies a **practice point**: a latent where the text-defined direction must be reproduced.

## Direction vs. domain

Because the direction comes from the tokens, the dataset's job is **domain coverage**, not "show me both sides of the slider". For a prompt-based slider you do not need big-ear and small-ear images; you need images from the contexts where the slider will be used.

That also means a narrow or confounded dataset does not change *what* the direction is, but it does change *where the slider is valid*. If every image shares a look, the LoRA only has to be correct in that look. At inference elsewhere the effect can weaken or drag the look along.

Practical goals:

- Cover the shot types, angles, and resolutions you will render at.
- Vary the things you do **not** want to move (identity, outfit, background, lighting, pose, expression) so the slider cannot bind to them.
- Do not let the trait co-vary with the domain. If the only full-body images are also the only ones with one look, you have trained a look slider.
- A small, diverse, unconfounded set beats a large, correlated one. `num_repeats: 1` is usually right; repetition buys convergence, not coverage.

## Anchors

`slider.anchor_class` adds an MSE term between the LoRA's prediction for that prompt and the frozen model's prediction, scaled by `slider.anchor_strength`.

- Blank (`''`, the UI default) preserves the unconditional prompt. That is effectively Blank Prompt Preservation.
- A specific prompt holds that concept steady, for example a character trigger or an attribute you do not want changed.
- It is blunt and it slows convergence; it will partially oppose the intended change. `anchor_strength` 0.1–0.3 is a better starting range than 1.0.
- Set `anchor_class: null` in YAML to disable it entirely.

## Correlated traits

If a trait is phenotypically coupled to the one you are sliding, the base model's direction contains both. `slider.correlated_traits` adds a prompt pair per coupled trait and removes its component from the slider direction before the target is built:

```yaml
slider:
  correlated_traits:
    - name: eyebrows
      positive: person with raised eyebrows
      negative: person with lowered eyebrows
      mode: hold
      strength: 1.0
```

At each step the trainer computes `d_trait = F(positive) − F(negative)` with the LoRA disabled, then:

```
u = d_trait / ||d_trait||
d_slider = d_slider − strength * (d_slider · u) * u
```

`mode: hold` does the subtraction; `mode: push` adds `strength * ||d_slider|| * u` instead. `strength: 1` removes the coupled component, `0.5` removes half, greater than 1 over-removes and pushes the trait the other way, and a negative value amplifies it.

### Order and overlap

The one-pass loop applies traits in list order, each projected out of the **already-corrected** direction. If the trait directions are not orthogonal — which is the case when the traits correlate with each other, not just with the slider — the result depends on which runs first. The trait applied last is removed most completely, and an earlier trait is re-contaminated by every later correction. For anti-correlated traits the later hold can even *restore* part of the earlier one.

`slider.decorrelation_mode` removes that problem:

- `auto` (default) uses `joint` when every trait is a full hold, and `iterative` otherwise.
- `joint` removes the whole span of trait directions in one solve, so order is irrelevant and positive or negative overlap is handled once.
- `iterative` repeats the correction until the targets settle, and sorts by measured coupling.
- `sequential` is the original one-pass loop in list order, for reproducing older runs.

With `auto` you do not need to order traits by hand. If you deliberately use `sequential`, put the most strongly coupled trait first. See [Decorrelation modes](/docs?a=decorrelation) for the diagnostics and the full comparison.

### Per-dataset traits

By default every trait is measured on every image. That is wrong for a mixed dataset, because the coupling is measured per sample from the frozen pass on that sample's latents: a trait that is not legible in an image (a wide frame where the trait is a few pixels, or a crop of a different trait) produces a direction dominated by pose and background, and `hold` then subtracts a small random component from the target.

`slider.per_dataset_traits: true` makes the dataset's `slider_traits` list choose what applies to its images:

```yaml
slider:
  per_dataset_traits: true
  correlated_traits:
    - name: eyebrows
      positive: person with raised eyebrows
      negative: person with lowered eyebrows
datasets:
  - folder_path: /data/eyebrows_tight
    slider_traits: [eyebrows]
  - folder_path: /data/eyebrows_wide
    slider_traits: [eyebrows]
  - folder_path: /data/other_trait
    slider_traits: []
```

- `null` / unset: every trait applies (the old behaviour).
- `[]`: none — for pure slider-coverage images.
- `[name, ...]`: only those traits.

A trait that no image in a batch carries is dropped for that step, so it also stops costing frozen rows. Diagnostics are averaged over the items the trait applies to, so a mixed batch does not blend a legible crop with an empty frame. Names must match exactly; the trainer warns at startup about unknown names, unnamed traits (which always apply), and traits no dataset selects.

This is the mechanism that makes the mixed dataset in the next section safe.

### Targeting a correlation instead of a strength

A fixed `strength` cannot be right at every step, because the coupling `r = cos(d_slider, d_trait)` changes with the latent, timestep, and batch item. One value that holds a strong step fully will barely touch a weak one. If you want a specific residual instead of a guessed multiplier, set `target_correlation` and leave `strength` out:

```yaml
slider:
  correlated_traits:
    - name: eyebrows
      positive: person with raised eyebrows
      negative: person with lowered eyebrows
      mode: hold
      target_correlation: 0.05
      # strength_range: [0.0, 2.0]   # optional clamp on the solved strength
```

The residual cosine is an exact function of the strength, so the trainer inverts it in closed form, per batch item:

```
hold: s = 1 - (t/r) * sqrt((1 - r^2) / (1 - t^2))
push: s = -r    +  t * sqrt((1 - r^2) / (1 - t^2))
```

where `r` is the measured cosine before correction and `t` is the target. `corr_left` then lands on `t` for every item, with no feedback loop, no running average, and no extra model pass. `0` is the same as `strength: 1`; `0.05` leaves 5% of the coupling; a negative target over-removes. If the coupling is already inside a same-signed target, nothing is removed rather than amplifying it into an overshoot. `target_correlation` takes precedence over `strength` for that trait.

The solved value is logged as `slider/strength/<name>`. The `strength_range` clamp defaults to `[0, 2]` for hold and `[-2, 2]` for push, which keeps a negative target from blowing up when the measured coupling is tiny; widen it only if you mean to.

### Reading the logs

The decorrelation adds two diagnostic series per trait. They are cosines, not losses; they do not train anything by themselves.

| series | what it is | how to read it |
| --- | --- | --- |
| `slider/corr/<name>` | Cosine between the slider direction and the trait direction **before** decorrelation. | Near `0` means the slider barely moves the trait at that step. `0.1–0.3` is weak but real coupling. Above `0.5` is strong. Near `±1` means the directions are nearly collinear and the guard may skip. The sign is the orientation of the trait pair; in `hold` mode it does not matter. |
| `slider/corr_left/<name>` | Cosine between the corrected slider direction and the trait direction **after** decorrelation. | For `hold` at `strength: 1`, near `0` is the goal. Close to the `corr` value means the correction did not apply. Negative means you over-removed and are now pushing the trait the other way. In `push` mode the sign shows which way the push ended up. With `target_correlation` set, this should land on the target (unless a `strength_range` clamp or the collinear guard intervened). |
| `slider/strength/<name>` | The strength applied this step, only logged when `target_correlation` is set. | The solved multiplier. Near `0` means the coupling was already within target; a flat value at the `strength_range` limit means the target was out of reach. |

Both are averaged over the batch and sampled at the logging interval, so read the trend rather than a single point. A `corr` near zero is not a failure; it means there was nothing to remove at that step. If `corr_left` stays far from zero while `corr` is large, check that `strength` is not zero and that the two trait prompts actually differ.

The slider also logs `loss/slider`, `loss/anchor`, and `loss/preservation`. These are component diagnostics, not a strict sum: the components use different denominators, and `loss/loss` is the total. Use them to see which part is moving, not to reconstruct the total exactly.

### When strength > 1 is a symptom

There is no scale mismatch between the slider direction and the guards. `strength` is dimensionless, the trait direction is normalized, and `strength: 1` removes the full projection of the slider direction onto the trait direction. A trait with a small norm or a small cosine is exactly the case where `1` is a small, safe correction.

If you need a much larger value, it is usually a measurement problem rather than a different scale:

- The trait direction is a proxy: it is measured at the trait prompts, while the coupling lives in the slider direction at `target_class`. Different context, timesteps, or nonlinear coupling makes the projection underestimate.
- The LoRA's learned trait component is not the base model's `d_trait` — dataset confounding, a different subspace, or LoRA amplification can make it larger.
- The visible drift is not in the slider direction at all: the neutral, pose, composition, or a dataset artifact is changing instead.
- The correction is diluted by the anchor term or the target rescaling, or the LoRA's response is nonlinear.

Two checks decide which one it is:

- `corr` small, `corr_left` near zero at `strength: 1`, but samples still drift → the drift is not the direction you measured. Raising `strength` will not fix it.
- `corr_left` still large at `strength: 1` → the direction measurement is off or the coupling is nonlinear.

`push` is a different scale: there `strength: 1` is a push with the same magnitude as the slider direction, not a projection multiplier.

### Cost

Text encoding is once per trait at startup. Each step adds two frozen UNet predictions per trait, batched with the existing frozen pass; there is no extra LoRA pass, no extra backward, and the projection math is negligible.

The cost to watch is **VRAM**, not time. The frozen pass is `4 + 2N` rows per batch item (`positive`, `target_class`, `negative`, `anchor`, plus two per trait), and it grows linearly with the trait count. At batch size 1 it is usually the largest single allocation in the step, because the training pass is only two rows. A few traits is a small fraction of step time but a real increase in peak memory.

`slider.frozen_chunk_groups` caps that peak by running the frozen pass in chunks of prompt groups:

```yaml
slider:
  frozen_chunk_groups: 2   # blank/unset runs every group in one forward
```

Each group is one image per batch item, so `2` means at most `2 × batch_size` images per forward. The math is unchanged: the UNet forward is per-sample, so chunked and batched predictions agree up to kernel nondeterminism. You trade a few percent of step time for a peak that does not grow with the trait count. Set `1` when you are just over the line; leave it unset when you have headroom.

If the OOM is intermittent, check whether it lands on a sampling step (`sample_every`, default 100) or a save step before blaming the trait count. Those run a full generation or checkpoint write and spike on their own.

The decorrelation is still a linear, per-timestep approximation: if the two directions are nearly collinear, removing the trait also removes most of the slider. The trainer skips the decorrelation for that batch item rather than training on a degenerate target, but that is a signal that the base model does not separate the traits. A text slider cannot create separation from nothing.

## Blank Prompt Preservation

`train.blank_prompt_preservation` normally rides on the diffusion loss, which sliders replace. In the Concept Slider it is applied as an **independent additive term** inside the guided loss, scaled by `train.blank_prompt_preservation_multiplier`, and logged as `loss/preservation`. The slider also logs `loss/slider` and `loss/anchor` so the graph can show the decomposition.

If `anchor_class` is blank, the anchor and BPP are the same forward pass and are reused; enabling both simply adds a second, separately weighted copy of the preservation term.

## Cropping to the trait

Cropping can help a lot for local traits and can hurt if done carelessly.

- **Help:** the trait gets more latent pixels (at 1024 a full-body ear can be a couple of latent pixels), the loss is dominated by the trait region, and a spatially separable confound can be physically excluded.
- **Hurt:** it changes the domain (you may get a close-up-only slider), can remove context the model needs to identify the trait, and inconsistent framing or zoom changes apparent size — which matters for size traits.
- **Recipe:** crop to the trait plus minimal identifying context, with a consistent framing, and keep a few uncropped frames so the slider does not become crop-only.

### Mix tight crops with wider frames

A single framing teaches the slider one distance. Cropping out a trait does not just narrow the domain — it also removes the pixels where the coupled trait would have been measured, so a crops-only dataset can look decorrelated in the logs and still drift at wide framing, where the trait occupies far more of the frame than it did in training.

Mix the two instead, as separate datasets so the ratio is explicit:

```yaml
datasets:
  - folder_path: /data/trait_tight
    num_repeats: 1
    slider_traits: [eyebrows]
  - folder_path: /data/trait_wide
    num_repeats: 0.5
    slider_traits: [eyebrows]
```

The decorrelation math is already framing-invariant for `hold`: it removes the full projection of the slider direction onto the trait direction, whatever that projection's size, so a tight crop and a wide frame ask for the same thing. The anchor term is what keeps the wide frames from drifting, so keep it on. If you use `push`, prefer `target_correlation` over a fixed `strength` in a mixed set, because a fixed push is a constant magnitude regardless of how much trait is present.

The one rule: every group you mix in must still make the trait legible. A wide frame where the trait is a few pixels is not a wider example of the trait, it is noise for the projection — deselect the trait on that dataset with `slider_traits: []`, or leave the frame out.

## Timestep bias

A slider has to be valid across the sampling trajectory, so coverage matters.

- `linear` and, on flow models, `shift` (inference-matched) are the safe choices. `sigmoid` concentrates in the middle and can starve the high-noise (structure) and low-noise (detail) ends.
- Global/semantic traits (build, age, mood) need high-noise coverage; local/detail traits (ear size, eye colour) need low-noise coverage. Use the Timestep Bias control as a soft nudge, not a replacement for coverage.
- `min_snr_gamma` is a better lever than skewing the distribution: it keeps coverage and down-weights the unreliable high-noise steps.

## Surgicality

The dominant factor is the purity of `positive − negative`. If the two prompts differ in pose, expression, or setting, that becomes part of the direction, and no dataset composition removes it. After that: lower LR, fewer steps, the earliest checkpoint that shows the effect, the weakest inference multiplier that works, and a modest rank.

If the trait is phenotypically coupled to others in the base model, `slider.correlated_traits` can remove the linear part of the coupling during training. If the coupling is nonlinear or the directions are nearly collinear, the reliable fixes are manufactured image pairs (the direction comes from the edit, not the prior), subtracting a second slider at inference, or masking the edit to the trait's region.
