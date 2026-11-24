---
title: Decorrelation modes
summary: How the slider removes correlated traits, which solver to use, and how to read the diagnostics.
tags: [slider, decorrelation, modes]
order: 55
---

A correlated trait is a concept that moves when your slider moves — eyebrows that change when you ask for a smile, a pose that shifts with a style. The slider removes the part of its direction that overlaps each trait, so the edit does not drag the trait along.

That removal is a projection, done per step, on directions estimated from the frozen model. This article covers the solvers, what the settings mean, and how to tell whether it worked.

## The modes

`slider.decorrelation_mode` has four values. The default is `auto`.

| Mode | What it does | When to use it |
| --- | --- | --- |
| `auto` | Picks `joint` when every trait is a full hold, otherwise `iterative`. | The default. Start here. |
| `joint` | Removes the whole span of the trait directions in one solve. Order does not matter. | Full holds, two or more traits, overlapping traits. |
| `iterative` | Repeats the per-trait correction until it settles. | Partial holds (`strength` below 1) or `target_correlation` other than 0. |
| `sequential` | The original one-pass, in-list-order loop. | Reproducing an older run, or A/B comparison. |

`auto` prints what it resolved to at the start of the run:

```
Decorrelator: mode=auto -> joint, order=auto, 3 trait(s), 3 hold(s).
```

If you force `joint` and a trait has a nonzero target, the run falls back to `iterative` and says so once. Nothing fails silently.

## Order

Order only matters for `sequential` and `iterative`.

- `sequential` applies traits in list order. Use the arrows on each trait row to reorder.
- `iterative` sorts by the measured coupling unless you turn off `slider.decorrelation_auto_order`.
- `joint` solves all traits together, so the order is irrelevant.

If you are chasing a difference between runs, use `sequential` and keep the list order fixed. That is the control arm.

## What "strength" means

For a full hold, leave `strength` at `1` (or set `target_correlation: 0`). That removes the trait's projection completely.

For a partial hold, `strength: 0.5` means "remove half of the coupling measured at this step". In the newer modes the trainer converts that into a target once, from the uncorrected coupling, and solves for it. That matters when traits overlap: applying "half" repeatedly to the remaining coupling would eventually remove everything, which is not what you asked for.

If you want a specific residual instead of a guessed fraction, set `target_correlation`. `0` is a full hold, `0.05` leaves 5%, and a negative value over-removes.

`push` is different: it adds a signed offset along the trait direction. In the newer modes pushes are applied once, after the holds, so a later hold cannot remove them; `sequential` keeps the original list-order interleaving. Fixed-strength pushes simply add, so two overlapping pushes give the sum and two opposite pushes cancel.

## Positive and negative overlap

Traits can overlap in two ways.

**Positive overlap** means the two trait directions point the same way. A one-pass loop over-removes the earlier trait: removing the second one also removes part of the first. The joint solve removes the shared component once. With `iterative`, the later passes settle on the same answer.

**Negative overlap** means the directions point in opposite ways. A one-pass loop is worse here: removing the second trait *restores* part of the first, and the earlier trait's `corr_left` still reads zero because it was measured before the second correction. The joint solve removes the span once, so there is nothing to restore.

If two traits are nearly collinear with each other, no solver can separate them. The calibration block names the pair; merge them, or supply paired images where the direction comes from the edit rather than the prior.

## Diagnostics

The graph's Slider sections show:

| Key | What it tells you |
| --- | --- |
| `slider/corr_raw/<trait>` | How strongly the slider moves the trait before any correction. This is the honest ranking. |
| `slider/corr_final/<trait>` | What is left after the whole chain. This is the outcome. |
| `slider/decorr_residual` | How much of the slider direction survived. Near 1 means little was removed; near 0 means the traits span almost all of it. |
| `slider/decorr_max_corr` | The worst remaining trait coupling. |
| `slider/trait_overlap_max` | The strongest overlap between any two traits. |
| `slider/decorr_passes` | How many iterations were needed. |
| `slider/decorr_converged` | Whether the targets were reached. |
| `slider/shift_norm` / `slider/shift_norm_final` | The absolute size of the slider direction before and after decorrelation. |
| `slider/shift_ratio` / `slider/shift_ratio_final` | The same size relative to the neutral prediction, which is comparable across steps and models. |
| `slider/proj_raw/<trait>` / `slider/proj_final/<trait>` | The signed projection onto that trait's axis: `corr × ‖v‖`. This is the actual magnitude of the trait shift, not just its direction. |
| `slider/learned_shift_ratio` | How much of the requested shift the LoRA delivers, as `‖pred(+1) − pred(−1)‖ / (2 · guidance · shift)`. Near 1 means the edit is being delivered. |

In `sequential` mode the original `slider/corr` and `slider/corr_left` pair is still logged. In the newer modes those two alias `corr_raw` and `corr_final`, so the graph always has a before/after pair.

Read `corr_raw` and `corr_final` together. A trait with high `corr_raw` and near-zero `corr_final` was handled. High `corr_raw` and high `corr_final` means the correction did not take: check the mode, the strength, and whether the trait is separable at all.

Do not rank traits by `corr` from an already-ordered run. In `sequential`, a strongly overlapping early trait suppresses the apparent coupling of everything after it. Use `corr_raw` instead.

### How big is the shift?

`corr_raw` and `corr_final` are cosines: they say how aligned the slider is with a trait, not how large the movement is. The magnitude is `slider/shift_norm` before decorrelation and `slider/shift_norm_final` after; `slider/decorr_residual` is their ratio. Because the raw norm changes with timestep and model scale, compare `slider/shift_ratio` (the norm relative to the neutral prediction) across runs.

For a trait, `slider/proj_raw/<trait>` is the signed magnitude along that axis, and `slider/proj_final/<trait>` is what remains. A high `corr_final` with a small projection means the trait direction is aligned but the slider itself is weak.

`slider/learned_shift_ratio` is the delivery check: it compares the LoRA's own `+1`/`−1` difference to the target difference. If it stays well below 1 while the loss falls, the model is fitting the loss without producing the shift.

## The calibration block

For the first few steps, the trainer prints a one-time summary:

```
Decorrelator calibration (8 steps):
  mode: auto -> joint
  traits: eyebrows r=0.62, freckles r=0.41
  max pairwise overlap: 0.93 (eyebrows/freckles)
  mean residual after removal: 0.18 of |v| (82% removed)
```

It reuses the frozen pass that already runs, so it costs no extra compute. Use it to decide before committing to a long run:

- **Overlap above 0.95** — the traits are nearly the same direction. Merge them or use paired images.
- **A trait above 0.98 with the slider** — it is nearly collinear with the edit and cannot be separated by projection. Change the prompt pair or accept the coupling.
- **Residual below 0.5** — more than half of the slider direction was removed. The traits may be broader than intended; reduce the trait list or the strength.
- **`decorr_converged` below 1** — the targets conflict or are out of reach. Check for two traits with incompatible targets, or a `strength_range` clamp.

## Recipes

**Default (two or more full holds).** Leave `decorrelation_mode: auto`. Confirm the startup line says `joint`. Watch `corr_final` and `decorr_residual`.

**Partial hold.** Use `target_correlation: 0.1` rather than `strength: 0.9`. The target is explicit, and `auto` will use `iterative` to reach it.

**One trait strongly coupled, one weak.** `auto` with `joint` handles it. If you need the old behaviour for comparison, set `sequential` and put the strong trait first.

**Anti-correlated pair.** Use `joint` (or `auto`). If the calibration warns that they are nearly collinear, hold the dominant one and drop the other; a single pass cannot remove both.

**Mixed hold and push.** Holds are solved first, then pushes are applied. If the push should be removed by the hold, use `sequential` and order them explicitly.

## Compute and VRAM

The decorrelation math is negligible: a few dot products and, for `joint`, a small matrix solve per image. The frozen prompt pass is the real cost, and it grows by two rows per trait. `slider.frozen_chunk_groups` caps the peak memory of that pass; it does not change the result. Adding traits costs memory whether or not you chunk, so prefer merging collinear traits over adding more of them.

## Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `corr_final` stays near `corr_raw` | Correction did not apply, or the direction is wrong | Check `strength` is not 0, the two prompts differ, and the mode is not `sequential` with a bad order. |
| `decorr_residual` near 0 | Traits span most of the slider | Remove a trait, lower the strength, or accept that the base model does not separate them. |
| `decorr_converged` below 1 | Conflicting targets or a clamp | Align the targets, or widen `strength_range`. |
| Sample drift despite clean `corr_final` | The drift is not the direction you measured | The coupling is nonlinear or outside the prompt pair; use paired images or a masked edit. |
| Run differs from before the update | `auto` resolved to a new solver | Set `decorrelation_mode: sequential` to reproduce the old result. |
