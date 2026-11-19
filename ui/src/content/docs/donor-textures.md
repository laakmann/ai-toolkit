---
title: Donor texture images: detail without the donor
summary: A second, captionless image set can add pores, grain and weave to a LoRA without teaching its subjects, layout or identity. How much weight to give it, how to keep it at low noise, and the three ways it leaks.
tags: [datasets, texture, seed, loss]
order: 30
---

A donor set — also called a seed or texture set — is a second dataset of surface images added to a character run at a small share of the steps, with one neutral caption and a bias toward clean timesteps. The goal is narrow: pores, hair, weave, grain. Not the donor's subjects, poses, layout or look.

It can work because the noise level decides what a step teaches. At high noise the model is choosing layout and structure; at low noise it is refining high-frequency detail. A dataset that only appears at low noise can move the second without teaching the first. The share keeps it from becoming a second concept; the caption keeps it out of the trigger.

That is the whole idea. Everything below is about keeping one of those three from leaking.

## The four numbers

| Knob | Safe start | What it trades |
| --- | --- | --- |
| Share (`num_repeats`) | 5–10% of training draws | More detail against more donor content |
| Noise (`min_denoising_steps`) | 750 of 1000 | Detail-only against layout and composition |
| Captions (`default_caption`, `trigger_word`) | One neutral phrase, no process trigger | Texture against trigger and identity |
| Loss (`loss_type`, `loss_highpass_bands`) | Inherit at first | Detail isolation against comparable loss values |

Change one per run. Two knobs at once makes the result unreadable, and the whole point of the exercise is to be able to say which one helped.

## How much weight

Share is mass, not file count:

```
mass(dataset) = items × (sum of its repeats)
share(dataset) = mass(dataset) / total mass
```

A resolution list multiplies the mass, because every resolution becomes its own copy of the dataset. `resolution: [512, 768, 1024]` with `num_repeats: [4, 2, 1]` gives every image mass 7, not 1. The per-dataset **Share of samples** and the **Dataset mix** table at the end of the dataset list do this arithmetic for you; use them rather than the number of files.

### Path A: a curated subset at integer repeats

This is the one to try first. Keep the donor folder small — tens to a few hundred images — and give it `num_repeats: 1`. Every item is then drawn exactly once per epoch and every donor image is seen as often as every character image.

```
share = n_seed / (n_char + n_seed)
```

200 character images and 16 seed images is **7.4%**, and in a 2,000-step run at one image per step each seed image is visited about nine times — multiply that by your gradient accumulation. You can name the 16 textures you taught, which is worth a lot when reading the result.

### Path B: a large corpus at a fractional repeat

If you want all 10k donor images, give each a small weight instead of a small list. Any fractional repeat switches the **whole** loader to weighted sampling with replacement — character set included — so epochs stop meaning exact coverage and become `round(total_mass)` draws.

```
r_seed = (s / (1 - s)) × (other mass / n_seed)
```

200 character images at repeat 1, 2,000 seed images, 8% target:

```
r_seed = (0.08 / 0.92) × (200 / 2000) = 0.00870
```

### How many steps before it has seen the corpus?

Each loop iteration consumes `batch_size × gradient_accumulation` images; a reg dataset takes every other iteration, so only half of them draw from training. The images the donor set receives are:

```
donor images ≈ steps × batch_size × gradient_accumulation × share        (÷ 2 with a reg set)
```

2,000 donors at 8%, batch size 1, accumulation 6, no reg:

```
2,000 / (0.08 × 1 × 6) ≈ 4,200 steps    for one expected visit per donor
```

Add a reg set and the same coverage needs about 8,400 steps. Visits are an expectation, not a guarantee: the fraction of donor images never drawn is `exp(-visits)`, so one visit still leaves about 37% unseen. Planning for two to three visits is the honest target if you care about coverage.

A short run against a huge corpus is Path B wearing Path A's clothes: you paid to cache 10k images and trained on a random subset of a few hundred. Curate first; keep the full corpus for a long run.

The startup log prints this arithmetic now. `[AITK] Sampling:` says whether the loader is shuffling or sampling with replacement, and each dataset line gives its share and visits per item (plus the unseen percentage when the weighted sampler is in use). When gradient accumulation or a reg set is in play the header also shows `batches/step`, so the visits figure already includes them.

## Keeping it at low noise

`min_denoising_steps` is an **index into the timestep schedule**, not a count and not a sigma. 0 is full noise; 999 is clean. `min_denoising_steps: 750` on a 1000-step schedule keeps only the last quarter — for flow matching, sigma ≈ 0.25 and below. That is where detail lives.

It is set per dataset, in **Timestep Overrides** on the donor card. The two alternatives are:

- `content_or_style: style`, a soft cubic bias toward clean timesteps. Softer than a hard range, and easier to back off. Don't stack it with `min_denoising_steps` in the same experiment.
- `timestep_weights`, which is applied per sample and works even when a batch mixes datasets. If you must pool, use this instead of the range.

Both the range and the bias need a batch that comes entirely from one dataset. With `batch_size: 1` that is automatic. With a larger batch and buckets on, each dataset builds its own batches, so it holds too — but the Config Check treats "more than one dataset and batch size above 1" as an error because it cannot prove it, and pooling makes it worse: pooled buckets are keyed by compatibility, not by the timestep range, so two datasets can land in one batch and the trainer will stop with an error. Keep pooling off for a donor run, or run batch size 1.

Fixed-step timestep types (`one_step`, `two_step`, `four_step`, `eight_step`) ignore the range and the bias entirely; the form greys them out.

## Captions and the trigger

This is the failure that actually bites, so read it twice.

Every non-regularization caption gets the training-level `trigger_word` **prepended if it is missing**. That includes the donor set. So with `trigger_word: mychar`, a donor image with the neutral caption `a photo of a textured surface` trains as `mychar a photo of a textured surface` — and the donor set is now teaching *trigger → donor texture*.

Do one of these instead:

1. Put the trigger in the **character caption files**, where it presumably already is, and leave the job's trigger field empty. Spell it into `sample.samples[].prompt` too; it is no longer auto-injected.
2. Set `trigger_word` on the **character dataset** only, in the advanced config, and leave the job's field empty. The donor dataset gets no trigger. The per-dataset field is not in the dataset card, so this is a YAML edit.
3. Train the texture as its own LoRA first, then the character on top. Slower, but there is no caption collision at all.

`is_reg: true` is **not** an escape hatch. Reg datasets go through a separate loader with their own weighting and consistency handling; that is a different mechanism, not a caption opt-out.

Also set on the donor dataset:

```yaml
caption_ext: txt              # the folder can still have no .txt files
default_caption: "a photo of a textured surface, fine detail"
caption_dropout_rate: 0       # dropout would push donor content into the null branch
flip_x: false
flip_y: false
augmentations: []
is_reg: false
```

A blank caption is only safe if the trigger is not injected, which is why the neutral phrase is the safer default. And if you change `default_caption` later, the text-embedding cache does not need clearing: its key includes the caption text, so new embeddings are written under a new name. The old files are just disk.

## Loss shape, if the first A/B is not enough

Start by inheriting the job's loss. The two per-dataset options are for when the donor set's unlearnable detail — grain, compression, a bad crop — keeps steering the step.

- **`loss_type: pseudo_huber`** on the donor dataset only. It behaves like MSE for small errors and linear for large ones. Delta is a job-level setting: the default `0.01` is small enough that almost every real residual is far above it, so it behaves like MAE; `0.05–0.2` is a genuine Huber that keeps legitimate fine detail quadratic. `loss_pseudo_huber_sigma_scale` makes delta grow with noise, so high-noise steps behave like MSE and low-noise steps clamp the grain tail.
- **`loss_highpass_bands`** on the donor dataset only. 1–4 bands of MSE on the finest Laplacian bands of the residual, so coarse structure carries no gradient at all. The character set stays on normal MSE. It requires **MSE for that dataset**, not just for the job — the pair is checked. Loss values from this dataset are not comparable to a normal run; judge it on samples.

Mixing metrics is not free. The batch loss is a mean, and with gradient accumulation each microbatch is scaled by `1 / accumulation`, so a sample's share of the gradient follows its loss *value*, not its share of the batch. Pseudo-Huber at a small delta is numerically much smaller than MSE, so a donor set at 8% of the images can contribute far less than 8% of the step. Compensate with the dataset's `loss_multiplier` (a YAML field; the dataset card has no control for it) and check the Config Check, which prompts you when a mixed batch meets a tiny delta. To see what each dataset actually contributed, set `train.log_loss_by_dataset: true`; the graph then carries a per-dataset series instead of repeating the batch scalar.

## A/B, or it is not evidence

Three arms, one variable apart, same seeds and prompts:

| Arm | Donor dataset | Purpose |
| --- | --- | --- |
| A — baseline | absent | What you have today |
| B — donor | present, low noise, inherited loss | Does texture improve? |
| C — donor + isolation | present, low noise, high-pass bands or Pseudo-Huber | Does the loss isolation help? |

Adding an 8% donor set removes 8% of the character steps at equal `steps`, so arm B is also "trained 8% less on the character". Give the character set equal draws:

```
steps_B = steps_A / (1 - share)          2,000 / 0.92 ≈ 2,174
```

Compare checkpoint *N* of A with checkpoint *N* of B, not the last save of each. Judge at 1:1 — thumbnails hide exactly the detail this is about. And add probes that make leaks visible:

- the character prompt at a fixed seed (identity drift)
- `""` (null branch cleanliness)
- your usual negative prompt with a neutral prompt (does the donor look leak in?)
- `a photo of fabric` (texture transfer without identity)

## Reading the result

| What you see | Likely cause | Move |
| --- | --- | --- |
| Detail better, identity stable | It worked | Lock the set and stop tuning |
| Detail better, donor objects or poses appear | Share too high, or crops too loose | Halve the share; crop to the surface; drop frames with a subject |
| Detail better, identity drifts | Trigger leak | Check the trigger section above |
| No change | Share too low, or too few distinct donor draws | Raise to ~15%; read `visits/item`; lower `min_denoising_steps` to ~700 |
| Backgrounds and noise got grainier | You are teaching grain | Filter the corpus harder; raise the index to ~850; cut the share |
| Negative branch looks like donors | Caption dropout or a blank caption | `caption_dropout_rate: 0`; keep `default_caption` set |
| Everything slightly worse | 8% fewer character steps, or texture distracting from identity | Fix the step budget before concluding |

Escalate in one direction: share 8% → 15%, then noise index 750 → 700. Retreat in the opposite order.

## Cost, alternatives, rollback

Latent caching is the one-time cost and is proportional to the number of images. With 10k donor images it dominates the first start; later starts reuse the cache. Curating to 200 images costs a fraction of that and teaches a chosen set instead of a random subset.

If the caption collision cannot be avoided, train the donor set into its own LoRA first and the character on top. If you want the donor set to shape only the end of a run, resume from mid-run with the dataset added — rehearse on a short job first, because resume plus dataset changes is the easiest way to get a surprising result.

Rollback is one block: remove the donor `datasets[]` entry and you are back to baseline. The caches in the donor folder are safe to delete. No migration, no schema change.

## Checklist

1. Curate a texture folder: strong, in-focus detail; no faces, logos or text; no blur or upscaler mush.
2. No `.txt` files, one neutral `default_caption`, `caption_dropout_rate: 0`, no flips or augmentations.
3. Leave the job's `trigger_word` empty and put the trigger in the character captions or the character dataset.
4. Start with Path A: a small subset, `num_repeats: 1`, and confirm the share in the Dataset mix table.
5. Set `min_denoising_steps: 750` on the donor dataset, keep batch size 1 or pooling off, and confirm `Dataset timestep override active` in the log with `logging.verbose: true`.
6. A/B with equal character draws, same checkpoint index, judged at 1:1. One knob per run.

The long-form working recipe with an A/B record sheet is `seed_dataset_recipe.md` at the repository root.
