# Seed-dataset recipe: teaching texture without teaching content

A runnable procedure for the "large captionless seed set" idea, using the controls
added in `96f11274` / `4bb04e51`.

The idea in one line: add a big, diverse, caption-neutral image set at a low share
of steps and bias it to low noise, so it contributes *fine detail* (pores, hair,
weave, grain structure) without contributing layout, composition, or identity.

---

## 0. What would count as success

Write this down before you start, otherwise every result looks like a win.

| Signal | Pass looks like |
| --- | --- |
| Skin at 1:1 | Pores and vellus hair read as texture, not as a blurry wash |
| Hair at 1:1 | Individual strands separate; no clumping into plates |
| Fabric at 1:1 | Weave/knit structure survives; fiber edges are crisp |
| Identity | Face does not drift toward any donor subject; eye/nose proportions stable |
| Content | No donor-specific objects, clothing, or poses appear in samples |
| Negative branch | Empty-prompt / negative-prompt samples stay clean (no donor look bleeding into the null) |
| Structure | Composition, framing, and pose are no worse than baseline |

Fail = the model got sharper *and* started making donor-shaped things.

---

## 1. Preconditions

1. Deploy the build. The trainer change only takes effect on a **stop/resume**
   (a running worker keeps the old code). UI changes need the normal deploy.
2. First log lines to confirm the new code is live:
   - `[AITK] Sampling: ...` must appear at startup. If it does not, you are
     running old code — stop and fix the deploy before spending GPU time.
   - `Using weighted sampling for fractional num_repeats: ...` appears only when
     a fractional repeat is in play.
3. Sanity-check the tree locally before deploying:
   ```bash
   .venv/bin/python testing/test_sampling_report.py
   .venv/bin/python testing/test_dataset_timestep_bias.py
   .venv/bin/python testing/test_highpass_loss.py
   .node/bin/node --test testing/*.test.ts
   ```

> Note: none of this has been exercised by a real training run yet. Step 4 is the
> first end-to-end check of the sampling report, the per-dataset bias, and the
> high-pass loss. Treat the first short run as a smoke test, not as the A/B.

---

## 2. Prepare the seed corpus

Cheap filtering replaces captioning. Do this once, then reuse the folder.

**Include** images with strong, well-lit, in-focus detail: macro skin, hair,
fabric, foliage, stone, wood grain, metal, food surfaces, machinery, paper.

**Exclude**, aggressively:
- Anything with a face as the subject, or recognizable people at all.
- Anything with a readable logo, text, or watermark.
- Heavy JPEG blocking, denoise smearing, upscaler mush, or phone "beauty" smoothing.
  These teach the artifacts, not the texture.
- Blurry, motion-smeared, or badly exposed frames.
- One-subject-per-image dominance: the donor subject should not be the point of
  the frame; crop toward the surface.

**Resolution.** Give the seed dataset **one** resolution, e.g. `1024`, and let
bucketing clamp smaller images down to their native size (a 600×800 image trains
around 600×800, not upscaled). A resolution *list* on the seed set splits it into
one copy per resolution, which multiplies its sampling mass and makes the share
arithmetic harder to read.

**Captions.** Put **no `.txt` files** in the seed folder (or make them all
identical) and set `default_caption` to one neutral phrase:

```yaml
default_caption: "a photo of a textured surface, fine detail"
```

Why not truly blank: see the trigger-word trap in §2.1.

### 2.1 The trigger-word trap (read this one)

Every non-regularization dataset has the training-level `trigger_word`
**prepended to every caption that does not already contain it**. That includes
the seed set. So with `trigger_word: mychar`, a captionless seed image becomes
`"mychar a photo of a textured surface..."`, and the seed set teaches
*trigger → donor content*. That is exactly the failure this recipe exists to
avoid.

`is_reg: true` is **not** the escape hatch: reg datasets are routed into a
separate loader with `reg_weight` scaling and reg-consistency handling. Don't.

Do this instead:

- Put the trigger word in the **character dataset's caption files** (where it
  presumably already is) and leave `trigger_word` unset (or empty) at the
  process level.
- Spell the trigger out explicitly in `sample.samples[].prompt` — it is no
  longer auto-injected.
- If your character captions genuinely need the auto-injection, you have two
  honest options: accept the contamination and measure it, or run the seed set
  as a separate earlier stage (§8).

Also set on the seed dataset:

```yaml
caption_dropout_rate: 0   # dropout would push donor content into the null branch
flip_x: false
flip_y: false
augmentations: []
is_reg: false
```

---

## 3. Choose the mix

Two ways to hit the target share. Pick one; both are valid, but they behave
differently.

### Path A — curated subset, integer repeats (recommended first)

Keep exact coverage: every item is drawn once per epoch, no lottery. Use this
when the seed set is small enough to curate (tens to a few hundred images).

Share is just the item ratio:

```
share = n_seed / (n_char + n_seed)
```

200 character images + 16 seed images → **7.4%** share, and every seed image is
seen as often as every character image. In a 2,000-step run that is ~9 visits
per seed image — plenty to teach texture, and you can name exactly which 16
textures you taught.

### Path B — full donor set, fractional weight

Keep all 10k donor images and give each a small weight. Requires
`WeightedRandomSampler` with replacement, so "epoch" stops meaning exact
coverage.

Per-item weight for a target share:

```
r_seed = ( s / (1 - s) ) × ( total_mass_of_other_datasets / n_seed )
```

Example — 200 character images at repeat 1, 2,000 seed images, 8% target:

```
r_seed = (0.08 / 0.92) × (200 / 2000) = 0.00870
```

Verified log output for that config at 2,000 steps:

```
[AITK] Sampling: weighted random with replacement (217 draws per epoch, expected values over the whole run)
[AITK]   character: 92.0% of draws, 200 items, ~9.2 visits/item, ~0.0% unseen
[AITK]   seed: 8.0% of draws, 2000 items, ~0.08 visits/item, ~92.3% unseen
```

Read the `unseen` column carefully before committing to Path B. At 8% over 2,000
steps, **92% of the seed images are never drawn** — you are effectively training
on a random ~150-image subset. That can be fine (you wanted diversity, not
coverage), but it means:

- To give every seed image one expected visit: `steps ≥ n_seed / share`.
  2,000 images at 8% needs ~25,000 steps.
- A short run with a huge donor set is Path B wearing Path A's clothes. If the
  run is short, curate down and use Path A.

> Watch out for resolution *lists*: `resolution: [512, 768, 1024]` with
> `num_repeats: [16, 4, 1]` makes **three copies** of every image, so the
> character mass is `n_char × 21`, not `n_char`. Compute against total mass, and
> just read the printed share to confirm.

---

## 4. Config: the seed dataset block

Add as a second entry in `datasets:`. Everything else stays identical to your
current character job.

```yaml
datasets:
  - folder_path: datasets/character
    caption_ext: txt
    cache_latents_to_disk: true
    resolution: [512, 768, 1024]     # unchanged
    num_repeats: [16, 4, 1]          # unchanged
    is_reg: false

  - folder_path: datasets/seed_textures
    caption_ext: txt                 # folder has no .txt files
    default_caption: "a photo of a textured surface, fine detail"
    cache_latents_to_disk: true
    resolution: 1024
    num_repeats: 0.00870             # Path B; Path A would use 1 and a small folder
    is_reg: false
    caption_dropout_rate: 0
    flip_x: false
    flip_y: false
    augmentations: []
    # low-noise bias: index into the scheduler's descending timestep array.
    # 0 = full noise, 999 = clean. 750 keeps only the last quarter of denoising.
    min_denoising_steps: 750
    # optional, arm C only:
    # loss_highpass_bands: 2
```

Keep `batch_size` the same as the character set. A per-dataset timestep bias
still needs **either** `batch_size: 1` **or** a batch drawn entirely from one
dataset — `buckets: true` gives you the latter, `buckets: false` with
`batch_size > 1` mixes datasets and the trainer draws one timestep schedule for
the whole batch. The loss knobs (`loss_type`, `loss_highpass_bands`) are applied
per sample and do not have this restriction.

`num_repeats: 1.0` counts as an integer and keeps the exact-shuffle path. Only a
genuinely fractional value switches the whole loader (character set included) to
the weighted sampler.

### What the knobs actually do

| Knob | Effect | Gotcha |
| --- | --- | --- |
| `num_repeats` (fractional) | Relative sampler weight | Flips **all** datasets to with-replacement sampling; epoch length becomes `round(total_mass)` |
| `min_denoising_steps` | Restricts the timestep index range | Index, not a count. 750/1000 ≈ σ 0.25 on flowmatch. Fixed-step timestep types ignore it |
| `content_or_style` (per dataset) | Soft cubic bias to low (`style`) or high (`content`) noise | Ignored by fixed-step types; needs a homogeneous batch |
| `loss_highpass_bands` (per dataset) | Loss on only the finest N Laplacian bands | Requires `loss_type: mse` for that dataset; loss values are **not** comparable to a normal run |
| `loss_type` (per dataset) | `mse` / `mae` / `pseudo_huber` for this dataset, inherit otherwise | Applied per sample, so it survives pooled/buckets-off batches. The batch loss is a mean, so it weights by magnitude — balance with `loss_multiplier` only while batches stay per-dataset |

Use **one** of `min_denoising_steps` or `content_or_style` per experiment. They
compose, but stacking them makes the A/B unreadable.

---

## 5. Verify from the log before trusting the run

Right after the loader is built:

1. `[AITK] Sampling:` header says weighted vs. shuffle — confirms your intent.
2. The `seed:` line's percentage matches your target (±0.5%).
3. `visits/item` and `unseen` are plausible for your step count (see §3).
4. With `logging.verbose: true`, the first seed batch logs
   `Dataset timestep override active: dataset=seed_textures, ... bias=...`. If
   this never appears, the override is not firing.
5. Confirm the model got the caption you expect. With
   `cache_text_embeddings: true`, captions are cached in
   `<dataset>/_text_embedding_cache` and must be cleared if you change
   `default_caption` or the trigger. Latents live in `_latent_cache`.

---

## 6. Run the A/B

Three arms, one variable apart. Keep seed, steps-per-character-image, prompts,
and all other config identical.

| Arm | Seed dataset | Purpose |
| --- | --- | --- |
| **A — baseline** | absent | What you have today |
| **B — seed** | present, low-noise, high-pass off | Does texture improve? |
| **C — seed + high-pass** | present, low-noise, `loss_highpass_bands: 2` | Does the loss isolation help? (optional) |

**Control the step confound.** Adding an 8% seed set removes 8% of the character
steps. At equal `steps`, arm B is also a "trained 8% less on the character"
arm. To compare fairly, give the character set equal draws:

```
steps_B = steps_A / (1 - seed_share)      # 2,000 / 0.92 ≈ 2,174
```

Compare checkpoint *N* of A with checkpoint *N* of B, not the last save of each.

**Sample set.** Reuse the exact sample prompts and seeds from your current job,
and add a second sample group for the diagnostics:

- the character prompt at a fixed seed (identity drift)
- `""` (empty prompt — null/negative branch cleanliness)
- your usual negative prompt with a neutral prompt (does donor look leak in?)
- a neutral prompt like `"a photo of fabric"` (texture transfer without identity)

**Judge at 1:1, not on thumbnails.** Downscaled previews hide exactly the detail
this experiment is about.

---

## 7. Read the result

| Observation | Likely cause | Move |
| --- | --- | --- |
| Detail better, identity stable | Recipe works | Keep it; lock the seed set and stop tuning |
| Detail better, donor objects/poses appear | Share too high, or crops too loose | Halve the share; crop tighter to the surface; drop frames where a subject dominates |
| Detail better, identity drifts | Trigger/identity leak | Check §2.1 — the trigger is almost certainly in the seed captions |
| Detail flat, no change | Seed share too low, or too few distinct steps after rounding | Raise share to ~15%; check `visits/item` in the log; lower `min_denoising_steps` to ~700 |
| Detail flat, loss looks tiny (arm C) | High-pass loss magnitude is much smaller by design | Judge arm C by samples only; try bands 3 instead of 2 |
| Backgrounds/noise got grainier | Seed set is teaching grain | Filter the corpus harder; raise `min_denoising_steps` to ~850; reduce share |
| Negative branch now looks like donors | Caption dropout or blank captions | `caption_dropout_rate: 0`; ensure `default_caption` is set |
| Everything slightly worse | 8% fewer character steps, or texture distracting from identity | Fix the step budget (§6) before drawing conclusions |

Escalation ladder if you need to move further: share 8% → 15%, then
`min_denoising_steps` 750 → 700. Retreat in the opposite order. Change one
number per run.

---

## 8. Advanced variants (only after the basic A/B is clean)

- **Stage the seed set late.** Resume from mid-run with the seed dataset added,
  so it only shapes the final 20–30% of steps. Rehearse on a short job first —
  resume + dataset changes are the easiest way to get a surprising result.
- **Two-stage LoRA.** Train the seed set alone first (texture LoRA), then train
  the character on top of it. No caption collision at all, and each stage can be
  inspected separately. Slower, much easier to reason about.
- **High-pass on the seed set only.** `datasets[].loss_highpass_bands: 2` keeps
  the character set on normal MSE. This is the intended use of the feature; the
  global form exists mainly for solo texture runs.

---

## 9. Cost estimate

Budget the first run as: latent caching over the whole seed corpus (one-time,
roughly proportional to image count) plus the training run itself. With 10k
donor images, caching dominates the first start; subsequent starts reuse
`_latent_cache`.

Caching is also the main reason to curate: 2,000 images at Path A share costs
about a fifth of the preprocessing of 10k, and teaches a *chosen* set of
textures rather than a random subset.

---

## 10. Rollback

The whole experiment is one `datasets[]` entry plus (optionally) one loss key:

- Remove the seed dataset block → back to baseline behavior exactly.
- Drop `loss_highpass_bands` / `min_denoising_steps` / `content_or_style` → those
  default to off/inherit.
- No migration, no cache invalidation, no schema change. The only leftovers are
  the seed folder's `_latent_cache` and `_text_embedding_cache`, which are safe
  to delete.

---

## 11. Record sheet

Fill this in per run so the next decision is data, not memory.

| Field | Run A (baseline) | Run B (seed) | Run C (seed + high-pass) |
| --- | --- | --- | --- |
| Date / commit | | | |
| Steps / batch / accum | | | |
| Character images / mass | | | |
| Seed images / repeat | — | | |
| Seed share from log | — | | |
| Seed `visits/item` / `unseen` | — | | |
| `min_denoising_steps` | — | | |
| `loss_highpass_bands` | — | | |
| Skin at 1:1 (1–5) | | | |
| Hair at 1:1 (1–5) | | | |
| Fabric at 1:1 (1–5) | | | |
| Identity drift (none/mild/bad) | | | |
| Donor content leak (none/mild/bad) | | | |
| Null-branch cleanliness (pass/fail) | | | |
| Verdict | | | |

---

## TL;DR

1. Deploy, stop/resume, confirm `[AITK] Sampling:` appears.
2. Curate a texture folder, no `.txt` files, `default_caption` set, no trigger
   word at process level.
3. Start with **Path A**: a small curated subset at integer repeats so coverage
   is exact and the share is `n_seed / (n_char + n_seed)`.
4. Bias it low-noise with `min_denoising_steps: 750`. One knob at a time.
5. A/B against baseline with equal *character* draws, judged at 1:1.
6. If detail is weak → raise share, lower the index. If content leaks → crop
   harder, cut share, raise the index. If identity drifts → read §2.1.
