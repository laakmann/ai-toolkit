# Ideogram 4 Perceptual Loss Proposal

**Status:** investigation + proposal only — no code changes made.
**Repo:** `/workspace/custom_aitk/repo-dev`
**Branch / commit:** `test` @ `6e4fdb55 chore: sync local work 2026-11-15 08:46`
**Deployed mirror:** `repo-run` is at the same commit.
**Date:** 2026-11-15

This note exists so a later session can resume without re-deriving the code paths,
the latent-space mismatch, or the current bugs.

---

## TL;DR

The Buffalo/`perceptual` fork features are only **partially** functional with
Ideogram 4 today.

- **Pixel-space perceptual features work:** `weight_noise`, `depth_consistency`,
  `face_id` (identity / landmark / body proportion / body shape / normal /
  VAE anchor), `face_suppression`, `subject_mask`, and `loss_split`.
- **The latent perceptual loss does not work:** `latent_perceptual_loss_*`
  (E-LatentLPIPS) is hard-disabled for `arch=ideogram4` and returns zero.
- **`perceptual_restrict_to_body` does nothing on any architecture** — it is
  accepted by config but no loss reads it.
- There is also a **loader bug** that would prevent E-LatentLPIPS from loading
  on *any* architecture, not just Ideogram 4.

Making the latent loss **execute** is feasible in ~1–2 days.
Making it a **trustworthy perceptual metric** for Ideogram 4 is not possible with
the public E-LatentLPIPS checkpoints alone; use pixel LPIPS or a decoder-feature
loss, or train/calibrate a new metric.

---

## Current behavior (what the code actually does)

### The guard

`toolkit/latent_perceptual.py`:

```python
UNSUPPORTED_ARCHS = frozenset({"ideogram4"})

def is_supported_arch(arch: str) -> bool:
    return str(arch or "").split(":")[0] not in UNSUPPORTED_ARCHS
```

`extensions_built_in/sd_trainer/SDTrainer.py:960` `_compute_latent_perceptual_loss()`:

- returns zero immediately when `train.latent_perceptual_loss_weight <= 0`
- returns zero for unsupported archs and prints a one-time warning (`:969-976`)
- returns zero for non-4D / video latents (`:977-984`)
- returns zero if the optional package cannot be imported (`:986-998`)

The UI mirrors the guard in `ui/src/app/jobs/new/audit.ts`:

- `LATENT_PERCEPTUAL_UNSUPPORTED_ARCHS = new Set(['ideogram4'])` (~`:54`)
- warning id `train.latent_perceptual.unsupported_arch` (~`:701-712`)
- warning id `train.latent_perceptual.unsupported_video` (~`:714`)

Startup also warns in `jobs/process/BaseSDTrainProcess.py:229-241`.
The Ideogram 4 example configs pin `latent_perceptual_loss_weight: 0.0`.

### Why the guard exists

Ideogram 4 uses the FLUX.2 **32-channel** VAE (128 channels after 2×2
pixel-shuffle). E-LatentLPIPS only ships 4-channel and 16-channel metrics.

Packing differs:

- **Ideogram 4** (`extensions_built_in/diffusion_models/ideogram4/src/pipeline.py:80`):
  `patchify_latents()` produces `b (ph pw c) h w` — patch-major inside the
  channel dimension.
- **Flux2 / the current latent loss** (`SDTrainer.py:1057-1062`):
  ```python
  rearrange(x, "b (c p1 p2) h w -> b c (h p1) (w p2)", c=z_ch, p1=2, p2=2)
  ```
  assumes `b (c ph pw) h w` — channel-major.

Running the existing unpack on Ideogram 4 would scramble channels, so the guard
is correct in spirit.

### Pixel-space features are already Ideogram-aware

`SDTrainer.py:411` `_decode_latents_for_pixel_loss()`:

```python
if getattr(self.sd, 'arch', None) == 'ideogram4':
    return self.sd.decode_latents(latents, device=..., dtype=...)
output = latents / self.sd.vae.config['scaling_factor']
return self.sd.vae.decode(output).sample
```

`Ideogram4Model.decode_latents()` (`ideogram4.py:536`) applies the latent
shift/scale, unpatchifies, and runs the VAE decoder. It is used by depth,
identity, landmark, body-proportion, body-shape, normal, and VAE-anchor losses.

`SDTrainer._prime_perceptual_caches()` (`:224`) also:

- enables per-block VAE decoder gradient checkpointing for Ideogram 4 (`:225-226`,
  helper at `:192-222`)
- builds an Ideogram-specific VAE round-trip for depth GT caching (`:258-266`)

So the pixel-space half of the Buffalo feature set is genuinely wired.

---

## Bugs found

### Bug 1 — wrong `ELatentLPIPS` constructor (affects all archs)

`SDTrainer.py:986-994`:

```python
from elatentlpips import ELatentLPIPS
...
self.latent_perceptual_model = ELatentLPIPS(model_type=encoder_name)
```

Public `elatentlpips` 0.1 and 0.2 signature:

```python
ELatentLPIPS(
    pretrained=True,
    net='vgg16',
    elatentlpips=True,
    spatial=False,
    pnet_rand=False,
    pnet_tune=False,
    use_dropout=True,
    eval_mode=True,
    verbose=True,
    encoder="sd3",
    augment="bg",
)
```

There is **no `model_type` argument**. The `TypeError` is caught at
`SDTrainer.py:995-998`, `_latent_perceptual_import_failed` is set, and the loss
returns zero forever. This is why the latent path is dead even for Flux/Flux2.

The Buffalo fork uses the correct call:

```python
ELatentLPIPS(pretrained=True, encoder=encoder, verbose=True, augment=None)
```

(`perceptual/main:extensions_built_in/sd_trainer/SDTrainer.py:1557`)

### Bug 2 — normalization is probably wrong

- Ideogram normalizes packed latents with 128 per-channel shift/scale tables;
  `get_latent_norm()` is at
  `extensions_built_in/diffusion_models/ideogram4/src/latent_norm.py:268`,
  scale values are ~`1.6`.
- E-LatentLPIPS with `normalize=True` applies the FLUX.1 transform
  `(x - 0.1159) * 0.3611`.
- The current code calls the metric with `normalize=False` on already
  model-normalized latents. For Flux2 this is already questionable; for Ideogram
  raw latents it is definitely the wrong scale.

### Bug 3 — no 32-channel metric exists

Even after fixing the packing order and normalization, the metric would receive
a 16-channel slice of a 32-channel FLUX.2 VAE latent. FLUX.2's 32-channel VAE is
a **new VAE**, not FLUX.1's 16-channel VAE. The first-16 truncation used for
Flux2 (`SDTrainer.py:1063-1065`) is an approximation and is not validated in
this repo.

Important context: the Buffalo fork's Flux2 support uses the same 32→16
truncation; it never solved this either.

### Bug 4 — `perceptual_restrict_to_body` is a no-op

Defined in `toolkit/config_modules.py:1064` and `:1251`, plumbed into the DTO,
but no loss reads it. Startup warns
(`jobs/process/BaseSDTrainProcess.py:244-247`, `:327-330`) and the UI warns
(`audit.ts:594-604`, `:726-735`).

---

## What "make it work" can mean

### Route A — latent approximation

**Effort:** ~2–3 days including smoke test.
**Goal:** make E-LatentLPIPS execute on Ideogram 4 and produce a training signal.
**Caveat:** approximate, out-of-distribution metric; needs validation.

Steps:

1. **Fix the loader** in `SDTrainer._compute_latent_perceptual_loss()`:
   - `ELatentLPIPS(pretrained=True, encoder='flux', verbose=True, augment=None)`
   - `.eval()`, `.requires_grad_(False)`, `.to(self.device_torch)`
   - load once during setup, not lazily inside the step, if practical
2. **Add a model-level conversion hook**, e.g. on `Ideogram4Model`:

   ```python
   def latents_to_metric_space(self, latents):
       # latents are normalized packed Ideogram latents: (B, 128, gh, gw)
       patched_raw = latents * self._latent_scale + self._latent_shift
       z_raw = unpatchify_latents(patched_raw, self.patch_size)  # (B, 32, H/8, W/8)
       return z_raw[:, :16]
   ```

   Then feed the result to E-LatentLPIPS with the metric's expected normalization
   (`normalize=True` is the simplest starting point) instead of the generic
   einops unpack.

3. **Decide the normalization strategy**:
   - Option A1: de-normalize Ideogram → canonical 32ch → truncate 16 →
     `normalize=True` (FLUX global shift/scale).
   - Option A2: convert to Flux2's BatchNorm-normalized space using FLUX.2 VAE
     running stats, then pass `normalize=False` (parity with current Flux2 code).
   - A1 is simpler; A2 is closer to the existing Flux2 path but requires the
     FLUX.2 BN stats table or loading the Flux2 VAE.
4. **Tests**:
   - packing/unpacking round-trip against `Ideogram4Model.encode_images()` /
     `decode_latents()`
   - identical latents → ~0
   - monotonic increase with noise
   - finite, nonzero gradients
   - stub `ELatentLPIPS` to verify constructor kwargs
5. **Only after a real A/B run**, remove `ideogram4` from `UNSUPPORTED_ARCHS` and
   update/remove the UI audit warning.

Known risks:

- arbitrary channel truncation
- metric trained on FLUX.1 16ch space, not FLUX.2/Ideogram 32ch
- `normalize=False`/`True` choice changes behavior significantly
- may be neutral or harmful; do not enable by default

### Route B — pixel LPIPS fallback (recommended for correctness)

**Effort:** ~2–3 days.
**Goal:** a real perceptual metric on Ideogram 4, at the cost of a VAE decode.

The `lpips` package is already installed (`requirements_base.txt:27`,
`.venv/lib/python3.12/site-packages/lpips`). It expects images in `[-1, 1]`
with `normalize=False`, or `[0, 1]` with `normalize=True`.

Steps:

1. Lazily load `lpips.LPIPS(net='vgg')` in `SDTrainer`.
2. In `_compute_latent_perceptual_loss()`, branch for unsupported / ideogram4:
   - reconstruct `x0_pred` as today (flow matching: `noisy - t * v`)
   - decode both `x0_pred` and `target_latents` with
     `_decode_latents_for_pixel_loss()` (`SDTrainer.py:411`)
   - run pixel LPIPS on the decoded `[-1, 1]` images
   - apply per-sample weights and timestep mask as today
3. Cost controls:
   - only run inside the configured `[min_t, max_t]` window
   - optional every-N-steps schedule
   - share the decoded `x0` with depth/identity/VAE-anchor losses if they are
     also enabled; otherwise the VAE decode happens more than once per step
   - optionally cap the LPIPS resolution (e.g. 512) if 1024 px is too heavy
4. Tests:
   - decoded range and shape
   - gradient flow through `x0_pred`
   - finite loss
   - memory/throughput check on the target GPU
5. Keep the existing guard's warning until this path is validated; then change
   the warning to “using pixel fallback” rather than removing it.

Trade-off: slower and more VRAM than a true latent metric, but well-defined.

### Route C — VAE decoder feature loss

**Effort:** 1–2 weeks, research-flavored.
Use intermediate features of the Ideogram/FLUX.2 VAE decoder as the perceptual
target (LPL-style). Avoids the E-LatentLPIPS checkpoint mismatch. Requires
instrumenting decoder layers, choosing layers/weights, and validating quality.
Best long-term quality/cost trade-off if you want to invest.

### Route D — train/calibrate an Ideogram 4 latent metric

**Effort:** weeks + paired data. Train a 32ch metric, or a small projection from
Ideogram latents into FLUX metric space calibrated against pixel LPIPS. Not a
quick fix.

---

## Recommendation

1. **Fix Bug 1 first** (loader API). It is small, unblocks everything, and is
   currently invisible to the test suite.
2. Choose:
   - **Route B** if the goal is a defensible perceptual loss for Ideogram 4.
   - **Route A** if speed matters and you accept an experimental approximation.
3. Do not simply delete the `ideogram4` guard and set a weight. The current
   warning is accurate until a validated path exists.

Suggested order:

1. constructor fix + stub test (hours)
2. Route B (or A) implementation (~1–2 days)
3. unit/numerical tests (~0.5 day)
4. short real training smoke + A/B (~1 day)
5. only then update guard, audit, docs, examples

---

## Validation gates (for either route)

- Identical latents/images → loss ≈ 0.
- Loss increases monotonically with added noise.
- Gradients finite, nonzero, and flow back to `x0_pred` / LoRA parameters.
- Ranking correlation against pixel LPIPS on 50–100 real Ideogram 4 image pairs
  (Spearman > ~0.7 would justify the latent approximation, if using Route A).
- 50–100 step smoke run:
  - no NaNs/Infs
  - loss magnitude comparable to the diffusion loss
  - samples do not regress
  - memory fits the target GPU (24 GB class)
- A/B with weight `0` vs `0.01–0.05`; keep the feature opt-in until it wins.

---

## Files / symbols to touch

| Area | File | Notes |
|---|---|---|
| latent guard | `toolkit/latent_perceptual.py` | remove `ideogram4` only after validation |
| latent loss | `extensions_built_in/sd_trainer/SDTrainer.py:960` | loader, x0, unpack, normalization |
| model-aware decode | `SDTrainer.py:411` | already handles Ideogram 4 |
| cache priming | `SDTrainer.py:224` | decoder checkpointing, round-trip |
| Ideogram model | `extensions_built_in/diffusion_models/ideogram4/ideogram4.py` | add `latents_to_metric_space()` / packing helpers |
| packing | `extensions_built_in/diffusion_models/ideogram4/src/pipeline.py:80,91` | `patchify_latents` / `unpatchify_latents` |
| latent norm | `extensions_built_in/diffusion_models/ideogram4/src/latent_norm.py:268` | 128 shift/scale values |
| shared VAE | `toolkit/models/v2/vae/flux2_kl.py:1-8,393-460` | 32ch, 2×2 pixel shuffle, BatchNorm |
| config | `toolkit/config_modules.py:497` | global latent perceptual fields |
| dataset overrides | `toolkit/config_modules.py:1248` | per-dataset latent fields |
| startup warning | `jobs/process/BaseSDTrainProcess.py:229` | arch + package checks |
| UI audit | `ui/src/app/jobs/new/audit.ts:54,701` | `train.latent_perceptual.unsupported_arch` |
| UI controls | `ui/src/components/AuxiliaryLossSettings.tsx`, `DatasetTrainingSection.tsx` | weight/range inputs |
| examples | `config/examples/train_lora_ideogram4_*_24gb.yaml` | currently `0.0` |
| tests | `testing/test_latent_perceptual.py`, `testing/audit.test.ts` | guard tests only; no loader test yet |
| dependencies | `requirements_base.txt:27,46` | `lpips` installed; `elatentlpips` commented out |

---

## Resume checklist for a later session

```bash
cd /workspace/custom_aitk/repo-dev
git status --short
git log -1 --oneline

# inspect current guard and loss
sed -n '1,40p' toolkit/latent_perceptual.py
sed -n '960,1080p' extensions_built_in/sd_trainer/SDTrainer.py

# current tests
.venv/bin/python testing/test_latent_perceptual.py
```

Then decide:

- [ ] Fix `ELatentLPIPS(model_type=...)` → `ELatentLPIPS(encoder=..., augment=None)`
- [ ] Add a loader/stub test so the bug cannot regress
- [ ] Choose Route A or Route B
- [ ] Add packing/normalization round-trip tests
- [ ] Run a short real Ideogram 4 smoke test
- [ ] Only then remove the guard and update UI/audit/docs

---

## Reference facts / external pointers

- E-LatentLPIPS models: 4ch for SD1.5/SD2.1/SDXL; 16ch for SD3 and FLUX.1.
  There is no 32ch checkpoint.
  <https://github.com/mingukkang/elatentlpips>
- `ELatentLPIPS` constructor and `forward(normalize=...)` semantics:
  <https://github.com/mingukkang/elatentlpips/blob/main/elatentlpips/elatentlpips.py>
- README normalization note: use `normalize=True` when latents are not already
  normalized by `vae.config.scaling_factor` / `vae.config.shift_factor`.
- PyPI releases checked: `0.1` and `0.2`. Both use the `encoder=` API, not
  `model_type=`.
- License: E-LatentLPIPS is **CC-BY-NC**; check whether that is acceptable for
  the intended use before shipping it.
- FLUX.2 uses a new 32-channel VAE (128 channels after 2×2 patchify).
  Ideogram 4 uses the same 32-channel VAE architecture (reportedly the FLUX.2
  VAE checkpoint); packing and normalization stay per-model. Verify this against
  the actual Ideogram 4 checkpoint before relying on weight-level compatibility.
- Ideogram 4 architecture notes:
  <https://github.com/ideogram-oss/ideogram4/blob/main/docs/model_architecture.md>
  (`latent channels: 32 × 2² = 128`)
- FLUX.2 VAE discussion:
  <https://bfl.ai/research/representation-comparison>
- The Buffalo fork never solved this: its latent perceptual path also truncates
  32→16 and calls the FLUX metric with `normalize=False`.

---

## One-line conclusion

**Pixel-space perceptual training already works on Ideogram 4. The latent
perceptual loss is currently disabled for good reason, and the loader is also
broken for every arch. It can be made to run in a couple of days, but a
trustworthy Ideogram 4 perceptual loss needs pixel LPIPS or a new/adapted metric.
**
