# Job Sample Editing, History Alignment, and Preview

**Status:** Specification / approved plan, not implemented
**Date:** 2026-11-20
**Scope:** Training job sample prompts, sample history alignment, live prompt edits, and no-resume checkpoint preview

---

## 1. Problem

Sample prompts for a training job live in the job config:

```
config.process[0].sample.samples[]
```

Today:

- The Samples tab has no prompt editor. Editing prompts requires the full job editor (`/jobs/new?id=...`), and only when the job is not running.
- Sample images are associated with a prompt by **position only**. The Samples grid chunks a lexicographically sorted list of sample paths into rows of `sample.samples.length`.
- `SampleImageViewer` parses `{time}_{step}_{index}.ext` and labels the image using the **current** job config. After a prompt edit, historical images get the new prompt label.
- `first_sample` / `force_first_sample` is the only way to see edited prompts, and it requires resuming the trainer.
- The existing inference engine (`extensions_built_in/inference_engine`) can load a base model plus a saved training checkpoint as a LoRA. This is the natural mechanism for preview without resuming the trainer.
- `archive_run_config()` already writes `configs/<timestamp>.json` per run with `start_step`, and `ui/src/utils/configHistory.ts` already reconstructs run revisions. This can resolve the prompt actually used at a given sample step.

## 2. Requested behavior

From the planning discussion:

1. **Allow add/remove/reorder of sample prompts**, with stable identity so rows stay comparable across edits.
2. **Live edits while a job is running**, applied on the next sampling round.
3. **Historical samples show the prompt used at generation time**, not the current prompt, with fallback when no archive exists.
4. **Preview one prompt against the current saved checkpoint or the base/default model**, without resuming the whole job.
5. **Backwards compatible**: previously generated samples load in approximately their original order when their filenames follow the expected format.
6. **Rollback friendly**: reverting this change should let the old version load, list, train, and save the job without schema drift.

## 3. Goals

- Stable sample slots across text edits, add, remove, and reorder.
- A sample grid that aligns by slot identity, not by count.
- Prompt/settings history per generated sample.
- In-place prompt editing from the Samples tab.
- Live prompt reload for a running job (with a documented exception for unloaded text encoders).
- One-click preview using the existing inference engine.
- No renames of existing sample files.
- No required database schema change.
- Additive API changes only.

## 4. Non-goals / first-version limits

- **No full fine-tune preview through the engine.** Full-model checkpoints are not LoRA files. Show a clear message and link to the Generate page instead of guessing how to load them.
- **No custom embedding / ClipVision / ControlNet adapter preview.** Preview supports base model + LoRA checkpoints + control images. Other adapters are out of scope until the engine supports them.
- **Live reload is skipped when the text encoder is unloaded.** If `train.unload_text_encoder` or `train.cache_text_embeddings` is on, sample prompts are pre-encoded; edits are saved and apply on next resume, with a UI warning.
- **Preview uses the latest saved checkpoint.** It cannot read the in-flight weights of a running job.
- **Preview is not guaranteed byte-identical to a trainer sample.** Reuse the job's sampler where the engine supports it, and label the preview as an inference render.
- **Previews do not enter the Samples grid.** They live in `previews/` and appear in the preview modal / preview history.
- **No DB column.** The live-reload signal is a hidden flag file, not a Prisma field.

---

## 5. Design

### 5.1 Stable sample IDs

Add an optional `id` to each sample item:

```json
"sample": {
  "samples": [
    { "id": "smp_7f3a1c2d", "prompt": "..." }
  ]
}
```

Rules:

- IDs are opaque strings. Suggested form: `smp_` + 8 hex characters.
- Existing IDs are never regenerated.
- Missing IDs are assigned when a job is created, updated, or launched.
- Duplicate IDs are rejected at the API boundary.
- Removing a sample removes its slot from future rounds; historical images retain their slot in historical rows.
- Reordering preserves IDs.

Where IDs are assigned:

- `ui/src/app/jobs/new/jobConfig.ts` (client migration/defaults)
- `ui/src/app/api/jobs/route.ts` (create/update)
- `ui/cron/actions/startJob.ts` (launch-time normalization for older jobs)
- `ui/src/app/api/jobs/[jobID]/sample-prompts/route.ts` (edit API)

Python compatibility:

- `toolkit/config_modules.py` `SampleItem.__init__` adds `self.id = kwargs.get('id', None)`.
- Unknown fields must continue to be ignored by old versions.

### 5.2 One-time legacy slot map

Old images contain only a positional index. When IDs are first assigned to a job that already has sample files, write a one-time compatibility map into the sample config:

```json
"sample": {
  "legacy_order": ["smp_a...", "smp_b...", "..."]
}
```

- `legacy_order` is the ordered list of IDs at the moment IDs were first assigned.
- A legacy image at index `i` maps to `legacy_order[i]` when no manifest/archive ID exists.
- This keeps old rows in their original columns even if the user reorders prompts later.
- It is an additive config field; old code ignores it.
- If `legacy_order` is missing or shorter than the index, fall back to archive/current matching, then `legacy:<i>`.

### 5.3 Sample round manifests

After each `sample()` round, write an atomic manifest:

```
<save_root>/samples/.rounds/<round_id>.json
```

Example:

```json
{
  "version": 1,
  "round_id": "1763563000704_000004000",
  "job_name": "my_lora",
  "step": 4000,
  "created_at": "2026-11-20T12:34:56.789Z",
  "samples": [
    {
      "file": "1763563000704__000004000_0.jpg",
      "index": 0,
      "id": "smp_7f3a1c2d",
      "prompt": "a woman holding a coffee cup",
      "seed": 42,
      "width": 1024,
      "height": 1024,
      "negative_prompt": "",
      "guidance_scale": 4,
      "num_inference_steps": 30,
      "sigmas": null,
      "network_multiplier": 1.0,
      "num_frames": 1,
      "fps": 16,
      "duration": null
    }
  ]
}
```

Implementation details:

- Written by `BaseSDTrainProcess.sample()` after `sd.generate_images(...)`, in a `finally` block so partial rounds are still recorded.
- For each `GenerateImageConfig`, compute the output stem with `gen_config._get_path_no_ext(i)` and scan the sample folder for files matching that stem plus an extension. This handles:
  - `.jpg` → `.png` alpha promotion,
  - video `.webp` / `.mp4`,
  - audio extensions,
  - text samples (`.txt`).
- Exclude the `.txt` prompt sidecar when a media file with the same stem exists.
- Atomic write: temp file + `os.replace`.
- `round_id` must be unique. Suggested: `f"{int(time.time() * 1000)}_{step}"`, with a numeric suffix if the path already exists.
- `.rounds/` starts with a dot, so existing sample-folder walkers that skip hidden directories or only accept files will ignore it.
- Also exclude `.rounds` from sample ZIP generation.

### 5.4 Prompt editing API

New endpoint:

```
PUT /api/jobs/[jobID]/sample-prompts
```

Request:

```json
{
  "samples": [
    { "id": "smp_...", "prompt": "...", "width": 1024, "height": 1024 },
    { "prompt": "new sample without an id yet" }
  ]
}
```

Server behavior:

1. Load the job.
2. Verify `job_type === 'train'` and that the process has a sample config.
3. Validate sample objects and unique IDs.
4. Assign IDs to new samples.
5. If this is the first ID assignment for a job with existing sample files, populate `sample.legacy_order`.
6. Replace `config.process[0].sample.samples`.
7. **Delete `config.process[0].sample.prompts`** if present. Do not keep two sources of truth: old `migrateJobConfig` treats a non-empty `prompts` array as authoritative and would overwrite `samples` on rollback.
8. Write the updated `job_config` to SQLite.
9. If the job is running and the text encoder is resident, write the live-reload flag file.
10. Return:

```json
{
  "applied": "next_step" | "next_run",
  "live_reload": true,
  "warnings": ["Text encoder is unloaded; changes apply on the next resume."]
}
```

`applied` semantics:

- `next_step`: job is running, text encoder is resident, reload flag written.
- `next_run`: job is stopped/queued/completed/error, or the text encoder is unloaded/cached.

### 5.5 Live reload without a DB column

Use a hidden flag file in the job folder:

```
<trainingFolder>/<job.name>/.sample_config_reload
```

Why not a DB column:

- No Prisma schema migration.
- No column for an older `prisma db push` to reconcile/drop on rollback.
- Old code ignores unknown hidden files.

Trainer behavior:

- Add `maybe_reload_sample_config()` to `DiffusionTrainer`.
- Call it from `end_step_hook()` before `maybe_save()` / `maybe_sample()`.
- If not `is_ui_trainer`, do nothing.
- If the flag file exists:
  1. Read `job_config` from SQLite.
  2. Parse `config.process[0].sample` into `SampleConfig`.
  3. Assign `self.sample_config = new_config`.
  4. If `self.sd.sample_prompts_cache is not None`, rebuild it via `cache_sample_prompts()`.
  5. Delete the flag file only after success.
  6. Log the reload.
- If reload fails, leave the flag for a retry and log the error.

Ordering: `end_step_hook()` of step N runs before step N+1 begins, so a scheduled sample at step N+1 sees the new prompts. A scheduled sample earlier in step N may still use the old prompts; document this as “next sampling round”.

Text encoder exception:

- The UI checks `train.unload_text_encoder` and `train.cache_text_embeddings`.
- If either is true, do not write the flag and return `applied: 'next_run'` with a warning.
- The trainer never has to recover an unloaded text encoder just to reload prompts.

Stale flag handling:

- If the job is stopped/queued, the flag is not needed; next launch reads the updated `job_config`.
- `startJob.ts` or the trainer’s startup path may delete a stale `.sample_config_reload` file. Deleting it is safe because the saved config is already current.

### 5.6 Historical prompt/settings resolution

Resolution order for a sample image:

1. **Manifest entry** for the round (`samples/.rounds/*.json`) — authoritative for new samples.
2. **Config archive** for the image's step — for older samples:
   - Read only `configs/*.json` archives, not training logs, to keep this cheap.
   - Archive shape: `{ created_at, job_name, process_name, start_step, configured_steps, config }`.
   - For image step `S`, choose the archive with the greatest `start_step <= S`.
   - If no archive qualifies, use the earliest archive or the current config.
   - Resolve the historical sample by ID first, then prompt match, then index.
3. **Current job config** — final fallback.

New helper: `ui/src/server/sampleHistory.ts`

- Lists and parses `configs/*.json` for a job folder.
- Caches by directory/file mtime so the 5-second sample poll does not reparse constantly.
- Handles `first_sample` as best-effort: for step 0, if a `first_sample` config exists, it may have been the baseline config. Filenames cannot distinguish `first_sample` from `sample` at step 0, so fall back to the regular `sample` config when uncertain.
- Handles legacy `prompts: string[]` by converting to sample descriptors in memory.
- Never modifies archives.

### 5.7 Sample descriptors and round alignment

Extend `GET /api/jobs/[jobID]/samples`.

Keep the existing field for compatibility:

```json
{
  "samples": ["/abs/path/176...__000004000_0.jpg"],
  "rounds": [
    {
      "id": "1763563000704_000004000",
      "step": 4000,
      "createdAt": "2026-11-20T12:34:56.789Z",
      "slots": [
        {
          "key": "smp_7f3a1c2d",
          "id": "smp_7f3a1c2d",
          "index": 0,
          "path": "/abs/path/176...__000004000_0.jpg",
          "filename": "176...__000004000_0.jpg",
          "sample": {
            "id": "smp_7f3a1c2d",
            "prompt": "a woman holding a coffee cup",
            "width": 1024,
            "height": 1024,
            "seed": 42,
            "neg": "",
            "guidance_scale": 4,
            "sample_steps": 30
          }
        }
      ]
    }
  ]
}
```

Slots may omit `path` when a round has no image for that column; the UI renders a blank cell.

Add a pure helper: `ui/src/utils/sampleRounds.ts`

Responsibilities:

- Parse filenames:
  - Accept `1763563000704__000004000_0.jpg` (double underscore).
  - Accept single-underscore variants.
  - Strip extension; split on `_`; filter empty parts.
  - Map `time = parts[0]`, `step = parts[1]`, `index = parts[2]`.
- Sort numerically by `time`, then `step`, then `index`.
  - This is better than the current lexical sort, which puts `_10` before `_2`.
- Group rounds:
  - Start a new round when `step` changes or `index <= previousIndex`.
  - This reconstructs rounds even when the prompt count changed between rounds.
  - If index 0 was deleted, an index reset still starts a new round.
- Align slots:
  - Primary key: `id`.
  - Legacy key: `legacy_order[index]` when available.
  - Then archive/current sample by index.
  - Final fallback: `legacy:<index>`.
- Column order:
  - Current config order first.
  - Historical orphan slots appended in first-seen order.
- Unrecognized filename format: treat each file as its own single-slot round or group by mtime; never crash.

UI changes:

- `ui/src/hooks/useSampleImages.tsx`: fetch `rounds` in addition to paths; keep paths for consumers that still need them.
- `ui/src/components/SampleImages.tsx`:
  - Render rounds instead of fixed-size chunks.
  - Compute a stable column list from current samples plus historical orphans.
  - Render blanks for missing slots.
  - Add an “Edit Prompts” action to `SampleImagesMenu`.
- `ui/src/components/SampleImageViewer.tsx`:
  - Use the descriptor's historical sample for prompt, seed, dimensions, and control images.
  - Up/down moves to the same slot key in the adjacent round, not `±numSamples`.
  - Left/right moves across the current round's slots.
  - Show “Prompt used” and optionally “Current prompt” when they differ.
- Keep a fallback path that behaves like today if `rounds` is absent or empty.

### 5.8 Prompt editor UI

New component: `ui/src/components/SamplePromptEditor.tsx`

- Opened from the Samples tab.
- Rows:
  - Drag handle or up/down controls.
  - Prompt textarea.
  - Current effective width/height/seed summary.
  - Preview button.
  - Delete button.
- Add Sample button.
- Save calls the new API.
- Shows whether the change applies `next_step` or `next_run`.
- Warns when live reload is unavailable because the text encoder is unloaded.
- Warns that deleting a prompt does not delete historical images.
- Unsaved text is used for preview, so the user can evaluate before saving.

### 5.9 Preview modal

Preview reuses the resident inference engine.

Shared helpers:

- `ui/src/utils/inferenceEngine.ts`:
  - Extract the engine start/reuse logic currently in `ui/src/app/generate/page.tsx`.
  - Extract streaming/frame consumption.
  - Reused by both the Generate page and the preview modal.
- `ui/src/helpers/previewJob.ts`:
  - Build the engine model/sample payload from a job config.
  - Inputs: `jobConfig`, selected `SampleItem`, prompt text, checkpoint path or null.
  - Output:

```json
{
  "model": {
    "arch": "zimage",
    "name_or_path": "...",
    "quantize": true,
    "qtype": "convrot8",
    "loras": [{ "path": "/abs/checkpoint.safetensors", "strength": 1.0 }]
  },
  "sample": {
    "prompt": "...",
    "width": 1024,
    "height": 1024,
    "seed": 42,
    "negative_prompt": "",
    "guidance_scale": 4,
    "num_inference_steps": 30,
    "network_multiplier": 1.0,
    "sampler": "flowmatch"
  }
}
```

Payload rules:

- Copy model fields from `config.process[0].model`.
- Drop training-only keys:
  - `assistant_lora_path`
  - `inference_lora_path`
  - `lora_path` unless intentionally supported.
- Keep `unconditional_lora_path`. On Ideogram 4 it is not training-only: the
  pipeline switches it on for the negative CFG pass of every training sample,
  so a preview without it uses a different guidance baseline and is not
  comparable to the samples it is shown next to.
- Use `network.pretrained_lora_path` as a base LoRA when the user selects “Base model (no checkpoint)” and the training starts from it.
- Add the selected checkpoint under `loras` with strength from `sample.network_multiplier` (default `1.0`).
- Copy sample fields: width, height, seed, neg, guidance_scale, sample_steps, sigmas, network_multiplier, num_frames, fps, duration, ctrl images.
- Apply trigger-word injection matching Python:
  - Replace `[name]` and `[trigger]` with the trigger.
  - If the trigger is non-empty and absent, prepend it.
- Include `sampler` so the engine can pass it to `generate_images` where supported. Extend the engine request handling to pop `sampler` from the sample payload and pass it through; omit it for archs that do not use it.

Checkpoint selection:

- List `.safetensors` files in the job folder.
- Default to the highest 9-digit step.
- Prefer `<job>_<step>.safetensors`; also accept `<job>_LoRA_<step>.safetensors`.
- Offer “Base model (no checkpoint)”.
- If the job has no `network` block (full fine-tune), disable preview with an explanation and a link to `/generate`.

Preview flow in the modal:

1. User clicks Preview on a row.
2. Modal shows:
   - prompt text from the editor,
   - checkpoint dropdown,
   - GPU dropdown (`useGPUInfo`),
   - sample settings summary,
   - last training sample for the same slot, if available.
3. If no engine is running:
   - Create/reuse `inference_engine_gpu<id>` as `job_type: 'inference'`.
   - Start its queue.
   - Poll `/api/inference/status?job=<id>` until ready, with progress.
4. POST to `/api/inference/generate` and consume frames.
5. Persist the result:

```
<jobFolder>/previews/<preview_id>/
  <sampleId-or-index>.<ext>
  metadata.json
```

`metadata.json` records prompt, sample ID, checkpoint path/step, seed, dimensions, settings, engine request ID, created time.

6. Display the result next to the last training sample for that slot.
7. Do not add previews to `samples/` or to the grid.

Persistence API:

```
POST /api/jobs/[jobID]/previews
body: {
  sourcePath,          // engine output path
  sampleId,
  index,
  prompt,
  checkpoint,
  checkpointStep,
  settings,
  requestId
}
```

- Validate that `sourcePath` is under an inference job's `outputs/` root before copying.
- Copy, do not move.
- Write metadata atomically.
- Return the persisted path and a URL usable by the UI.

GPU behavior:

- Default to the job's GPU when the job is stopped/completed.
- When the job is running, suggest a free GPU.
- If all GPUs are busy, the engine queues behind training; show that clearly.
- Never load the preview model alongside a running trainer on the same GPU.

### 5.10 README / hub widget compatibility

`BaseSDTrainProcess._generate_readme()` currently regex-matches `__(\d+)_(\d+)\.jpg$` and maps the index to `self.sample_config.prompts`.

Update it to:

- Prefer the latest round manifest for the final step.
- Map files to prompts by sample ID when available.
- Fall back to the current positional behavior for old rounds.

This is not required for core functionality, but prevents uploaded README widgets from mislabeling prompts after reordering.

---

## 6. Backwards compatibility

### 6.1 Existing sample files

Guarantee: existing sample folders load in approximately their original order.

- No renaming, moving, or rewriting existing files.
- Parse `{time}_{step}_{index}.ext`.
- Sort numerically by time/step/index.
- Group rounds by step changes and index resets.
- Resolve prompt/settings from archives when available; otherwise current config.
- Missing files create gaps, not crashes.
- Unrecognized formats fall back to per-file or mtime ordering.

### 6.2 Existing jobs

- `id` is optional in Python and TypeScript.
- `legacy_order` is optional.
- IDs are assigned on the next UI save/launch.
- Old UI prompt edits preserve existing IDs because they use nested config paths.
- Old UI add/remove preserves existing objects; newly added entries have no ID until the new version assigns one.
- Old UI `migrateJobConfig` must not find a legacy `prompts` array. The edit API removes `prompts` when `samples` exists.

### 6.3 Existing API consumers

- `GET /api/jobs/[jobID]/samples` keeps `samples: string[]`.
- `rounds` is additive.
- New endpoints are unused by old clients.
- No existing endpoint changes shape in a breaking way.

### 6.4 No database schema changes

The live reload signal is a hidden flag file:

```
<trainingFolder>/<job.name>/.sample_config_reload
```

No Prisma model changes. No `db push` drift on rollback.

If a DB column is ever added later, note that SQLite extra columns generally do not break old reads, but an older `prisma db push` may try to reconcile them. Avoid unless necessary.

### 6.5 Rollback behavior

After reverting the commit, the old version should:

- Load the job config with extra `id` / `legacy_order` fields (ignored).
- List the original sample files (hidden `.rounds` ignored).
- Train and sample normally using the current `samples` order.
- Save the job without dropping IDs on existing rows when editing prompts inline.
- Ignore previews and manifests.
- Require no schema migration.

Expected degradation after rollback:

- The old Samples tab returns to positional chunking and may look misaligned if prompts were added/removed/reordered.
- Old trainer ignores IDs and manifests.
- Old UI cannot preview or show historical prompt labels.

### 6.6 Rollback smoke test

Add a fixture/test that:

1. Builds a job config with `samples[].id`, no `prompts`, a stale `.sample_config_reload` file, and a `.rounds` manifest.
2. Instantiates `SampleConfig` / `SampleItem` and confirms they parse and sample normally.
3. Confirms the old sample-folder walker ignores `.rounds` and lists the original media.
4. Confirms the project builds with no new Prisma column.

---

## 7. File map

### Python

- `toolkit/config_modules.py`
  - `SampleItem.id` and optional unknown-field tolerance.
- `jobs/process/BaseSDTrainProcess.py`
  - Write round manifests after `sample()`.
  - Prefer manifests in `_generate_readme()`.
- `extensions_built_in/sd_trainer/DiffusionTrainer.py`
  - `maybe_reload_sample_config()` file-flag handling.
  - Call from `end_step_hook()`.
- `extensions_built_in/inference_engine/engine.py`
  - Optional: accept `sampler` in the sample payload and pass to `generate_images`.
- `testing/test_sample_rounds.py` (new)
- `testing/test_job_flags.py`
  - Add reload-flag tests if the file flag helper is placed near the existing flag code.
- `testing/test_inference_engine.py`
  - Extend if `sampler` support is added.

### TypeScript / UI

- `ui/src/types.ts`
  - `SampleItem.id?`
  - `SampleConfig.legacy_order?`
  - Round/slot descriptor types.
- `ui/src/app/api/jobs/route.ts`
  - Ensure IDs on create/update.
- `ui/src/app/api/jobs/[jobID]/sample-prompts/route.ts` (new)
  - PUT handler.
- `ui/src/app/api/jobs/[jobID]/samples/route.ts`
  - Add `rounds` descriptors.
- `ui/src/app/api/jobs/[jobID]/previews/route.ts` (new)
  - Persist preview results; optionally list preview history.
- `ui/src/server/sampleHistory.ts` (new)
  - Read `configs/*.json`, resolve per-step samples, cache by mtime.
- `ui/src/utils/sampleRounds.ts` (new)
  - Filename parsing, round grouping, slot alignment.
- `ui/src/utils/inferenceEngine.ts` (new)
  - Shared engine start/reuse/stream helpers extracted from the Generate page.
- `ui/src/helpers/previewJob.ts` (new)
  - Build engine request from job config.
- `ui/src/app/jobs/new/jobConfig.ts`
  - `ensureSampleIds` in migration/defaults.
- `ui/cron/actions/startJob.ts`
  - Normalize IDs and legacy order before writing `.job_config.json`.
- `ui/src/hooks/useSampleImages.tsx`
  - Return rounds plus paths.
- `ui/src/components/SampleImages.tsx`
  - Round-based grid, blanks, Edit Prompts menu item.
- `ui/src/components/SampleImageViewer.tsx`
  - Historical sample display and slot-key navigation.
- `ui/src/components/SamplePromptEditor.tsx` (new)
- `ui/src/components/SamplePreviewModal.tsx` (new) or integrated preview panel.
- `ui/src/app/generate/page.tsx`
  - Consume extracted inference helpers.
- `ui/src/app/api/zip/route.ts`
  - Exclude `.rounds` from sample ZIPs.

### Tests

- `testing/sampleRounds.test.ts` (new)
- `testing/previewPayload.test.ts` (new)
- `testing/sampleHistory.test.ts` (new, optional)
- Existing config-history tests remain unchanged.

### Docs / changelog

- `ui/src/content/docs/sample-prompts.md` (new)
  - Explain slots/IDs, add/remove/reorder behavior, historical labels, live reload, preview limits.
- `ui/src/changelog/entries.ts`
  - Add a highlight when implemented.
- Run:
  ```bash
  python scripts/generate_changelog.py
  python scripts/generate_changelog.py --check --strict
  ```

---

## 8. Implementation phases

### Phase 1 — Identity and manifests

- Add `SampleItem.id` and `legacy_order`.
- Assign IDs on job create/update/launch.
- Write round manifests from `sample()`.
- Add `sampleRounds` parsing/alignment helper with tests.
- Verify old sample folders render in approximate order.

### Phase 2 — Edit API and live reload

- Add `PUT /sample-prompts`.
- Remove legacy `prompts` when `samples` exists.
- Add hidden `.sample_config_reload` flag.
- Add `maybe_reload_sample_config()` to `DiffusionTrainer`.
- Add `SamplePromptEditor` with add/remove/reorder.
- Add live/next-run messaging and text-encoder warning.

### Phase 3 — Historical labels and aligned grid

- Add `sampleHistory.ts`.
- Extend `/samples` with `rounds`.
- Update `SampleImages` and `SampleImageViewer`.
- Add archive fallback and legacy `legacy_order` mapping.
- Update README widget mapping.

### Phase 4 — Preview

- Extract inference-engine helpers.
- Add `previewJob` payload builder.
- Add preview modal with checkpoint and GPU selection.
- Add preview persistence API and metadata.
- Compare preview against the last training sample for the slot.

### Phase 5 — Compatibility hardening and docs

- Rollback smoke test.
- Legacy fixture tests.
- ZIP exclusion.
- Docs article and changelog.
- Manual test: old sample folder, old job config, running-job edit, stopped-job edit, preview base/checkpoint.

---

## 9. Acceptance criteria

### Editing

- Editing one prompt's text does not move any other sample's column.
- Adding a prompt creates a new column appearing from the next round onward.
- Removing a prompt removes it from future rounds; historical rows keep the old column.
- Reordering prompts reorders future rows and keeps historical rows mapped by ID.
- Saving while a job is running applies on the next sampling round when the text encoder is resident.
- Saving while a job is running with an unloaded/cached text encoder saves the config and clearly reports “next resume”.
- Saving while stopped applies on the next run.

### History

- New samples show the exact prompt/settings from their manifest.
- Old samples show the prompt from the config archive for their step when available.
- If no archive exists, old samples fall back to the current prompt without crashing.
- Rows align by ID; missing slots render as blanks.
- Old sample folders with expected filenames load in approximately original order.

### Preview

- Preview works without resuming the trainer.
- Preview defaults to the latest saved checkpoint.
- Preview can use the base model when no checkpoint is selected.
- Preview uses the same prompt text currently in the editor, even if unsaved.
- Preview does not add files to `samples/`.
- Preview uses a free GPU or queues; it does not load alongside a trainer on the same GPU.

### Compatibility

- Existing sample files are not renamed or moved.
- Existing API `samples: string[]` remains.
- Old jobs without IDs still load and sample.
- No Prisma schema change is required.
- Reverting to the previous commit can load, list, train, and save the job.

---

## 10. Key edge cases

- **More than 9 prompts:** numeric sorting fixes lexical `_10` vs `_2` ordering.
- **Missing index 0 in a round:** an index reset still starts a new round.
- **Multiple rounds at the same step:** grouping by index reset separates them.
- **Prompt count changes between rounds:** round boundaries come from index resets, not the current count.
- **Prompt text edited while a job runs:** manifest and per-step archives prevent relabeling old rows.
- **Job stopped between edit and sample:** next launch reads updated `job_config`; stale reload flag is harmless.
- **Text encoder unloaded/cached:** edits saved, live reload skipped, warning shown.
- **Full fine-tune checkpoint:** preview disabled with a clear explanation.
- **Adapter/embedding/ClipVision job:** preview limited; link out or explain.
- **Deleted sample files:** gaps preserved; no crash.
- **Unrecognized old filenames:** per-file or mtime fallback.
- **Windows paths:** use the existing path handling patterns; sample descriptors use absolute paths like the current route.
- **ZIP download:** exclude hidden `.rounds` (and existing hidden `.thumbs` / `.tmp` behavior should be reviewed).
- **Concurrent DB access:** use existing retry helpers; read `job_config` once per reload.

---

## 11. Open assumptions

- The user primarily trains LoRA-style jobs; full fine-tune preview is explicitly out of scope.
- The inference engine is available and the user can select a GPU that is not occupied by training.
- `configs/*.json` archives exist for most historical runs; when they do not, current-config fallback is acceptable.
- Tiny visual differences between trainer samples and engine preview are acceptable as long as the preview is representative.
- No database schema change is preferable to a `reload_sample_config` column.

---

## 12. Reference implementation notes

### Existing sample filename

`BaseSDTrainProcess.sample()` builds:

```python
step_num = f"_{str(step).zfill(9)}"
filename = f"[time]_{step_num}_[count].{self.sample_config.ext}"
```

Example:

```
1763563000704__000004000_0.jpg
```

`[time]` is milliseconds since epoch and is currently regenerated per image by `GenerateImageConfig.save_image()`. Do not change filenames; the manifest supplies round identity.

### Existing sample grid

`ui/src/components/SampleImages.tsx`:

- `numSamples = max(numPrompts, samples.length, 1)`
- Rows are `sampleImages.slice(i, i + numSamples)`.

This is the behavior being replaced by round descriptors, with a fallback.

### Existing viewer parsing

`ui/src/components/SampleImageViewer.tsx`:

- Splits filename without extension on `_`, filters empties.
- `step = parts[1]`, `promptIdx = parts[2]`.
- Labels the image with `sampleConfig.samples[promptIdx]`.

This is the source of the “historical images get the new prompt” bug.

### Existing config history

`extensions_built_in/sd_trainer/BaseSDTrainProcess.archive_run_config()` writes:

```
<save_root>/configs/<YYYYMMDD-HHMMSS-microseconds>.json
```

Payload includes `created_at`, `job_name`, `process_name`, `start_step`, `configured_steps`, `config`.

`ui/src/utils/configHistory.ts` already reconstructs revisions from archives/logs. The sample-history helper should use archives only for cheap per-step lookup.

### Existing inference engine

- Resident job: `extensions_built_in/inference_engine/InferenceEngine.py`.
- Engine: `extensions_built_in/inference_engine/engine.py`.
- HTTP surface: `extensions_built_in/inference_engine/server.py`.
- UI proxy: `ui/src/app/api/inference/[...path]/route.ts`.
- Engine jobs are named `inference_engine_gpu<id>` and are `job_type: 'inference'`.
- Engine outputs live under the inference job folder's `outputs/` and are served through `/api/inference/outputs/...`.
- `GenerationJob.results` includes `path` and `relpath` per result.
- The engine already supports `loras` and control images.

### Existing job flags

`DiffusionTrainer` handles `stop`, `return_to_queue`, `save_now`, and `sample_now` via DB flags. The live prompt reload deliberately uses a filesystem flag instead to avoid a schema change; follow the same “clear only after success” principle.
