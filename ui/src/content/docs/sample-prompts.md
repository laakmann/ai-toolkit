---
title: Sample prompts, slots, and previews
summary: Training samples are tied to a prompt slot, not to a position in a list. Why editing a prompt no longer relabels old images, when a change reaches a running trainer, and how to preview one prompt without resuming the job.
tags: [sampling, preview, training]
order: 40
---

The Samples tab is not just a gallery. It decides which prompt each column belongs to, keeps old images attached to the prompt that actually made them, and can render a prompt against a saved checkpoint without restarting training.

## Every prompt is a slot

Prompts live at `config.process[0].sample.samples`. Each entry now carries an opaque `id`:

```json
"sample": {
  "samples": [
    { "id": "smp_7f3a1c2d", "prompt": "a woman holding a coffee cup" },
    { "id": "smp_1b2c3d4e", "prompt": "a horse DJ at a night club" }
  ]
}
```

The ID is what keeps a column stable. Editing the text does not move it; reordering keeps both IDs; deleting one removes that slot from future rounds but leaves historical images where they are. IDs are never regenerated, and a job written before this change simply gets them the next time it is saved or launched.

For older jobs with existing sample files, the first ID assignment also writes a one-time `legacy_order` list: "the image at index 0 was made with this ID". Old files are never renamed, so that map is what keeps them in their original columns after a later reorder.

## Who remembers the prompt

Filenames still carry only `time_step_index`, which stops identifying a prompt as soon as the list changes. Two additive records fix that:

- **Round manifests** — after every `sample()` call the trainer writes `samples/.rounds/<round>.json` with the prompt, seed, size, step, sampler settings, and control images for each file. This is authoritative for new samples.
- **Run archives** — every run already writes `configs/<timestamp>.json`. For images that predate manifests, the viewer picks the archive whose `start_step` is the newest one at or before the image's step.

Resolution is manifest, then archive, then the current config. That last fallback is why an old folder with no archives still opens and looks approximately right. The viewer labels the first as **Prompt used** and shows **Current prompt** only when the saved prompt differs. A column with no image for a round renders as a blank cell, not a gap that shifts the rest of the row.

Round boundaries come from the files, not the current prompt count: a step change or an index reset starts a new round, so adding a prompt mid-run does not misalign earlier rows.

## Editing while training

**Samples → Edit Prompts** writes through `PUT /api/jobs/<id>/sample-prompts`. Saving reports one of two outcomes:

- **next sampling round** — the job is running, the text encoder is resident, and a hidden `.sample_config_reload` file tells the trainer to re-read the saved config at the end of the current step. No database migration is involved.
- **next run** — the job is stopped or queued, or the text encoder is unloaded/cached (`train.unload_text_encoder`, `train.cache_text_embeddings`). The config is saved immediately but prompts are pre-encoded, so they can only apply when the job resumes.

A sample scheduled earlier in the current step can still use the old prompts. Deletions never delete history; they only remove the slot from future rounds. Unsaved text is what the preview uses, so a prompt can be evaluated before saving.

## Preview without resuming

The Preview button on a row starts (or reuses) the resident inference engine on a GPU, loads the job's base model plus a saved LoRA checkpoint, and renders that one prompt. It works while the trainer is stopped and does not touch `samples/`.

What it can and cannot do:

- **Latest saved checkpoint by default.** A running job's in-flight weights are not readable; pick an earlier `.safetensors` from the dropdown or **Base model (no checkpoint)**.
- **Sampling-time LoRAs are included.** The preview loads the job's unconditional CFG LoRA (Ideogram 4) alongside the checkpoint, because the trainer keeps it on for the negative pass of every sample. Other training-only adapters, such as Z-Image Turbo's de-distill LoRA, stay off as they are during sampling.
- **LoRA-style jobs only.** A full fine-tune saves a full model, and an adapter/embedding-only run saves weights the engine does not load. Those jobs show an explanation and link to the Generate page.
- **Approximate, not byte-identical.** The job's sampler is requested where the architecture supports it, but a preview is an inference render, not a replay of the trainer's RNG state.
- **Never beside a trainer on the same GPU.** The engine joins that GPU's queue, so it starts after training releases the GPU. Pick a free GPU to preview immediately.
- **Not in the samples grid.** Results are copied to `<jobFolder>/previews/<preview_id>/` with a `metadata.json` beside them; earlier previews for the same prompt are listed in the modal.

## Rollback

Everything here is additive. An older build loads the config (extra `id`/`legacy_order` keys are ignored), lists the original files (`.rounds` is a hidden directory), trains and samples in the current order, and saves normally. It will not show historical prompt labels or previews, and if prompts were reordered its positional grid may look misaligned — but no file, job config, or database schema prevents it from running.
