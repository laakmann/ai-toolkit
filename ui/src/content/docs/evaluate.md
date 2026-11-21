---
title: Evaluating checkpoints against dataset images
summary: The Evaluate workspace turns a job's dataset into a prompt/checkpoint test bench, saves every result outside the dataset, and lets you compare, batch, and promote the useful ones.
tags: [evaluate, checkpoints, datasets, ideogram]
order: 45
---

The **Evaluate** tab answers a different question from the training samples: *how does this checkpoint interpret this image's prompt and aspect ratio?* It browses the images a job was trained on, uses their captions as prompts, and saves each generated result with its full request.

## Pick a job, a dataset, or just the base model

Choose a training job at the top, or open **Datasets** to browse dataset-first. The dataset browser lists each dataset with the training jobs that used it and any saved base-model contexts.

For a training job the page reads its config and derives:

- the base model and quantization,
- the job's datasets, caption extension, and dataset-level trigger words,
- the saved checkpoints, labelled by step (`Step 4,000`), not by filename,
- the base LoRA, if the job started from one.

A dataset with no job can still be evaluated against a base model. Pick an architecture and optional base-model path, and Evaluate creates a saved **dataset + base-model context** under `DATA_ROOT/evaluations/<name>__<id>/`. That context behaves like a job: it keeps its own results, reopens from the context selector, and never enters the training queue or Jobs table. Delete it from the Datasets browser when you no longer need it.

The checkpoint selector is separate from the context selector, so comparing `Step 2,000` against `Step 4,000` is one dropdown change. Batch mode can select several checkpoints at once. For a job context, **Edit job** opens `/jobs/new?id=…` in a new tab; the base-model context links to its dataset instead.

## Search and tested status

The image browser searches both captions and filenames. Ideogram JSON captions are flattened to their human-readable descriptions for search; bbox coordinates are ignored. Use the scope control to search only prompts or only filenames.

Each card shows:

- the target size and aspect ratio,
- how many runs it has and the last evaluated date,
- a **mod** marker when at least one run used a prompt different from the caption.

Filters cover **All**, **Untested**, **Tested**, and **Modified**. The default sort is last evaluated, followed by never-tested images. The caption index is cached for a minute; **Refresh** rebuilds it immediately.

## Prompt, trigger, and size

The prompt starts as the image's caption. **Reset** restores it; editing it marks the run **modified** instead of silently pretending it is still the caption.

When the job or dataset has a trigger word, the prompt panel shows a trigger mode. **AITK (add if missing)** matches the trainer's non-regularization captions: it replaces `[name]` / `[trigger]`, then prepends the trigger if the prompt does not already contain it. **Tokens only** keeps the old replacement-only behavior, and **Off** sends the prompt exactly as written. Dataset-level triggers win over the job-level trigger. The trigger mode and word are saved with the run.

Size defaults to **Aspect** at **1 megapixel**. The megapixel field accepts values such as `2` or `4`, with quick presets, and keeps the target aspect ratio while staying near that pixel area. The generated size is rounded to the model's bucket multiple: 16 for Ideogram 4 and most models, 32 for architectures such as Anima, Chroma, Qwen-Image, Nucleus, LTX2, and Wan2.2-5B. The panel shows the target and generated ratio using the same format, plus a small warning if rounding had to adjust the ratio.

**Exact** uses the target's own dimensions rounded down to that model multiple — for example, a 1535×1023 target becomes 1520×1008 on Ideogram 4. Editing width or height switches to **Custom**; **Reset to target aspect** returns to the aspect-preserving mode.

Steps, guidance, negative prompt, and seed come from the job's sample config, and can be overridden. A seed of `-1` is resolved by the engine and saved with the result.

## Where results live

Evaluation outputs are intentionally outside the dataset:

```text
<DATA_ROOT>/evaluations/<job-name>__<job-id>/runs/<timestamp>_<id>/
  image.png
  prompt.txt
  source-prompt.txt   # only when the prompt differs from the caption
  settings.json
```

`prompt.txt` is the exact prompt sent to the engine. `settings.json` holds everything else separately: source image, checkpoint step, model and LoRAs, size, steps, guidance, seed, resolved result dimensions, generation time, trigger mode/word, hashes, the parent run for a repeated modified prompt, and any dataset promotions. Base-model contexts use the same layout under their own `<name>__<id>` folder.

Results survive restarts and are loaded from the server, not from browser memory. Selecting a run from the history strip, the History panel, or Activity → Recently completed also loads the prompt and sampling settings that produced it. **Use settings** re-applies a run after you have edited the form.

The prompt panel marks the state explicitly: **caption** means the text still matches the target image, **modified from caption** means it differs, and **edited since run** means it has been changed again after loading a historical run. The panel gets an amber border while dirty, and a **loaded from run** chip names the checkpoint and seed. Selecting another run asks before replacing prompt/settings that are not part of the currently loaded run.

## Comparison

- **Side by side** puts the target and result next to each other.
- **Overlay** uses a draggable divider so composition differences are obvious. Drag on the image or use the slider; the divider always covers the same frame as both images.
- **Target** / **Result** show one pane.
- The maximize button opens either image in a full-resolution zoom/pan viewer.

Every mode sizes the image area to the largest frame that fits the actual pane, using the target's aspect ratio. The target fills that frame exactly and the result is drawn into the same box, so the two panes cannot drift apart or overflow onto the controls. Because generated sizes are rounded to the model's pixel multiple, a result whose ratio differs slightly from the target is cropped by a fraction of a percent in overlay mode rather than leaving a letterbox band.

If the target caption is Ideogram JSON, its bounding boxes can be shown over the target. The **Caption** tab is read-only: it shows the dataset caption, and **Use caption as prompt** is the only hand-off into the run.

Evaluate never writes to the dataset. **Edit prompt & boxes** (in the Caption tab, the comparison header, or the prompt panel) opens the same image and box editor as a **prompt draft**: the text and boxes you change there become this run's prompt, and the caption file next to the image is left untouched. The draft editor is labelled accordingly and its save action reads **Use in prompt**. To start from the caption, copy it in first with **Use caption as prompt**, then edit.

## Generate, queue, and activity

Clicking **Generate** adds the current image, prompt, checkpoint, and size to the queue. If the queue is idle it starts immediately; if a run is active, the new item is appended and the form stays editable so you can queue prompt variations while the current image finishes. The queue also accepts runs from checked images in the browser:

- one image × several checkpoints,
- several images × one checkpoint,
- each image using its own caption or trigger, or all images using the current prompt.

The **Activity** tab in the right sidebar is job/context-wide and does not depend on the selected image. It shows the queue with per-item step progress and generation time, plus the most recently completed runs for the whole context. A small dot on the Activity tab and counts on the queue/recent sections indicate new items or unread completions.

The queue is stored in the browser. Runs execute one at a time and are saved as they finish, so a closed tab pauses the queue rather than losing completed results. On return, a row that was mid-run is marked **interrupted** and can be retried. **Pause** stops after the current run, and **Cancel current** stops the active item without clearing the rest.

The **Repeat** action on a historical run opens the same queue with that run's prompt and settings, which is how a modified prompt is tested against a new checkpoint without retyping it.

Every completed run reports the engine's generation time in seconds. The engine measures around the sampling call, so this excludes the first-run model load/startup time. Timing appears on image-browser cards, run history, the image strip, the comparison header, and Generate's result history.

## Using results as synthetic data

Select a result's **Dataset** action. The page copies the generated image into an existing or new dataset and writes the prompt as its caption. The caption extension defaults to JSON for structured Ideogram prompts and text otherwise.

The evaluation copy stays in place, so promoting an image never breaks the comparison history. The target image is not copied.
