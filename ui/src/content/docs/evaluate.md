---
title: Evaluating checkpoints against dataset images
summary: The Evaluate workspace turns a job's dataset into a prompt/checkpoint test bench, saves every result outside the dataset, and lets you compare, batch, and promote the useful ones.
tags: [evaluate, checkpoints, datasets, ideogram]
order: 45
---

The **Evaluate** tab answers a different question from the training samples: *how does this checkpoint interpret this image's prompt and aspect ratio?* It browses the images a job was trained on, uses their captions as prompts, and saves each generated result with its full request.

## Pick a job, not a loose file

Choose a training job at the top. The page reads that job's config and derives:

- the base model and quantization,
- the job's datasets and caption extension,
- the saved checkpoints, labelled by step (`Step 4,000`), not by filename,
- the base LoRA, if the job started from one.

The checkpoint selector is separate from the job selector, so comparing `Step 2,000` against `Step 4,000` is one dropdown change. Batch mode can select several checkpoints at once.

## Search and tested status

The image browser searches both captions and filenames. Ideogram JSON captions are flattened to their human-readable descriptions for search; bbox coordinates are ignored. Use the scope control to search only prompts or only filenames.

Each card shows:

- the target size and aspect ratio,
- how many runs it has and the last evaluated date,
- a **mod** marker when at least one run used a prompt different from the caption.

Filters cover **All**, **Untested**, **Tested**, and **Modified**. The default sort is last evaluated, followed by never-tested images. The caption index is cached for a minute; **Refresh** rebuilds it immediately.

## Prompt and size

The prompt starts as the image's caption. **Reset** restores it; editing it marks the run **modified** instead of silently pretending it is still the caption.

Size defaults to **Match aspect at ~1 MP**. The target's aspect ratio is preserved, which matters because composition prompts are interpreted differently at 3:2 and 1:1, while keeping generation fast. **Exact** uses the target's own dimensions rounded down to the model's required multiple. Ideogram 4 rounds to 16, so a 1535×1023 target becomes 1520×1008.

Steps, guidance, negative prompt, and seed come from the job's sample config, and can be overridden. A seed of `-1` is resolved by the engine and saved with the result.

## Where results live

Evaluation outputs are intentionally outside the dataset:

```text
<DATA_ROOT>/evaluations/<job-name>__<job-id>/runs/<timestamp>_<id>/
  image.png
  prompt.txt
  source-prompt.txt   # only when the prompt differs from the caption
  settings.json
  promotion.json      # optional, written when copied to a dataset
```

`prompt.txt` is the exact prompt sent to the engine. `settings.json` holds everything else separately: source image, checkpoint step, model and LoRAs, size, steps, guidance, seed, resolved result dimensions, hashes, and the parent run for a repeated modified prompt.

Results survive restarts and are loaded from the server, not from browser memory. The history strip under the comparison selects older runs; **Use settings** loads one back into the form.

## Comparison

- **Side by side** puts the target and result next to each other.
- **Overlay** uses a draggable divider so composition differences are obvious.
- **Target** / **Result** show one pane.
- The maximize button opens either image in a full-resolution zoom/pan viewer.

If the target caption is Ideogram JSON, its bounding boxes can be shown over the target. The **Caption** tab is a separate mode: it shows the dataset caption and opens the existing box editor only when you choose **Edit caption & boxes**. Saving there writes the dataset caption; it does not silently change the run prompt. **Use as prompt** is the explicit hand-off.

## Batches

Queue runs from the current image or from checked images in the browser:

- one image × several checkpoints,
- several images × one checkpoint,
- each image using its own caption, or all images using the current prompt.

The queue is stored in the browser. Runs execute one at a time and are saved as they finish, so a closed tab pauses the queue rather than losing completed results. On return, a row that was mid-run is marked **interrupted** and can be retried. **Pause** stops after the current run.

The **Repeat** action on a historical run opens the same queue with that run's prompt and settings, which is how a modified prompt is tested against a new checkpoint without retyping it.

## Using results as synthetic data

Select a result's **Dataset** action. The page copies the generated image into an existing or new dataset and writes the prompt as its caption. The caption extension defaults to JSON for structured Ideogram prompts and text otherwise.

The evaluation copy stays in place, so promoting an image never breaks the comparison history. The target image is not copied.
