---
title: Queueing generations
summary:
  Generate accepts work while the engine is busy or off, keeps a snapshot of each request, and runs the queue as soon as
  an engine is available.
tags: [generate, queue, inference]
order: 42
---

Generate no longer treats a running engine as a reason to stop accepting work. Each click on **Generate** adds a request
snapshot to a local queue. If the engine is ready and idle the item starts immediately, so the simple case feels
unchanged. If it is busy, the next request waits instead of being rejected.

## A queue item is a snapshot

Prompt, architecture, model path, LoRAs, strengths, size, steps, guidance, seed, and the rest of the sampling settings
are copied when the item is queued. Editing the form afterwards changes only the next request. That makes it safe to set
up a sequence like:

1. Queue a prompt with the current LoRAs.
2. Bypass a LoRA and lower its strength.
3. Queue a second variation.
4. Change the seed and queue a third.

The queue rows show the prompt and architecture, and **Load** restores a row's snapshot into the form if you want to
branch from it.

## What runs when

Queued items run one at a time. When an item succeeds it leaves the queue and its result enters the normal history
strip. A failure stays in the queue with its error so it can be retried or removed; the worker continues with the next
item.

The worker starts automatically whenever the engine becomes ready, unless the queue is paused. **Pause after current**
lets the active generation finish without starting the next one. **Resume queue** continues from where it stopped.

Cancelling a queued generation removes that item and pauses the queue, so it does not immediately begin the next one.

The queue is stored in the browser, so a reload keeps waiting items. An item that was running when the tab closed is
marked **interrupted** rather than submitted twice. If its engine request is still alive, reopening the page reattaches
to it and clears the row once the result arrives.

## Starting the engine

There are two ways to put an engine behind a queue:

- Click **Start engine & run queue**. The engine job joins the normal job queue for its GPU, so it starts after training
  and any other jobs already queued there. When it is ready the generations begin.
- Enable **Start the engine automatically when I queue**. Queueing the first item starts or reuses the engine the same
  way.

The second option is off by default because starting an engine can reserve a GPU that training is waiting for. Queued
generations are harmless while the engine is off; they simply wait.

Once the engine is running, the queue runs without the engine being restarted for every item. Loading a different model
or architecture happens through the engine's normal model-loading path.

## Reviewing results with the engine off

The engine-off dialog is gone. The Generate page remains usable without an engine: the history strip, selected image,
prompt, result settings, **Reuse settings**, and delete actions all work because results are served as files rather than
through the engine.

The top bar shows **Engine off** with a GPU picker and a **Start engine** button. You can review old results, prepare a
queue, and then start the engine when you are ready.
