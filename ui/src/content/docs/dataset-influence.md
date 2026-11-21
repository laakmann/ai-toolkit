---
title: How much a dataset actually influences the weights
summary: A dataset's share of the corpus only decides how often it gets a turn. What it does with that turn depends on its loss magnitude, its explicit multiplier, which noise band it occupies, what its captions bind to, and how much room the network has left.
tags: [datasets, loss, training, concept]
order: 25
---

Share is frequency. It is not influence.

A dataset at 8% of the draws gets 8% of the turns, but the size of each turn is set by the loss it produces, the multiplier you give it, the noise levels it is allowed to see, and what its captions attach it to. Those can move the effective number by a factor of several in either direction. A tight 200-image character set with one clear caption usually shapes a LoRA more than ten thousand scraped images at the same share, because its gradients agree with each other and the scraped set's do not.

This article is the general model. [Donor textures](/docs?a=donor-textures) is one worked application of it.

## One product

```
influence ≈ draw share          how often it gets a turn
          × loss magnitude      how big its step is when it does
          × loss_multiplier     how much you scale that step
          × band overlap        which part of the function it updates
          × caption binding     which concept it attaches to
          × available capacity  how much room is left to store it
```

None of the terms is a percentage. They multiply, and several of them are under your control independently of how many images you have.

| Term | Lever | What it really decides |
| --- | --- | --- |
| Draw share | `num_repeats`, `is_reg` | Frequency. How many gradient steps see this data |
| Loss magnitude | content novelty, `loss_type` | Step size. How hard the model is wrong on this sample |
| Multiplier | `loss_multiplier`, `reg_weight` | Explicit reweighting, paid for out of everyone else's budget |
| Band | `min_denoising_steps`, `content_or_style`, `timestep_weights`, `loss_highpass_bands` | Which capability is being edited |
| Binding | `trigger_word`, `default_caption`, `caption_dropout_rate` | Which token, or the null branch, receives the update |
| Capacity | `network.linear`, `linear_alpha`, `only_if_contains` | How much can be stored before concepts overwrite each other |

## The terms, and what they cost

### Draw share is frequency

Share comes from `num_repeats` against total mass. Mass is items times repeats, and a resolution list multiplies it because each resolution is its own copy of the dataset. The **Dataset mix** table at the end of the dataset list does this arithmetic; trust it over file counts.

Two frequency effects are easy to forget. A reg dataset is drawn every other iteration, so a nominal `reg_weight` sits on top of roughly half the steps. And gradient accumulation divides each microbatch by the accumulation count, so a dataset's share of an optimizer step is its share of the accumulated batch, not its share of the loader.

Frequency alone buys coverage. It does not buy emphasis, and emphasis is what most tuning is really about.

### Loss magnitude is the step size

Gradient size scales with the residual: a sample the model is already good at produces a small step, and one it is bad at produces a large one. That is automatic hard-example mining, and it has two consequences.

- A small, novel dataset outweighs a large, saturated one at equal share. Its influence is front-loaded: large at the start, falling as the concept is absorbed.
- `loss_type` is a weighting decision as well as a robustness one. MAE has a constant gradient, Pseudo-Huber caps it, MSE keeps growing. Mixing metrics inside a batch means the mean is no longer weighting by sample count, because the batch is reduced with `.mean()` over per-sample values. Values from a different metric are not comparable.

The practical version: a dataset at 8% of the images with a capped loss can contribute far less than 8% of the step. Read `loss_by_dataset/<name>/raw` before assuming the share is the influence.

### `loss_multiplier` is zero-sum

The multiplier is applied per sample and then averaged over the batch. That mean is the whole story: raising one dataset's multiplier does not add weight to the batch, it takes weight from the other samples in it. Multipliers and share are the same currency spent in different places. Share also buys coverage; a multiplier does not.

This is why multipliers are good for correcting a metric mismatch and bad for "just making this dataset matter more". If you want more influence and more coverage, raise the share. If you already have the coverage and only the per-step weight is wrong, use the multiplier.

**Gradient accumulation does not switch the multiplier off.** Each microbatch loss is divided by the number of microbatches before backward, so one optimizer step is the mean of the microbatch means:

```
grad ∝ (1 / microbatches) × Σ microbatches [ mean over samples (multiplier × loss) ]
```

The multiplier is applied per sample, inside that average, so nothing cancels it. With equal microbatch sizes, a dataset's influence in the step is `samples in the step × multiplier × loss` — the same arithmetic as a mixed batch. What accumulation changes is the *composition* of the step, not the weighting.

| What the optimizer step contains | What a dataset's multiplier does |
| --- | --- |
| Several datasets in one microbatch | Direct relative weight in the mean |
| One dataset per microbatch, several microbatches per step | The same, applied per microbatch; still a relative weight in the step |
| Only one dataset for the whole step | Near no-op: it scales the entire update, and Adam cancels a uniform scale |
| The same multiplier on every dataset | No-op, for the same reason |

The update is `m / (sqrt(v) + eps)`, so a uniform scale `c` inflates both moments and divides out. The multiplier only means something as a *relative* weight. The last two rows are therefore close to no-ops: a step that comes entirely from one dataset, and raising everyone's multiplier at once.

**Accumulation changes what a step is made of.** With `batch_size: 1` and `gradient_accumulation: 6`, one step is six samples, which can be six different datasets even with `buckets: true`. That mixing is invisible at the batch level and normal at the step level.

It also quantizes share: six slots and an 8% dataset is about 0.5 slots per step, so it lands in roughly 40% of steps with a full slot instead of contributing a thin 8% to every step. Similar in expectation, different under clipping and under the optimizer's moments, because clipping is applied to the accumulated gradient — a large multiplier raises the norm and changes how much everyone else gets clipped.

`gradient_accumulation_steps: -1` is a special case: with no fixed microbatch count the loss is summed rather than averaged, so the absolute scale is large and clipping does the normalizing. Don't tune multipliers in that mode.

### Band overlap is which capability you edit

The noise level decides what a step teaches. High noise is layout, composition and structure; low noise is high-frequency detail. `min_denoising_steps` is a hard range on that axis, `content_or_style` is a cubic bias, and `timestep_weights` biases per sample. `loss_highpass_bands` works on the other end of the same idea, keeping only the finest Laplacian bands of the residual so coarse structure gets no gradient at all.

Two datasets at the same share that live in different bands barely compete. That is the entire trick behind the donor recipe: roughly 8% of the draws, but concentrated in the last quarter of denoising, so the set edits texture and leaves layout almost untouched.

The reverse is the trap. If a small dataset is spread evenly across all noise levels, it is diluted across every capability at once and can end up too weak to change any of them.

### Caption binding decides who gets the credit

Influence lands wherever the conditioning points. Distinct trigger tokens make distinct concepts, and they coexist. Shared tokens, a generic `default_caption`, or `caption_dropout_rate` pushing content into the null branch make them compete — and competition in the unconditional branch leaks into everything, including negative prompts and unrelated prompts.

This is a linguistic collision, not a visual one, which is why it is so easy to miss. Two visually unrelated datasets fight if they share a caption token. Two visually similar ones coexist if their captions separate them cleanly.

### Capacity is where rivalry becomes literal

A concept has to be stored somewhere. LoRA `linear` rank, `linear_alpha`, and layer targeting with `only_if_contains` decide how much room exists. With rank 128 and a handful of characters you are rarely short of space; with many concepts, or high-rank LoKr, they start competing for the same directions.

`reg_weight` is the counterweight: it is a permanent pull back toward the prior, competing with every dataset at once. Raising it does not just regularize the reg set, it lowers everyone's effective influence.

## What the proportion model misses

**Adam rewards coherence, not magnitude.** Per-parameter moments normalize the step, so what accumulates is a dataset's *consistent* direction rather than its loudness. A large incoherent dataset averages toward zero; a small, self-consistent one keeps pushing the same way and wins. This is the single biggest reason share and influence diverge; the next section is about what coherence is, and what it does and does not protect you from.

**The response is thresholded and saturating.** Below some cumulative signal a concept does not appear weakly, it does not appear. Above it, more share buys little. Halving the share is not half the effect; it can be zero. That is also why a low-share short run can look like "this knob does nothing".

**Coverage is not influence.** In a weighted-sampler run, most of a large corpus may never be drawn — the startup log prints the unseen percentage. Diversity you did not sample is diversity you did not get. For texture this is usually fine; for a character it is not.

**Duplicates cheat the arithmetic.** Near-identical images stack correlated gradients, so a concept's effective share can exceed its nominal one. That is what repeats are for, and also how leakage happens.

**Batch composition changes the dynamics.** With `buckets: true` and batch size above 1, each dataset builds its own batches, so a dataset is either all or none of a given **microbatch**. Gradient accumulation puts several microbatches into one optimizer step, so the step can still mix datasets even at `batch_size: 1`. The expected weight is the same; the pattern is not — whole-slot contributions alternating rather than a thin share in every step.

**Learning rate is speed, not share.** It scales every dataset equally, so it does not rebalance a mix. It does interact with the threshold: low share plus a short run plus a low rate is a "nothing happened" result, not evidence of a weak effect.

## Coherence, and what it does to contention

Coherence is not a share of the weights, and it is not visual sameness. It is a property of the gradients. For one parameter, with `g` the per-sample gradient:

```
coherence = ‖E[g]‖ / RMS[g]
```

A dataset that pushes the same way every time scores near 1; one that pushes randomly scores near 0 while its gradients stay large. Adam's `m` accumulates the first quantity and `v` accumulates the second, so the update `m / (√v + ε)` is close to that ratio. There is no per-dataset allocation of weights; the closest measurable thing is how far the parameters moved along a dataset's mean gradient direction.

Coherence is per **parameter**, not per dataset. A donor texture set is probably incoherent on identity parameters — its faces disagree — and highly coherent on detail parameters, because all of its images agree that "more high-frequency structure here" is the target. That structured incoherence is the mechanism, not a side effect: it is why the set can add texture without moving identity.

The kind that decides learning is **conditional** coherence: does *caption → image* agree across samples? A texture set with one neutral caption is visually diverse but conditionally coherent — every sample says the same phrase means surface detail. A scraped set is usually the opposite: the images are fine, the captions are wrong for them, so the same token points at incompatible targets, and sampling that token produces mush. Marginal diversity is not the problem; conditional disagreement is.

### Which contention it removes, and which it adds

Two datasets fight only where both are coherent and disagree. Where one is incoherent, the other wins by default: there is no tug-of-war, because one side is not pulling. That is real, but it is only half the story.

| Cost | Mechanism |
| --- | --- |
| Step budget | Its draws are draws the coherent dataset did not get; share is zero-sum in frequency |
| Variance tax | Its gradients inflate `v` and the gradient norm on the parameters it touches, shrinking the effective step there and pushing into clipping |
| Capacity | Anything partially learnable is still memorized, and that storage is shared |

So incoherence lowers directional contention and raises variance contention. It is a bad way to be unobtrusive: you spend steps and `v` and install nothing.

| Diversity | Coherent gradients | Incoherent gradients |
| --- | --- | --- |
| Low | One character, one trigger: fast binding, overfit risk, strong rivalry with similar concepts | One image with contradictory captions: nothing binds, pure variance tax |
| High | Texture set, one neutral caption: broad coverage, detail without identity, little contention | Scraped set with mismatched captions: high loss, no retention, variance tax |

The donor recipe is the bottom-left cell: diverse and coherent, the combination that gives coverage without rivalry. Noise is the bottom-right cell, and it is not a cheaper version of the same thing — it is the one that teaches nothing.

## Why not a per-dataset learning rate

It is the obvious thing to want — a hot new concept, a cold old one — and it does not work the way it sounds.

Adam's update is `θ ← θ − lr · m̂ / (√v̂ + ε)`. Scaling a dataset's loss by `c` scales its gradient by `c`: `m` by `c` and `v` by `c²`, so the ratio is unchanged. If the step comes entirely from that dataset, the scale cancels. Scaling the learning rate instead multiplies the finished update, so it does not cancel.

That is the paradox: the mechanism you would use to build a per-dataset learning rate — the loss — is the one that does nothing in the only case where the learning rate would be well defined. `loss_multiplier` is a relative weight; a learning rate is an absolute step size. A real per-dataset learning rate needs a step attributable to one dataset (a homogeneous microbatch) and has to scale the applied delta after the optimizer step, not the loss. In a mixed or accumulated step there is one merged gradient, and no honest way to assign a learning rate to part of it.

It is also the wrong lever for acquisition:

- A new concept already takes large steps. Adam normalizes per parameter, so directions with small `v` get large effective steps, and a high initial loss amplifies them further. Acquisition is front-loaded; an LR bump mostly buys overshoot.
- The failure mode is forgetting, not slowness. Bigger steps on the new concept overwrite the old LoRA's directions, because they live in the same parameters.
- It does not fix the usual causes of "it will not learn" — wrong noise band, weak caption binding, too little coverage, or dilution. It only makes the wrong signal louder.

Diagnose first:

| What you see | Real cause | Lever |
| --- | --- | --- |
| The new set's raw loss stays high and flat | Under-covered | Share, more distinct images, `visits/item` |
| Concept absent entirely | Wrong band, or caption collision | `min_denoising_steps`, `content_or_style`, trigger and captions |
| Concept appears but stays weak | Diluted by other datasets inside the step | `loss_multiplier`: new hot, rehearsal cold |
| Old concepts degrade | Interference | Lower the new share, add rehearsal, lower the global rate, check earlier |
| Concept fits but drifts toward an existing one | Rank or manifold overlap | Higher rank, or its own LoRA |

What "hot and cold" actually means here:

1. `loss_multiplier` on a mixed step: new concept at `1.0`, rehearsal at `0.2–0.5`. That is the only sense in which the optimizer understands "hotter".
2. Staging, where the learning rate actually lives: a later job with its own `train.lr` that starts from the existing LoRA with `network.pretrained_lora_path` or resumes it, trains the new concept with rehearsal, then anneals.
3. Per-module learning rates, which already exist: `unet_lr`, `text_encoder_lr`, `embedding_lr`, `adapter_lr`. They work because they map to real parameter groups. If a concept has to bind to a token, `text_encoder_lr` is the honest knob. With Prodigy or Automagic, a per-dataset rate would fight the optimizer's own step-size estimate.
4. Rehearsal as a reg dataset (`is_reg`) to hold the old concepts, with `reg_weight` as the cold side.

One case makes the instinct right: adding a dataset to a resumed run. Resume restores the optimizer state, so a mature `v` is already in place and the new data competes against it. That is when a hot/cold multiplier split earns its keep.

If the knob is built anyway, build it as a step scale for homogeneous steps — rescale the parameter delta after the optimizer step, gate it to single-dataset steps, log it separately, and do not call it a learning rate. It behaves like one, and it interacts with clipping, EMA, the scheduler and resume.

## When concepts actually rival

Two datasets only compete where they overlap. Check the four axes:

| Axis | They compete if | The fix |
| --- | --- | --- |
| Caption token | Both captions contain the same concept word | Separate the trigger tokens; keep shared words out of one of them |
| Visual manifold | The subjects look alike, so gradients disagree in the same region | Curate harder, or accept a blended look |
| Noise band | Both are asked to learn the same capability at the same timesteps | Move one to a different band, or stage the runs |
| Capacity | Together they need more rank or layers than exist | Raise rank, or train sequentially and merge |

If they differ on all four, equal shares just coexist. The useful question is not "how much share does each get" but "on which of these four does this pair collide, and is the collision in the band I care about".

For characters specifically: distinct tokens and a large enough rank mean the main collision is usually the visual manifold, not the token. Two characters that share a face shape and a costume vocabulary will trade attributes no matter how clean the captions are, because the gradients point at the same weights. That is a curation problem, not a weighting problem.

## Measure it instead of estimating it

Three readings, all cheap:

1. **Realized share.** `train.log_loss_by_dataset: true` adds `loss_by_dataset/<name>/effective` per dataset — its per-sample loss times its multiplier. Compare that against the nominal share from the Dataset mix table. A dataset at 8% nominal and 3% effective is being diluted by a metric mismatch.
2. **Coverage.** The `[AITK] Sampling:` block prints share, visits per item and, for the weighted sampler, the unseen percentage. A dataset with well under one expected visit per item is a random nudge, not a concept.
3. **Probes.** One prompt per capability, at fixed seeds: the character prompt for identity, `""` for the null branch, the negative prompt with a neutral subject, and something like `a photo of fabric` for texture transfer. Judge at 1:1.

Then change one term per run. Two knobs at once makes the result unreadable, and the point of the exercise is to be able to say which one helped.

## Where to go next

- [Donor textures](/docs?a=donor-textures) — the full recipe for a low-share, low-noise set that adds detail without adding content.
- `loss_multiplier` and `reg_weight` are YAML-only: the dataset card has no control for either, so read the config reference before editing by hand.
- `train.log_loss_by_dataset_raw` additionally logs the unscaled per-sample loss, which is the number to compare across runs that used different multipliers.
