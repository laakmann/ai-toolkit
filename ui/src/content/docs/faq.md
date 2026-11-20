---
title: Frequently asked questions
summary: Short answers to the questions that come up most often. This page grows as new ones are asked.
tags: [faq]
order: 10
---

Short answers to the questions that come up most. This page grows as new ones are asked — if something here is out of date, it is a bug.

## FLUX.1 training

### How much VRAM is required to train a LoRA on FLUX.1?

24 GB minimum is required.

## Training

### Which optimizer should I use?

Start with **AdamW8bit**. It is the default, uses about a quarter of AdamW's optimizer state, and the quality difference on LoRA is generally negligible. Use **Adafactor** for full fine-tunes, **Prodigy** when you do not want to tune a learning rate, and **Automagic v3/v4** for long runs where layers want different rates. The full comparison — including what each option does to the Learning Rate field and the values that only exist in the config file — is in [Choosing an optimizer](/docs?a=optimizers).

## Datasets

### Can I add a large texture or seed set to a character LoRA?

Yes. Add it as a second dataset at a low share of the steps, bias it to low (clean) timesteps, give it one neutral caption, and leave the job's trigger word empty so the set does not teach *trigger → donor texture*. It is a texture source, not a second concept. The full procedure — share arithmetic, the trigger trap, loss isolation and the A/B — is in [Donor texture images: detail without the donor](/docs?a=donor-textures).

## Where do these articles live?

In `ui/src/content/docs/`, as plain markdown. The file name becomes the link (`ema.md` is reachable as `/docs?a=ema`), and the frontmatter block at the top sets the title, summary, tags and sort order. A file whose name starts with `_` is ignored, which is handy for drafts.
