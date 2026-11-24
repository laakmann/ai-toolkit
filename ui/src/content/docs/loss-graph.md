---
title: Reading the loss graph
summary: How the series list is organised, what the three Y-axis modes do, and how to get more chart on a small screen.
tags: [ui, loss-graph, metrics]
order: 50
---

The loss graph plots every key the trainer writes to `loss_log.db`. A slider run can produce dozens of them, so the series list groups keys by metric family instead of showing one flat list.

## Series sections

Each section is collapsible, shows how many of its series are visible, and has `All`, `None`, and `Only` actions.

| Section | Keys | Chip shows |
| --- | --- | --- |
| Global loss | `loss/loss`, `val/loss` | `loss`, `val loss` |
| Loss terms | `loss/slider`, `loss/anchor`, `loss/preservation`, … | the term name |
| Dataset loss | `loss_by_dataset/…/effective` | `#1 my-data` |
| Dataset loss (raw) | `loss_by_dataset/…/raw` | `#1 my-data` |
| Dataset reg consistency | `loss_by_dataset/…/reg_consistency_effective` | `#1 my-data` |
| Slider correlation | `slider/corr/<trait>` | the trait name |
| Slider residual | `slider/corr_left/<trait>` | the trait name |
| Slider strength | `slider/strength/<trait>` | the trait name |
| Training | `learning_rate`, `weight_norm`, `weight_noise_norm` | `lr`, `weight norm`, `noise norm` |
| Guards & regularisation | `bad_state_guard/*`, `loss/reg_consistency/*` | the counter name |

The chip only shows the part that distinguishes it **inside** its section. In `Slider residual`, `eyebrows` is unambiguous because the section already says `corr_left`. The hover title still shows the full key. If two entries in a section would end up with the same chip, both fall back to their full label.

Raw and auxiliary keys are hidden until you tick **Raw series** or **Aux series** at the top of the panel.

## Y-axis modes

The `Y axis` control in Display has three settings:

- **Per series** — one axis per visible line, coloured to match. Exact, but the axes stack along both sides, so it becomes unreadable past a handful of series.
- **Shared** — one axis for everything. Useful for comparing a loss with a correlation, but one large-magnitude series can flatten the rest.
- **By metric** — one axis per metric family. Every loss (global, per-dataset, validation, extra-model) shares the loss axis; `corr`, `corr_left`, `strength`, `lr`, `guard`, and `reg consistency` each get their own. This is the middle ground: like counters are comparable, unrelated magnitudes do not fight.

On a phone, `By metric` with many families leaves little horizontal room for the plot. `Shared` is usually the better choice there. The setting is stored per job **and per browser**, so a phone and a desktop can use different modes for the same job.

## Getting more chart

- **Controls** in the header collapses the Display and smoothing panel; the chart takes the whole card.
- **Series** opens the selector as a drawer instead of taking vertical space from the chart. On desktop it is a right-hand panel and the chart narrows; on a phone it is a bottom sheet with its own scroll.
- **Legend** hides the uPlot legend. It duplicates the names and colours already in the series drawer, and with many series it can consume most of the chart's height. It starts hidden below the `md` breakpoint.
- The MA window and plot stride widgets are compact: the long explanation is in the label tooltip, not in the panel.

## Smoothing

`EMA` is a forward/backward retrospective average with an optional trend overlay. `Moving avg` is a strict trailing window: the line starts only once the window is full, so the volatile start of a run cannot leak into it. A window wider than the run shrinks to half the run.

In Moving Average mode, `95% CI` draws the standard error of the windowed mean, and observation dots mark the steps where the series was actually logged. Sparse series (per-dataset and per-trait keys) are logged less often than the global loss, so the dots are often the honest picture of their coverage.
