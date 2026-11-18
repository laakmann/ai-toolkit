// Helpers for per-resolution repeat counts.
//
// `datasets[].num_repeats` may be a single number (applies to every
// resolution) or a list paired one-to-one with `datasets[].resolution`. The
// trainer expands a resolution list into one dataset per resolution, so a
// list of repeats weights how often each resolution is sampled.
//
// Keep this module dependency-free: the New Job UI imports it at runtime and
// the node test runner imports it directly.

export type NumRepeats = number | number[];

const isFiniteNumber = (value: unknown): value is number =>
  typeof value === 'number' && Number.isFinite(value);

/** Resolutions as the trainer sees them. A scalar becomes a one-item list. */
export function resolutionList(value: unknown): number[] {
  if (Array.isArray(value)) {
    return value.filter(isFiniteNumber);
  }
  if (isFiniteNumber(value)) {
    return [value];
  }
  // The trainer defaults a missing resolution to 512.
  return [512];
}

/**
 * Repeat values aligned to a resolution list, for display and editing.
 * A scalar applies to every resolution. Missing or invalid list entries fall
 * back to 1 so the form stays editable while the audit reports the error.
 */
export function repeatValues(numRepeats: unknown, count: number): number[] {
  const length = Number.isFinite(count) && count > 0 ? Math.floor(count) : 0;
  if (Array.isArray(numRepeats)) {
    return Array.from({ length }, (_, index) => {
      const value = numRepeats[index];
      return isFiniteNumber(value) && value > 0 ? value : 1;
    });
  }
  const scalar = isFiniteNumber(numRepeats) && numRepeats > 0 ? numRepeats : 1;
  return Array.from({ length }, () => scalar);
}

/**
 * (resolution, repeats) pairs in ascending resolution order.
 *
 * Sorting here rather than storing sorted arrays keeps the UI stable: the
 * schema pairs repeats with resolutions positionally, and resolutions are
 * appended as the user ticks checkboxes, so a stored list is in click order.
 * Every reader that pairs them (stats, the repeats table, the summary) goes
 * through this function, so the display order never depends on click history.
 */
export function sortedResolutionRepeats(resolution: unknown, numRepeats: unknown): Array<{
  resolution: number;
  repeats: number;
}> {
  const resolutions = resolutionList(resolution);
  const values = repeatValues(numRepeats, resolutions.length);
  return resolutions
    .map((res, index) => ({ resolution: res, repeats: values[index] }))
    .sort((a, b) => a.resolution - b.resolution);
}

/** Total samples per epoch for one dataset, or null without a valid item count. */
export function effectiveSampleCount(
  itemCount: number,
  resolution: unknown,
  numRepeats: unknown,
): number | null {
  if (!isFiniteNumber(itemCount) || itemCount < 0) return null;
  const pairs = sortedResolutionRepeats(resolution, numRepeats);
  if (pairs.length === 0) return null;
  const total = pairs.reduce((sum, pair) => sum + itemCount * pair.repeats, 0);
  return Math.round(total);
}

/**
 * Effective repeats for one image: the sum over resolutions.
 *
 * Each resolution is a separate copy of the dataset, so `[512, 768, 1024]` at
 * 1x each shows every image three times per epoch. This is the number that
 * makes that visible; it is 1 for the common single-resolution case.
 */
export function effectiveRepeats(resolution: unknown, numRepeats: unknown): number {
  return sortedResolutionRepeats(resolution, numRepeats).reduce((sum, pair) => sum + pair.repeats, 0);
}

export type DatasetMixInput = {
  /** Items the trainer will sample (images + videos + audio), or null when unknown. */
  items?: number | null;
  resolution?: unknown;
  numRepeats?: unknown;
  isReg?: boolean | null;
};

export type DatasetMixEntry = {
  items: number;
  /** Expected samples per epoch (items x effective repeats). */
  effective: number;
  effectiveRepeats: number;
  /** Fraction of its own stream's samples. Reg and non-reg run on separate loaders. */
  share: number;
  /** Effective repeats relative to the stream's item-weighted average; 1 when all datasets match. */
  overRepresentation: number;
};

/**
 * Sample share and over-representation for a job's datasets.
 *
 * Mirrors `sampling_report` in toolkit/data_loader.py: a dataset's sampling
 * mass is `items * repeats` in both the exact-shuffle and weighted-sampler
 * paths (`repeats_to_copies_and_weight` keeps copies*weight == repeats), so
 * share is mass over the stream's total mass.
 *
 * Streams are kept separate. The trainer draws a regularization batch on even
 * steps and a normal batch otherwise, each from its own loader, so pooling the
 * two would report shares that no single step can realize.
 *
 * `overRepresentation` is what the raw image count hides: repeats and extra
 * resolutions both multiply a dataset's contribution, so a 3-resolution
 * dataset at 1x each contributes 3x its image count. Dividing by the
 * item-weighted mean normalizes it, which makes "every dataset has 4 repeats"
 * read as 1.00x across the board instead of 4.00x, and makes "3 resolutions
 * against a 1-resolution neighbour" read as the ratio between them.
 *
 * Returns null for a dataset with no usable item count (folder not scanned).
 */
export function datasetMix(rows: DatasetMixInput[]): Array<DatasetMixEntry | null> {
  const prepared = rows.map(row => {
    const items = isFiniteNumber(row.items) && row.items > 0 ? row.items : null;
    if (items === null) return null;
    const repeats = effectiveRepeats(row.resolution, row.numRepeats);
    return { items, effective: items * repeats, effectiveRepeats: repeats };
  });

  const streams = new Map<string, { items: number; effective: number }>();
  rows.forEach((row, index) => {
    const entry = prepared[index];
    if (entry === null) return;
    const key = row.isReg ? 'reg' : 'main';
    const stream = streams.get(key) ?? { items: 0, effective: 0 };
    stream.items += entry.items;
    stream.effective += entry.effective;
    streams.set(key, stream);
  });

  return prepared.map((entry, index) => {
    if (entry === null) return null;
    const stream = streams.get(rows[index].isReg ? 'reg' : 'main');
    if (!stream || stream.effective <= 0) return null;
    // item-weighted mean repeats: total samples over total items
    const meanRepeats = stream.items > 0 ? stream.effective / stream.items : 0;
    return {
      items: entry.items,
      effective: entry.effective,
      effectiveRepeats: entry.effectiveRepeats,
      share: entry.effective / stream.effective,
      overRepresentation: meanRepeats > 0 ? entry.effectiveRepeats / meanRepeats : 0,
    };
  });
}

/**
 * Compact label for run cards and summaries, in ascending resolution order.
 * Pairs a repeat list with its resolutions, e.g. `512×4 / 768×2 / 1024×1`.
 */
export function formatRepeats(resolution: unknown, numRepeats: unknown): string | null {
  if (Array.isArray(numRepeats)) {
    const resolutions = resolutionList(resolution);
    if (resolutions.length > 0 && resolutions.length === numRepeats.length) {
      return sortedResolutionRepeats(resolution, numRepeats)
        .map(pair => `${pair.resolution}×${pair.repeats}`)
        .join(' / ');
    }
    return `${numRepeats.join('/')} reps`;
  }
  if (isFiniteNumber(numRepeats)) return `${numRepeats} reps`;
  return null;
}
