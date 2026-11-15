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
 * Samples per epoch after repeats. Each resolution becomes its own dataset,
 * so the per-resolution contributions add up.
 */
export function effectiveSampleCount(
  imageCount: number,
  resolution: unknown,
  numRepeats: unknown,
): number | null {
  if (!isFiniteNumber(imageCount) || imageCount < 0) return null;
  const resolutions = resolutionList(resolution);
  if (resolutions.length === 0) return null;
  const values = repeatValues(numRepeats, resolutions.length);
  const total = resolutions.reduce((sum, _resolution, index) => sum + imageCount * values[index], 0);
  return Math.round(total);
}

/**
 * Compact label for run cards and summaries.
 * Pairs a repeat list with its resolutions, e.g. `512×4 / 768×2 / 1024×1`.
 */
export function formatRepeats(resolution: unknown, numRepeats: unknown): string | null {
  if (Array.isArray(numRepeats)) {
    const resolutions = resolutionList(resolution);
    if (resolutions.length > 0 && resolutions.length === numRepeats.length) {
      return resolutions.map((res, index) => `${res}×${numRepeats[index]}`).join(' / ');
    }
    return `${numRepeats.join('/')} reps`;
  }
  if (isFiniteNumber(numRepeats)) return `${numRepeats} reps`;
  return null;
}
