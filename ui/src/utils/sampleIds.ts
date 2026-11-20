// Stable identities for training sample prompts.
//
// A sample's `id` is what keeps a column in the Samples grid attached to the
// same prompt across text edits, reordering, and removal. IDs are opaque
// strings, never regenerated, and optional everywhere so a job written by an
// older version still loads and trains.
//
// Deliberately free of `@/` imports so the cron worker can import it too.

export const SAMPLE_ID_PREFIX = 'smp_';
export const SAMPLE_ID_BYTES = 4; // 8 hex characters

export interface SampleIdHolder {
  id?: string | null;
}

export interface SampleConfigWithSamples {
  samples?: SampleIdHolder[] | null;
  legacy_order?: unknown;
  [key: string]: unknown;
}

/** A usable ID is any non-empty string. IDs from older builds may not match our format. */
export const hasSampleId = (value: unknown): value is string =>
  typeof value === 'string' && value.trim().length > 0;

const randomHex = (bytes: number): string => {
  const buffer = new Uint8Array(bytes);
  const webCrypto = (globalThis as { crypto?: { getRandomValues?: (array: Uint8Array) => Uint8Array } })
    .crypto;
  if (webCrypto?.getRandomValues) {
    webCrypto.getRandomValues(buffer);
  } else {
    // Node versions without globalThis.crypto, or a stripped-down test harness.
    for (let i = 0; i < buffer.length; i++) buffer[i] = Math.floor(Math.random() * 256);
  }
  return Array.from(buffer, byte => byte.toString(16).padStart(2, '0')).join('');
};

/** `smp_` + 8 hex characters, avoiding any ID in `taken`. */
export const newSampleId = (taken: ReadonlySet<string> = new Set()): string => {
  for (let attempt = 0; attempt < 100; attempt++) {
    const candidate = `${SAMPLE_ID_PREFIX}${randomHex(SAMPLE_ID_BYTES)}`;
    if (!taken.has(candidate)) return candidate;
  }
  // Astronomically unlikely; keep the shape rather than looping forever.
  return `${SAMPLE_ID_PREFIX}${(Date.now() & 0xffffffff).toString(16).padStart(8, '0')}`;
};

/** Duplicate IDs in first-seen order. Empty when every ID is unique. */
export const findDuplicateSampleIds = (samples: readonly SampleIdHolder[] | null | undefined): string[] => {
  if (!samples) return [];
  const seen = new Set<string>();
  const duplicates: string[] = [];
  for (const sample of samples) {
    if (!hasSampleId(sample?.id)) continue;
    const id = sample.id.trim();
    if (seen.has(id)) {
      if (!duplicates.includes(id)) duplicates.push(id);
    } else {
      seen.add(id);
    }
  }
  return duplicates;
};

/**
 * Assign an ID to every sample that lacks one. Mutates in place (callers already
 * own the parsed config) and reports whether anything changed.
 */
export const ensureSampleIds = (samples: SampleIdHolder[] | null | undefined): boolean => {
  if (!Array.isArray(samples)) return false;
  const taken = new Set<string>();
  for (const sample of samples) {
    if (hasSampleId(sample?.id)) taken.add(sample!.id!.trim());
  }
  let changed = false;
  for (const sample of samples) {
    if (!sample || typeof sample !== 'object') continue;
    if (hasSampleId(sample.id)) continue;
    const id = newSampleId(taken);
    taken.add(id);
    sample.id = id;
    changed = true;
  }
  return changed;
};

/**
 * Repair duplicate IDs by giving later duplicates a fresh one. Stricter callers
 * (the prompt-edit API) reject duplicates instead; job saves use this so a bad
 * config cannot make the job unsaveable.
 */
export const repairDuplicateSampleIds = (samples: SampleIdHolder[] | null | undefined): boolean => {
  if (!Array.isArray(samples)) return false;
  const seen = new Set<string>();
  let changed = false;
  for (const sample of samples) {
    if (!sample || typeof sample !== 'object' || !hasSampleId(sample.id)) continue;
    const id = sample.id.trim();
    if (!seen.has(id)) {
      seen.add(id);
      if (id !== sample.id) {
        sample.id = id;
        changed = true;
      }
      continue;
    }
    const fresh = newSampleId(seen);
    seen.add(fresh);
    sample.id = fresh;
    changed = true;
  }
  return changed;
};

/**
 * Stamp the one-time legacy slot map.
 *
 * `legacy_order[i]` is the ID that the image at positional index `i` was made
 * with. It is written exactly once, when a job that already has sample files
 * first gains IDs; later edits must never rewrite it or old rows would move.
 */
export const ensureLegacyOrder = (
  sampleConfig: SampleConfigWithSamples | null | undefined,
  hasExistingFiles: boolean,
): boolean => {
  if (!sampleConfig || !Array.isArray(sampleConfig.samples)) return false;
  if (Array.isArray(sampleConfig.legacy_order) && sampleConfig.legacy_order.length > 0) return false;
  if (!hasExistingFiles) return false;
  const order = sampleConfig.samples
    .map(sample => (sample && hasSampleId(sample.id) ? sample.id.trim() : null))
    .filter((id): id is string => id !== null);
  if (order.length === 0) return false;
  sampleConfig.legacy_order = order;
  return true;
};
