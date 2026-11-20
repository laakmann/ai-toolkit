// Round reconstruction and slot alignment for training samples.
//
// Filenames look like `1763563000704__000004000_0.jpg`:
//   time (ms) _ step (9 digits) _ prompt index . ext
// A pair of underscores appears because the trainer's step segment already
// starts with one. We split on `_` and drop empty parts, so single-underscore
// variants parse too.
//
// A round is one `sample()` call: a step change or an index reset starts a new
// one. Alignment is by sample ID, never by position, so editing/reordering
// prompts does not relabel historical rows.
//
// Deliberately free of `@/` imports so the cron worker and node tests can use it.

export interface ParsedSampleFilename {
  filename: string;
  path: string;
  stem: string;
  ext: string;
  time: number;
  step: number;
  index: number;
}

export interface SampleSlotSample {
  id?: string | null;
  prompt?: string | null;
  width?: number;
  height?: number;
  seed?: number | null;
  neg?: string | null;
  guidance_scale?: number;
  sample_steps?: number;
  sigmas?: number[] | null;
  network_multiplier?: number;
  num_frames?: number;
  fps?: number;
  duration?: number | null;
  ctrl_img?: string | string[] | null;
  ctrl_idx?: number;
  ctrl_img_1?: string | null;
  ctrl_img_2?: string | null;
  ctrl_img_3?: string | null;
}

export interface SampleRoundSlot {
  key: string;
  id: string | null;
  index: number;
  path?: string;
  filename?: string;
  sample?: SampleSlotSample | null;
}

export interface SampleRound {
  id: string;
  step: number | null;
  createdAt: string | null;
  slots: SampleRoundSlot[];
}

export interface SampleColumn {
  key: string;
  id: string | null;
  index: number;
  prompt: string | null;
}

export interface SlotOverride {
  id?: string | null;
  sample?: SampleSlotSample | null;
}

export interface BuildSampleRoundsInput {
  /** Absolute (or job-relative) media paths, in any order. */
  files: readonly string[];
  /** Current `sample.samples`, used as the fallback prompt source. */
  currentSamples?: readonly SampleSlotSample[] | null;
  /** One-time map from positional index to the ID the image was made with. */
  legacyOrder?: readonly string[] | null;
  /** Per-file manifest/archive resolution; may return an ID and settings. */
  resolve?: (parsed: ParsedSampleFilename, file: string) => SlotOverride | null | undefined;
}

const mediaExtensions = ['png', 'jpg', 'jpeg', 'webp', 'mp4', 'gif', 'bmp', 'mp3', 'wav', 'flac', 'ogg', 'txt'];

const basename = (filePath: string): string => {
  const normalized = filePath.replace(/\\/g, '/');
  return normalized.split('/').pop() || normalized;
};

/** Media sample files, excluding prompt sidecars and thumbnails. */
export const isSampleMediaFile = (filename: string): boolean => {
  const lower = filename.toLowerCase();
  if (lower.startsWith('.')) return false;
  const dot = lower.lastIndexOf('.');
  if (dot <= 0) return false;
  return mediaExtensions.includes(lower.slice(dot + 1));
};

/** Does this directory listing contain any sample media (not just sidecars)? */
export const hasSampleMedia = (names: readonly string[]): boolean => names.some(isSampleMediaFile);

/** Parse `time _ step _ index . ext`, or null when the name does not match. */
export const parseSampleFilename = (filePath: string): ParsedSampleFilename | null => {
  const filename = basename(filePath);
  const dot = filename.lastIndexOf('.');
  const stem = dot > 0 ? filename.slice(0, dot) : filename;
  const ext = dot > 0 ? filename.slice(dot + 1).toLowerCase() : '';
  if (!isSampleMediaFile(filename)) return null;

  const parts = stem.split('_').filter(part => part !== '');
  if (parts.length < 3) return null;
  const [time, step, index] = parts.slice(0, 3).map(Number);
  if (!Number.isFinite(time) || !Number.isFinite(step) || !Number.isFinite(index)) return null;
  if (time < 0 || step < 0 || index < 0) return null;
  if (!Number.isInteger(time) || !Number.isInteger(step) || !Number.isInteger(index)) return null;

  return {
    filename,
    path: filePath,
    stem,
    ext,
    time: Math.trunc(time),
    step: Math.trunc(step),
    index: Math.trunc(index),
  };
};

const byTimeThenStepThenIndex = (a: ParsedSampleFilename, b: ParsedSampleFilename): number =>
  a.time - b.time || a.step - b.step || a.index - b.index;

const uniqueRoundId = (base: string, taken: Set<string>): string => {
  if (!taken.has(base)) {
    taken.add(base);
    return base;
  }
  let suffix = 1;
  while (taken.has(`${base}_r${suffix}`)) suffix++;
  const id = `${base}_r${suffix}`;
  taken.add(id);
  return id;
};

/**
 * Rebuild rounds from a flat sample listing and align every slot to an ID.
 *
 * Unrecognized filenames never throw: each becomes its own single-slot round,
 * appended after the parsed ones in input order.
 */
export const buildSampleRounds = ({
  files,
  currentSamples,
  legacyOrder,
  resolve,
}: BuildSampleRoundsInput): SampleRound[] => {
  const current = Array.isArray(currentSamples) ? currentSamples : [];
  const legacy = Array.isArray(legacyOrder) ? legacyOrder : [];
  const recognized: ParsedSampleFilename[] = [];
  const unrecognized: string[] = [];

  for (const file of files) {
    const parsed = parseSampleFilename(file);
    if (parsed) recognized.push(parsed);
    else unrecognized.push(file);
  }

  recognized.sort(byTimeThenStepThenIndex);

  const rounds: SampleRound[] = [];
  const usedRoundIds = new Set<string>();
  let group: ParsedSampleFilename[] = [];

  const flush = () => {
    if (group.length === 0) return;
    const first = group[0];
    const sampleById = new Map<string, SampleSlotSample>();
    for (const sample of current) {
      if (typeof sample?.id === 'string' && sample.id.trim() !== '') {
        sampleById.set(sample.id.trim(), sample);
      }
    }
    const slots: SampleRoundSlot[] = group.map(parsed => {
      const override = resolve?.(parsed, parsed.path) ?? undefined;
      const overrideId = typeof override?.id === 'string' && override.id.trim() !== '' ? override.id.trim() : null;
      const legacyId =
        legacy[parsed.index] && String(legacy[parsed.index]).trim() !== '' ? String(legacy[parsed.index]) : null;
      const currentId = current[parsed.index]?.id;
      const id =
        overrideId ??
        legacyId ??
        (typeof currentId === 'string' && currentId.trim() !== '' ? currentId.trim() : null);
      return {
        key: id ?? `legacy:${parsed.index}`,
        id,
        index: parsed.index,
        path: parsed.path,
        filename: parsed.filename,
        // resolve by ID first: position stops identifying the prompt once the
        // config has been reordered. If an ID is known but no longer exists in
        // the config, leave the sample blank rather than mislabel it.
        sample:
          override?.sample ??
          (id ? sampleById.get(id) ?? null : current[parsed.index] ?? null),
      };
    });
    rounds.push({
      id: uniqueRoundId(`${first.time}_${first.step}`, usedRoundIds),
      step: first.step,
      createdAt: new Date(first.time).toISOString(),
      slots,
    });
    group = [];
  };

  let previous: ParsedSampleFilename | null = null;
  for (const parsed of recognized) {
    if (previous && (parsed.step !== previous.step || parsed.index <= previous.index)) {
      flush();
    }
    group.push(parsed);
    previous = parsed;
  }
  flush();

  unrecognized.forEach((file, position) => {
    const filename = basename(file);
    rounds.push({
      id: uniqueRoundId(`file_${position}`, usedRoundIds),
      step: null,
      createdAt: null,
      slots: [
        {
          key: `file:${filename}`,
          id: null,
          index: position,
          path: file,
          filename,
          sample: null,
        },
      ],
    });
  });

  return rounds;
};

/**
 * Column order for the grid: current prompts first, then historical orphans in
 * first-seen order. A row can then render a blank for a column it lacks.
 */
export const buildSampleColumns = (
  rounds: readonly SampleRound[],
  currentSamples: readonly SampleSlotSample[] | null | undefined,
): SampleColumn[] => {
  const columns: SampleColumn[] = [];
  const seen = new Set<string>();

  (currentSamples ?? []).forEach((sample, index) => {
    const id = typeof sample?.id === 'string' && sample.id.trim() !== '' ? sample.id.trim() : null;
    const key = id ?? `legacy:${index}`;
    if (seen.has(key)) return;
    seen.add(key);
    columns.push({ key, id, index, prompt: sample?.prompt ?? null });
  });

  for (const round of rounds) {
    for (const slot of round.slots) {
      if (seen.has(slot.key)) continue;
      seen.add(slot.key);
      columns.push({
        key: slot.key,
        id: slot.id,
        index: slot.index,
        prompt: slot.sample?.prompt ?? null,
      });
    }
  }

  return columns;
};

/** Flat path list, handy for consumers that still expect `samples: string[]`. */
export const flattenRoundPaths = (rounds: readonly SampleRound[]): string[] => {
  const paths: string[] = [];
  for (const round of rounds) {
    for (const slot of round.slots) {
      if (slot.path) paths.push(slot.path);
    }
  }
  return paths;
};

/**
 * Numeric filename order (`_2` before `_10`), with unparsed names kept at the
 * end in their original order. Used as the flat `samples` listing until the
 * round-aware grid takes over.
 */
export const sortSamplePaths = (paths: readonly string[]): string[] => {
  return [...paths]
    .map((path, position) => ({ path, position, parsed: parseSampleFilename(path) }))
    .sort((a, b) => {
      if (a.parsed && b.parsed) return byTimeThenStepThenIndex(a.parsed, b.parsed) || a.position - b.position;
      if (a.parsed) return -1;
      if (b.parsed) return 1;
      return a.position - b.position;
    })
    .map(entry => entry.path);
};
