// Pure lookup helpers for "what prompt made this image?".
//
// Two sources are available, cheapest first:
//   * a round manifest (samples/.rounds/*.json) written by the trainer after
//     each sampling round — exact, but only for new runs;
//   * a per-run config archive (configs/*.json) — the config each run started
//     with, resolved by the image's step.
//
// The filesystem side lives in ui/src/server/sampleHistory.ts; this module has
// no `@/` or extensionless imports so `node --test` can load it directly.

export interface HistorySample {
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

export interface HistoricalSample {
  id: string | null;
  sample: HistorySample;
}

/** One entry of a round manifest's `samples` array. */
export interface ManifestEntry {
  file?: string | null;
  index?: number;
  id?: string | null;
  prompt?: string | null;
  rendered_prompt?: string | null;
  seed?: number | null;
  width?: number;
  height?: number;
  negative_prompt?: string | null;
  guidance_scale?: number;
  num_inference_steps?: number;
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
  [key: string]: unknown;
}

export interface RoundManifest {
  version?: number;
  round_id?: string;
  step?: number | null;
  created_at?: string | null;
  samples?: ManifestEntry[] | null;
}

/** Samples a run started with, already normalized to sample descriptors. */
export interface ConfigArchive {
  startStep: number | null;
  createdAt?: string | null;
  samples: HistorySample[];
}

export interface SampleHistoryIndex {
  manifestByFile: Map<string, HistoricalSample>;
  archives: ConfigArchive[];
}

const nonEmpty = (value: unknown): value is string =>
  typeof value === 'string' && value.trim() !== '';

const basename = (filePath: string): string => {
  const normalized = filePath.replace(/\\/g, '/');
  return normalized.split('/').pop() || normalized;
};

/** Convert a manifest entry to the SampleItem-shaped descriptor the UI shows. */
export const manifestEntryToSample = (entry: ManifestEntry): HistorySample => ({
  id: entry.id ?? undefined,
  prompt: entry.prompt ?? entry.rendered_prompt ?? null,
  width: entry.width,
  height: entry.height,
  seed: entry.seed ?? null,
  neg: entry.negative_prompt ?? null,
  guidance_scale: entry.guidance_scale,
  sample_steps: entry.num_inference_steps,
  sigmas: entry.sigmas ?? null,
  network_multiplier: entry.network_multiplier,
  num_frames: entry.num_frames,
  fps: entry.fps,
  duration: entry.duration ?? null,
  ctrl_img: entry.ctrl_img ?? null,
  ctrl_idx: entry.ctrl_idx,
  ctrl_img_1: entry.ctrl_img_1 ?? null,
  ctrl_img_2: entry.ctrl_img_2 ?? null,
  ctrl_img_3: entry.ctrl_img_3 ?? null,
});

const manifestTime = (manifest: RoundManifest): number => {
  const parsed = typeof manifest.created_at === 'string' ? Date.parse(manifest.created_at) : NaN;
  return Number.isFinite(parsed) ? parsed : 0;
};

/**
 * Map every file named by a manifest to the prompt/settings that produced it.
 *
 * Manifests are append-only, but if two ever name the same file the newer
 * manifest wins (sorted by `created_at`).
 */
export const buildManifestIndex = (manifests: readonly RoundManifest[]): Map<string, HistoricalSample> => {
  const ordered = [...manifests].sort(
    (a, b) => manifestTime(a) - manifestTime(b) || (a.step ?? 0) - (b.step ?? 0),
  );
  const byFile = new Map<string, HistoricalSample>();
  for (const manifest of ordered) {
    for (const entry of manifest.samples ?? []) {
      const file = nonEmpty(entry?.file) ? basename(entry.file) : '';
      if (!file) continue;
      byFile.set(file, {
        id: nonEmpty(entry.id) ? entry.id.trim() : null,
        sample: manifestEntryToSample(entry),
      });
    }
  }
  return byFile;
};

/** Sort archives by run start step. An archive without `start_step` sorts first. */
export const sortArchives = (archives: readonly ConfigArchive[]): ConfigArchive[] =>
  [...archives].sort((a, b) => (a.startStep ?? -1) - (b.startStep ?? -1));

/**
 * The archive a step belongs to: the last run that started at or before it.
 *
 * When no run qualifies (samples exist from before archiving started, or the
 * image predates the first archived run) the earliest archive is the best
 * available guess. `null` means "no archive at all" and lets the caller fall
 * back to the current config.
 */
export const pickArchive = (
  archives: readonly ConfigArchive[],
  step: number,
): ConfigArchive | null => {
  if (archives.length === 0) return null;
  let candidate: ConfigArchive | null = null;
  for (const archive of archives) {
    const start = archive.startStep;
    if (start === null || start <= step) candidate = archive;
  }
  return candidate ?? archives[0] ?? null;
};

/**
 * Resolve a sample file to the prompt/settings used for it.
 *
 * @param index built from manifests + archives
 * @param filename basename of the sample file
 * @param step step encoded in the sample filename
 * @param positionalIndex prompt index encoded in the sample filename
 */
export const resolveHistoricalSample = (
  index: SampleHistoryIndex,
  filename: string,
  step: number,
  positionalIndex: number,
): HistoricalSample | null => {
  const manifest = index.manifestByFile.get(basename(filename));
  if (manifest) return manifest;

  const archive = pickArchive(index.archives, step);
  const sample = archive?.samples[positionalIndex];
  if (!sample) return null;
  return { id: nonEmpty(sample.id) ? sample.id.trim() : null, sample };
};
