import fs from 'fs/promises';
import path from 'path';

import {
  buildManifestIndex,
  resolveHistoricalSample,
  sortArchives,
  type ConfigArchive,
  type HistoricalSample,
  type RoundManifest,
} from '@/utils/sampleHistory';
import type { ParsedSampleFilename, SlotOverride } from '@/utils/sampleRounds';

import { configSaveRoots } from './configHistory';

/**
 * Per-job filesystem cache for sample history.
 *
 * The samples list polls every 5 seconds. Archives and manifests are written
 * once and never edited, so each file is parsed once and kept by name; only the
 * derived indexes are rebuilt when a new file appears. Memory is bounded by the
 * number of files on disk, which is the same budget a plain listing spends.
 */
interface ManifestCache {
  parsed: Map<string, RoundManifest | null>;
  index: Map<string, HistoricalSample>;
  dirty: boolean;
}

interface ArchiveCache {
  dirsKey: string;
  parsed: Map<string, ConfigArchive | null>;
  ordered: ConfigArchive[];
  dirty: boolean;
}

const manifestCaches = new Map<string, ManifestCache>();
const archiveCaches = new Map<string, ArchiveCache>();

const isObject = (value: unknown): value is Record<string, any> =>
  Boolean(value) && typeof value === 'object' && !Array.isArray(value);

const isJsonFile = (name: string): boolean => name.toLowerCase().endsWith('.json');

const listJsonFiles = async (dir: string): Promise<Set<string>> => {
  try {
    const entries = await fs.readdir(dir);
    return new Set(entries.filter(isJsonFile));
  } catch {
    return new Set();
  }
};

const loadManifests = async (roundsDir: string): Promise<Map<string, HistoricalSample>> => {
  let cache = manifestCaches.get(roundsDir);
  if (!cache) {
    cache = { parsed: new Map(), index: new Map(), dirty: false };
    manifestCaches.set(roundsDir, cache);
  }

  const names = await listJsonFiles(roundsDir);
  // the .rounds folder is append-only; drop anything deleted so history does
  // not keep labelling images the user cleaned up
  for (const name of [...cache.parsed.keys()]) {
    if (!names.has(name)) {
      cache.parsed.delete(name);
      cache.dirty = true;
    }
  }

  for (const name of names) {
    if (cache.parsed.has(name)) continue;
    try {
      const text = await fs.readFile(path.join(roundsDir, name), 'utf8');
      const parsed = JSON.parse(text);
      cache.parsed.set(name, isObject(parsed) ? (parsed as RoundManifest) : null);
    } catch {
      // a half-written or malformed manifest must not break the samples view
      cache.parsed.set(name, null);
    }
    cache.dirty = true;
  }

  if (cache.dirty) {
    const manifests: RoundManifest[] = [];
    for (const value of cache.parsed.values()) {
      if (value) manifests.push(value);
    }
    cache.index = buildManifestIndex(manifests);
    cache.dirty = false;
  }
  return cache.index;
};

/** Turn one `configs/*.json` archive into the samples its run started with. */
const archiveFromJson = (data: unknown): ConfigArchive | null => {
  if (!isObject(data)) return null;

  // archive_run_config writes { created_at, start_step, config: job.raw_config };
  // fall back to treating the file itself as the config for older dumps
  const raw = isObject(data.config) ? data.config : data;
  const processConfig = raw.config?.process?.[0] ?? raw.process?.[0];
  const sampleConfig = processConfig?.sample;
  if (!isObject(sampleConfig)) return null;

  let samples: any[] = [];
  if (Array.isArray(sampleConfig.samples)) {
    samples = sampleConfig.samples.filter(isObject);
  } else if (Array.isArray(sampleConfig.prompts)) {
    // legacy configs keep prompts as plain strings
    samples = sampleConfig.prompts
      .filter((prompt: unknown) => typeof prompt === 'string')
      .map((prompt: string) => ({ prompt }));
  }
  if (samples.length === 0) return null;

  const startStep =
    typeof data.start_step === 'number' && Number.isFinite(data.start_step) ? data.start_step : null;
  return {
    startStep,
    createdAt: typeof data.created_at === 'string' ? data.created_at : null,
    samples,
  };
};

const loadArchives = async (
  jobFolder: string,
  jobName: string,
  jobConfig: unknown,
): Promise<ConfigArchive[]> => {
  const dirs = configSaveRoots(jobFolder, jobName, jobConfig).map(root => path.join(root, 'configs'));
  const dirsKey = dirs.join('|');

  let cache = archiveCaches.get(jobFolder);
  if (!cache || cache.dirsKey !== dirsKey) {
    cache = { dirsKey, parsed: new Map(), ordered: [], dirty: false };
    archiveCaches.set(jobFolder, cache);
  }

  const seen = new Set<string>();
  for (const dir of dirs) {
    const names = await listJsonFiles(dir);
    for (const name of names) {
      const key = path.join(dir, name);
      seen.add(key);
      if (cache.parsed.has(key)) continue;
      try {
        const text = await fs.readFile(key, 'utf8');
        cache.parsed.set(key, archiveFromJson(JSON.parse(text)));
      } catch {
        // unreadable archives are skipped; the current config still applies
        cache.parsed.set(key, null);
      }
      cache.dirty = true;
    }
  }

  for (const key of [...cache.parsed.keys()]) {
    if (!seen.has(key)) {
      cache.parsed.delete(key);
      cache.dirty = true;
    }
  }

  if (cache.dirty) {
    const archives: ConfigArchive[] = [];
    for (const value of cache.parsed.values()) {
      if (value) archives.push(value);
    }
    cache.ordered = sortArchives(archives);
    cache.dirty = false;
  }
  return cache.ordered;
};

export interface ReadSampleHistoryInput {
  jobFolder: string;
  jobName?: string;
  jobConfig: unknown;
}

export interface SampleHistoryResolver {
  /** Resolve one image file to the prompt/settings used to generate it. */
  resolve: (parsed: ParsedSampleFilename, file: string) => SlotOverride | null;
}

/**
 * Build a resolver for `buildSampleRounds`.
 *
 * Resolution order is manifest, then per-step config archive, then nothing —
 * returning null lets the caller fall back to `legacy_order`/the current config.
 */
export async function readSampleHistory(input: ReadSampleHistoryInput): Promise<SampleHistoryResolver> {
  const jobName = input.jobName || path.basename(input.jobFolder);
  const [manifestByFile, archives] = await Promise.all([
    loadManifests(path.join(input.jobFolder, 'samples', '.rounds')),
    loadArchives(input.jobFolder, jobName, input.jobConfig),
  ]);

  return {
    resolve: (parsed, file) => {
      const historical = resolveHistoricalSample(
        { manifestByFile, archives },
        file || parsed.filename,
        parsed.step,
        parsed.index,
      );
      if (!historical) return null;
      return { id: historical.id, sample: historical.sample };
    },
  };
}
