// Pure helpers for reconstructing a job's config history from per-run records.
// Filesystem discovery lives in ui/src/server/configHistory.ts so this module
// stays importable from tests and from the client bundle. It deliberately has
// no relative imports: `node --test` loads it as ESM and does not resolve
// extensionless TypeScript imports.
export type ConfigHistorySource = 'archive' | 'log' | 'config-yaml';

export interface ConfigRevision {
  id: string;
  runIndex: number;
  startStep: number | null;
  lastSavedStep: number | null;
  endStep: number | null;
  createdAt: string | null;
  source: ConfigHistorySource;
  logName?: string;
  archive?: string;
  warnings: string[];
  config: unknown;
}

export interface ConfigDraft {
  config: unknown;
  createdAt: string | null;
  reason: 'no-runs' | 'edited';
}

export interface ConfigHistory {
  revisions: ConfigRevision[];
  draft: ConfigDraft | null;
  warnings: string[];
}

export interface LogSource {
  /** Path relative to the job folder, e.g. `logs/0_log.txt` or `log.txt`. */
  name: string;
  mtime: string;
  text: string;
}

export interface ArchiveSource {
  /** Path relative to the save root, e.g. `configs/20261115-180411.json`. */
  file: string;
  mtime: string;
  data: unknown;
}

export interface YamlSource {
  mtime: string;
  config: unknown;
}

export interface AssembleHistoryInput {
  jobName: string;
  jobUpdatedAt: string | null;
  jobStep: number | null;
  jobConfig: unknown;
  logs: LogSource[];
  archives: ArchiveSource[];
  yamlConfig?: YamlSource | null;
}

export interface RunMarker {
  start_step?: number;
  archive?: string;
}

function stableStringify(value: unknown): string {
  if (value === undefined) return 'undefined';
  if (value === null || typeof value !== 'object') return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(stableStringify).join(',')}]`;
  const obj = value as Record<string, unknown>;
  return `{${Object.keys(obj)
    .sort()
    .map(key => `${JSON.stringify(key)}:${stableStringify(obj[key])}`)
    .join(',')}}`;
}

function configsEqual(a: unknown, b: unknown): boolean {
  return stableStringify(a) === stableStringify(b);
}

function getAtPath(root: unknown, path: (string | number)[]): unknown {
  let current = root;
  for (const segment of path) {
    if (current === null || typeof current !== 'object') return undefined;
    current = (current as Record<string | number, unknown>)[segment];
  }
  return current;
}

const CONFIG_DUMP_LINE = /^\{[ \t]*\r?$/gm;
const RUN_MARKER = /\[AITK_RUN\] (\{[^\n]*\})\s*$/m;
const FOUND_STEP = /Found step (\d+) in metadata, starting from there/;

function tryParseObject(text: string): unknown | null {
  try {
    const parsed = JSON.parse(text);
    return parsed && typeof parsed === 'object' ? parsed : null;
  } catch {
    return null;
  }
}

/** Pull the pretty-printed process config that every run logs at startup. */
export function extractConfigDump(logText: string): unknown | null {
  CONFIG_DUMP_LINE.lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = CONFIG_DUMP_LINE.exec(logText)) !== null) {
    const start = match.index;
    let depth = 0;
    let inString = false;
    let escaped = false;

    for (let i = start; i < logText.length; i += 1) {
      const ch = logText[i];
      if (inString) {
        if (escaped) escaped = false;
        else if (ch === '\\') escaped = true;
        else if (ch === '"') inString = false;
        continue;
      }
      if (ch === '"') {
        inString = true;
        continue;
      }
      if (ch === '{') depth += 1;
      else if (ch === '}') {
        depth -= 1;
        if (depth === 0) {
          const parsed = tryParseObject(logText.slice(start, i + 1));
          if (parsed) return parsed;
          break;
        }
      }
    }
  }
  return null;
}

/** Marker written by BaseSDTrainProcess.archive_run_config. */
export function extractRunMarker(logText: string): RunMarker | null {
  const match = RUN_MARKER.exec(logText);
  if (!match) return null;
  try {
    const parsed = JSON.parse(match[1]);
    if (!parsed || typeof parsed !== 'object') return null;
    const marker: RunMarker = {};
    if (typeof parsed.start_step === 'number') marker.start_step = parsed.start_step;
    if (typeof parsed.archive === 'string') marker.archive = parsed.archive;
    return marker;
  } catch {
    return null;
  }
}

export function extractFoundStep(logText: string): number | null {
  const match = FOUND_STEP.exec(logText);
  if (!match) return null;
  const value = Number(match[1]);
  return Number.isFinite(value) ? value : null;
}

const SAVED_STEP_PATTERNS = [/Saving at step (\d+)/g, /Saved checkpoint to [^\n]*?_(\d{9})\.(?:safetensors|pt)/g];

/** Highest checkpoint step mentioned in a run log. This lets the timeline show
 *  where a run actually paused even if its newest checkpoint was deleted. */
export function extractLastSavedStep(logText: string): number | null {
  let highest: number | null = null;
  for (const pattern of SAVED_STEP_PATTERNS) {
    pattern.lastIndex = 0;
    let match: RegExpExecArray | null;
    while ((match = pattern.exec(logText)) !== null) {
      const value = Number(match[1]);
      if (Number.isFinite(value)) highest = highest === null ? value : Math.max(highest, value);
    }
  }
  return highest;
}

export function startStepFromConfig(config: unknown): number | null {
  const value = getAtPath(config, ['config', 'process', 0, 'train', 'start_step']);
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

/** Remove per-run values that are injected at launch and would otherwise show
 *  up as a spurious diff on every run. */
export function normalizeHistoryConfig(config: unknown): unknown {
  if (!config || typeof config !== 'object') return config;
  let copy: unknown;
  try {
    copy = JSON.parse(JSON.stringify(config));
  } catch {
    return config;
  }
  if (!copy || typeof copy !== 'object') return copy;

  const jobConfig = copy as Record<string, any>;
  delete jobConfig.meta;

  const processes = jobConfig.config?.process;
  if (Array.isArray(processes)) {
    for (const process of processes) {
      if (!process || typeof process !== 'object') continue;
      delete process.sqlite_db_path;
      if (process.engine && typeof process.engine === 'object') {
        delete process.engine.job_folder;
        if (Object.keys(process.engine).length === 0) delete process.engine;
      }
    }
  }

  return copy;
}

/** The log only contains a process config; wrap it in the job-level shape the
 *  editor and archives use so all revisions are directly comparable. */
export function wrapProcessConfig(processConfig: unknown, jobName: string, jobType = 'extension'): unknown {
  return {
    job: jobType,
    config: {
      name: jobName,
      process: [processConfig],
    },
  };
}

function archiveDetails(archive: ArchiveSource): {
  config: unknown;
  startStep: number | null;
  createdAt: string;
} {
  const raw = archive.data;
  const data = raw && typeof raw === 'object' ? (raw as Record<string, any>) : {};
  const config = normalizeHistoryConfig('config' in data ? data.config : raw);
  const startStep =
    typeof data.start_step === 'number' && Number.isFinite(data.start_step)
      ? data.start_step
      : startStepFromConfig(config);
  const createdAt = typeof data.created_at === 'string' ? data.created_at : archive.mtime;
  return { config, startStep, createdAt };
}

function timestamp(value: string | null): number {
  if (!value) return 0;
  const parsed = Date.parse(value);
  return Number.isFinite(parsed) ? parsed : 0;
}

interface PendingRevision extends Omit<ConfigRevision, 'id' | 'runIndex' | 'endStep' | 'warnings'> {
  sortKey: string;
  order: number;
}

function markerArchive(archives: ArchiveSource[], marker: RunMarker): ArchiveSource | undefined {
  if (!marker.archive) return undefined;
  const normalized = marker.archive.replace(/\\/g, '/');
  const basename = normalized.split('/').pop();
  return archives.find(archive => {
    const file = archive.file.replace(/\\/g, '/');
    return file === normalized || file.endsWith(`/${normalized}`) || file.split('/').pop() === basename;
  });
}

export function assembleConfigHistory(input: AssembleHistoryInput): ConfigHistory {
  const pending: PendingRevision[] = [];
  const usedArchives = new Set<ArchiveSource>();
  let order = 0;
  const jobType =
    input.jobConfig && typeof input.jobConfig === 'object'
      ? String((input.jobConfig as Record<string, any>).job || 'extension')
      : 'extension';

  for (const log of input.logs) {
    const marker = extractRunMarker(log.text);
    const dump = extractConfigDump(log.text);
    const foundStep = extractFoundStep(log.text);

    if (marker?.archive) {
      const archive = markerArchive(input.archives, marker);
      if (archive) {
        usedArchives.add(archive);
        const details = archiveDetails(archive);
        pending.push({
          startStep: details.startStep ?? marker.start_step ?? foundStep ?? 0,
          lastSavedStep: extractLastSavedStep(log.text),
          createdAt: details.createdAt,
          source: 'archive',
          logName: log.name,
          archive: archive.file,
          config: details.config,
          sortKey: details.createdAt,
          order: order++,
        });
        continue;
      }
    }

    if (!dump) continue;

    const config = normalizeHistoryConfig(wrapProcessConfig(dump, input.jobName, jobType));
    const startStep =
      (typeof marker?.start_step === 'number' ? marker.start_step : null) ??
      startStepFromConfig(config) ??
      foundStep ??
      0;

    pending.push({
      startStep,
      lastSavedStep: extractLastSavedStep(log.text),
      createdAt: log.mtime,
      source: 'log',
      logName: log.name,
      config,
      sortKey: log.mtime,
      order: order++,
    });
  }

  for (const archive of input.archives) {
    if (usedArchives.has(archive)) continue;
    const details = archiveDetails(archive);
    pending.push({
      startStep: details.startStep,
      lastSavedStep: null,
      createdAt: details.createdAt,
      source: 'archive',
      archive: archive.file,
      config: details.config,
      sortKey: details.createdAt,
      order: order++,
    });
  }

  if (pending.length === 0 && input.yamlConfig) {
    const config = normalizeHistoryConfig(input.yamlConfig.config);
    pending.push({
      startStep: startStepFromConfig(config),
      lastSavedStep: null,
      createdAt: input.yamlConfig.mtime,
      source: 'config-yaml',
      config,
      sortKey: input.yamlConfig.mtime,
      order: order++,
    });
  }

  pending.sort((a, b) => {
    const timeDiff = timestamp(a.sortKey) - timestamp(b.sortKey);
    if (timeDiff !== 0) return timeDiff;
    const stepA = a.startStep ?? Number.MAX_SAFE_INTEGER;
    const stepB = b.startStep ?? Number.MAX_SAFE_INTEGER;
    if (stepA !== stepB) return stepA - stepB;
    if (a.source !== b.source) return a.source === 'archive' ? -1 : 1;
    return a.order - b.order;
  });

  // The same run can be seen twice (archive + log). Only collapse that pair;
  // two genuine runs with the same config and step should both stay visible.
  const deduped: PendingRevision[] = [];
  const seen = new Map<string, number>();
  for (const revision of pending) {
    const key = `${revision.startStep ?? 'unknown'}|${stableStringify(revision.config)}`;
    const existingIndex = seen.get(key);
    if (existingIndex === undefined) {
      seen.set(key, deduped.length);
      deduped.push(revision);
      continue;
    }

    const existing = deduped[existingIndex];
    const crossSource = existing.source !== revision.source;
    const pairIsLogAndArchive = crossSource && (existing.source === 'archive' || revision.source === 'archive');
    if (pairIsLogAndArchive) {
      const archiveRevision = existing.source === 'archive' ? existing : revision;
      const logRevision = existing.source === 'log' ? existing : revision;
      const savedSteps = [archiveRevision.lastSavedStep, logRevision.lastSavedStep].filter(
        (value): value is number => typeof value === 'number',
      );
      deduped[existingIndex] = {
        ...archiveRevision,
        logName: archiveRevision.logName ?? logRevision.logName,
        lastSavedStep: savedSteps.length > 0 ? Math.max(...savedSteps) : null,
      };
    } else {
      seen.set(key, deduped.length);
      deduped.push(revision);
    }
  }

  const revisions: ConfigRevision[] = [];
  const warnings: string[] = [];

  if (deduped.length === 0) {
    warnings.push('No run history found. Showing the saved configuration only.');
  }

  for (let index = 0; index < deduped.length; index += 1) {
    const revision = deduped[index];
    const next = deduped[index + 1];
    const revisionWarnings: string[] = [];

    const endCandidates: number[] = [];
    if (next && next.startStep !== null) endCandidates.push(next.startStep);
    if (revision.lastSavedStep !== null) endCandidates.push(revision.lastSavedStep);
    if (!next && input.jobStep !== null) endCandidates.push(input.jobStep);
    const validEnds =
      revision.startStep === null ? [] : endCandidates.filter(step => step >= (revision.startStep as number));
    const endStep = validEnds.length > 0 ? Math.max(...validEnds) : null;

    if (revision.startStep === null) {
      revisionWarnings.push('Resume step unknown.');
    }

    const previous = index > 0 ? revisions[index - 1] : null;
    const previousReference = previous ? (previous.endStep !== null ? previous.endStep : previous.startStep) : null;
    if (revision.startStep !== null && previousReference !== null && revision.startStep < previousReference) {
      revisionWarnings.push('Step moved backwards (checkpoint deleted or save root changed).');
    }

    revisions.push({
      ...revision,
      id: `run-${index + 1}`,
      runIndex: index + 1,
      endStep,
      warnings: revisionWarnings,
    });
  }

  let draft: ConfigDraft | null = null;
  const savedConfig = normalizeHistoryConfig(input.jobConfig);
  if (savedConfig) {
    if (revisions.length === 0) {
      draft = { config: savedConfig, createdAt: input.jobUpdatedAt, reason: 'no-runs' };
    } else if (!configsEqual(revisions[revisions.length - 1].config, savedConfig)) {
      draft = { config: savedConfig, createdAt: input.jobUpdatedAt, reason: 'edited' };
    }
  }

  return { revisions, draft, warnings };
}
