import fs from 'fs';
import path from 'path';
import { createHash, randomUUID } from 'crypto';
import { getDataRoot, getDatasetsRoot } from '@/server/settings';
import { getEngineOutputRoots } from '@/server/inferenceEngine';
import { canonicalPrompt, promptsMatch } from '@/helpers/evaluation';
import { captionPreview } from '@/helpers/captionText';
import { invalidateDatasetStatsCache } from '@/server/datasetStats';
import { invalidateCaptionIndex } from '@/server/captionIndex';

export interface EvalJobRef {
  id: string;
  name: string;
}

export interface EvalRunSource {
  dataset?: string;
  image_path: string;
  width?: number | null;
  height?: number | null;
  caption_ext?: string;
}

export interface EvalRunCheckpoint {
  path: string;
  step: number | null;
  label: string;
}

export interface EvalPromotion {
  dataset: string;
  path: string;
  at: string;
}

export interface EvalRunReview {
  starred?: boolean;
  /** 1-5, or null when unrated. */
  rating?: number | null;
  updated_at?: string;
}

export interface EvalRunSettings {
  version: 1;
  run_id: string;
  created_at: string;
  job: { id: string; name: string };
  source: EvalRunSource;
  checkpoint: EvalRunCheckpoint;
  prompt: {
    preview: string;
    hash: string;
    source_hash: string;
    modified: boolean;
    parent_run_id: string | null;
    trigger_injected?: boolean;
    trigger_word?: string | null;
    trigger_mode?: string | null;
  };
  model: Record<string, any>;
  sample: Record<string, any>;
  result: Record<string, any>;
  promotions: EvalPromotion[];
  review?: EvalRunReview;
}

export interface EvalRunSummary {
  id: string;
  created_at: string;
  source_image_path: string;
  dataset: string | null;
  checkpoint_path: string;
  checkpoint_step: number | null;
  checkpoint_label: string;
  width: number | null;
  height: number | null;
  seed: number | null;
  steps: number | null;
  /** Generation time reported by the engine, excluding model load. */
  seconds: number | null;
  prompt_preview: string;
  prompt_modified: boolean;
  parent_run_id: string | null;
  result_path: string;
  promotions: EvalPromotion[];
  starred: boolean;
  rating: number | null;
}

export interface SaveRunInput {
  job: EvalJobRef;
  sourcePath: string;
  prompt: string;
  sourcePrompt?: string;
  source: EvalRunSource;
  checkpoint: EvalRunCheckpoint;
  settings: { model: Record<string, any>; sample: Record<string, any> };
  result?: Record<string, any>;
  parentRunId?: string | null;
  /** Compare the user's prompt, not the trigger-substituted prompt, to the caption. */
  promptModified?: boolean;
  triggerInjected?: boolean;
  triggerWord?: string | null;
  triggerMode?: string | null;
}

export class EvaluationStoreError extends Error {
  status: number;

  constructor(message: string, status = 400) {
    super(message);
    this.name = 'EvaluationStoreError';
    this.status = status;
  }
}

const RUNS_DIR = 'runs';
const SETTINGS_FILE = 'settings.json';
const PROMPT_FILE = 'prompt.txt';
const SOURCE_PROMPT_FILE = 'source-prompt.txt';

const safeSegment = (value: string, fallback: string): string => {
  const cleaned = value
    .replace(/[^A-Za-z0-9._-]+/g, '_')
    .replace(/^\.+/, '')
    .slice(0, 120);
  return cleaned || fallback;
};

export const isValidRunId = (runId: unknown): runId is string =>
  typeof runId === 'string' && runId.length > 0 && !runId.includes('..') && /^[A-Za-z0-9_-]+$/.test(runId);

const hashPrompt = (text: string): string => createHash('sha1').update(canonicalPrompt(text)).digest('hex');

const isUnder = (candidate: string, root: string): boolean => {
  const resolved = path.resolve(candidate);
  const base = path.resolve(root);
  return resolved === base || resolved.startsWith(base + path.sep);
};

export const getEvaluationRoot = async (): Promise<string> => path.join(await getDataRoot(), 'evaluations');

export const getJobEvaluationFolder = async (job: EvalJobRef): Promise<string> =>
  path.join(await getEvaluationRoot(), `${safeSegment(job.name, 'job')}__${safeSegment(job.id, 'id')}`);

const getRunsFolder = async (job: EvalJobRef): Promise<string> =>
  path.join(await getJobEvaluationFolder(job), RUNS_DIR);

const getRunFolder = async (job: EvalJobRef, runId: string): Promise<string> => {
  if (!isValidRunId(runId)) throw new EvaluationStoreError('Invalid run id', 400);
  return path.join(await getRunsFolder(job), runId);
};

const readJson = async <T>(filePath: string): Promise<T | null> => {
  try {
    return JSON.parse(await fs.promises.readFile(filePath, 'utf8')) as T;
  } catch {
    return null;
  }
};

const writeJsonAtomic = async (filePath: string, value: unknown): Promise<void> => {
  const tmp = `${filePath}.tmp`;
  await fs.promises.writeFile(tmp, JSON.stringify(value, null, 2), 'utf8');
  await fs.promises.rename(tmp, filePath);
};

const summaryFromSettings = (settings: EvalRunSettings): EvalRunSummary => ({
  id: settings.run_id,
  created_at: settings.created_at,
  source_image_path: settings.source?.image_path || '',
  dataset: settings.source?.dataset || null,
  checkpoint_path: settings.checkpoint?.path || '',
  checkpoint_step: settings.checkpoint?.step ?? null,
  checkpoint_label: settings.checkpoint?.label || 'Base model',
  width: settings.result?.width ?? settings.sample?.width ?? null,
  height: settings.result?.height ?? settings.sample?.height ?? null,
  seed: settings.result?.seed ?? settings.sample?.seed ?? null,
  steps: settings.result?.steps ?? settings.sample?.num_inference_steps ?? null,
  seconds: typeof settings.result?.seconds === 'number' ? settings.result.seconds : null,
  prompt_preview: settings.prompt?.preview || '',
  prompt_modified: !!settings.prompt?.modified,
  parent_run_id: settings.prompt?.parent_run_id || null,
  result_path: '',
  promotions: Array.isArray(settings.promotions) ? settings.promotions : [],
  starred: settings.review?.starred === true,
  rating:
    typeof settings.review?.rating === 'number' && settings.review.rating >= 1 && settings.review.rating <= 5
      ? settings.review.rating
      : null,
});

/**
 * Copy one engine result into the evaluation store. The prompt goes into
 * prompt.txt; everything else (model, sample, source, checkpoint, hashes) goes
 * into settings.json, so the two can be consumed independently.
 */
export const saveEvaluationRun = async (input: SaveRunInput): Promise<EvalRunSummary> => {
  const sourcePath = path.resolve(String(input.sourcePath || ''));
  if (!sourcePath) throw new EvaluationStoreError('sourcePath is required', 400);

  const roots = await getEngineOutputRoots();
  if (!roots.some(root => isUnder(sourcePath, root))) {
    throw new EvaluationStoreError('sourcePath must be a file produced by the inference engine', 400);
  }

  let sourceStat: fs.Stats;
  try {
    sourceStat = await fs.promises.stat(sourcePath);
  } catch {
    throw new EvaluationStoreError('sourcePath does not exist', 400);
  }
  if (!sourceStat.isFile()) throw new EvaluationStoreError('sourcePath must be a file', 400);

  const runsFolder = await getRunsFolder(input.job);
  await fs.promises.mkdir(runsFolder, { recursive: true });

  let runId = `${Date.now()}_${randomUUID().slice(0, 8)}`;
  let runFolder = path.join(runsFolder, runId);
  if (fs.existsSync(runFolder)) {
    runId = `${runId}_${randomUUID().slice(0, 4)}`;
    runFolder = path.join(runsFolder, runId);
  }

  const tmpFolder = path.join(runsFolder, `.tmp-${runId}`);
  await fs.promises.rm(tmpFolder, { recursive: true, force: true });
  await fs.promises.mkdir(tmpFolder, { recursive: true });

  const prompt = String(input.prompt ?? '');
  const sourcePrompt = String(input.sourcePrompt ?? '');
  const modified =
    typeof input.promptModified === 'boolean' ? input.promptModified : !promptsMatch(sourcePrompt, prompt);
  const sample = { ...(input.settings?.sample || {}) };
  delete sample.prompt; // prompt.txt is the canonical copy
  const model = { ...(input.settings?.model || {}) };
  const result = { ...(input.result || {}) };
  const ext = path.extname(sourcePath).toLowerCase() || '.png';
  const imageName = `image${ext}`;
  const imagePath = path.join(runFolder, imageName);

  try {
    await fs.promises.copyFile(sourcePath, path.join(tmpFolder, imageName));
    await fs.promises.writeFile(path.join(tmpFolder, PROMPT_FILE), prompt, 'utf8');
    if (modified) {
      await fs.promises.writeFile(path.join(tmpFolder, SOURCE_PROMPT_FILE), sourcePrompt, 'utf8');
    }

    const settings: EvalRunSettings = {
      version: 1,
      run_id: runId,
      created_at: new Date().toISOString(),
      job: { id: input.job.id, name: input.job.name },
      source: {
        dataset: input.source?.dataset,
        image_path: String(input.source?.image_path || ''),
        width: input.source?.width ?? null,
        height: input.source?.height ?? null,
        caption_ext: input.source?.caption_ext,
      },
      checkpoint: {
        path: String(input.checkpoint?.path || ''),
        step: input.checkpoint?.step ?? null,
        label: String(input.checkpoint?.label || 'Base model'),
      },
      prompt: {
        preview: captionPreview(prompt),
        hash: hashPrompt(prompt),
        source_hash: hashPrompt(sourcePrompt),
        modified,
        parent_run_id: input.parentRunId || null,
        trigger_injected: input.triggerInjected === true,
        trigger_word: input.triggerWord || null,
        trigger_mode: input.triggerMode || null,
      },
      model,
      sample,
      result,
      promotions: [],
    };

    await writeJsonAtomic(path.join(tmpFolder, SETTINGS_FILE), settings);
    await fs.promises.rename(tmpFolder, runFolder);
    return {
      ...summaryFromSettings(settings),
      result_path: imagePath,
      promotions: [],
    };
  } catch (error: any) {
    await fs.promises.rm(tmpFolder, { recursive: true, force: true }).catch(() => {});
    if (error instanceof EvaluationStoreError) throw error;
    throw new EvaluationStoreError(`Could not save the evaluation: ${error?.message || error}`, 500);
  }
};

export const listEvaluationRuns = async (job: EvalJobRef, sourceImagePath?: string): Promise<EvalRunSummary[]> => {
  const runsFolder = await getRunsFolder(job);
  let entries: fs.Dirent[];
  try {
    entries = await fs.promises.readdir(runsFolder, { withFileTypes: true });
  } catch {
    return [];
  }

  const runs: EvalRunSummary[] = [];
  for (const entry of entries) {
    if (!entry.isDirectory() || entry.name.startsWith('.')) continue;
    const runFolder = path.join(runsFolder, entry.name);
    const settings = await readJson<EvalRunSettings>(path.join(runFolder, SETTINGS_FILE));
    if (!settings || !settings.run_id) continue;
    if (sourceImagePath && settings.source?.image_path !== sourceImagePath) continue;
    const imagePath = path.join(runFolder, `image${path.extname(settings.source?.image_path || '.png')}`);
    // The saved file's extension comes from the engine output; discover it from
    // the directory rather than trusting the source target's extension.
    let resultPath = imagePath;
    try {
      const names = await fs.promises.readdir(runFolder);
      const imageName = names.find(name => /^image\.[A-Za-z0-9]+$/.test(name));
      if (imageName) resultPath = path.join(runFolder, imageName);
    } catch {
      // keep the fallback path
    }
    runs.push({ ...summaryFromSettings(settings), result_path: resultPath });
  }

  runs.sort((a, b) => String(b.id).localeCompare(String(a.id)));
  return runs;
};

export interface FullEvaluationRun {
  settings: EvalRunSettings;
  prompt: string;
  sourcePrompt: string;
  resultPath: string;
}

export const readEvaluationRun = async (job: EvalJobRef, runId: string): Promise<FullEvaluationRun> => {
  const runFolder = await getRunFolder(job, runId);
  const settings = await readJson<EvalRunSettings>(path.join(runFolder, SETTINGS_FILE));
  if (!settings) throw new EvaluationStoreError('Run not found', 404);
  const prompt = await fs.promises.readFile(path.join(runFolder, PROMPT_FILE), 'utf8').catch(() => '');
  const sourcePrompt = await fs.promises.readFile(path.join(runFolder, SOURCE_PROMPT_FILE), 'utf8').catch(() => prompt);
  let resultPath = path.join(runFolder, 'image.png');
  try {
    const names = await fs.promises.readdir(runFolder);
    const imageName = names.find(name => /^image\.[A-Za-z0-9]+$/.test(name));
    if (imageName) resultPath = path.join(runFolder, imageName);
  } catch {
    // keep fallback
  }
  return { settings, prompt, sourcePrompt, resultPath };
};

export const deleteEvaluationRun = async (job: EvalJobRef, runId: string): Promise<void> => {
  const runFolder = await getRunFolder(job, runId);
  if (!isUnder(runFolder, await getRunsFolder(job))) {
    throw new EvaluationStoreError('Invalid run path', 400);
  }
  await fs.promises.rm(runFolder, { recursive: true, force: true });
};

const resultImagePath = async (runFolder: string): Promise<string> => {
  let resultPath = path.join(runFolder, 'image.png');
  try {
    const names = await fs.promises.readdir(runFolder);
    const imageName = names.find(name => /^image\.[A-Za-z0-9]+$/.test(name));
    if (imageName) resultPath = path.join(runFolder, imageName);
  } catch {
    // keep fallback
  }
  return resultPath;
};

export interface EvalReviewInput {
  starred?: boolean;
  rating?: number | null;
}

/**
 * Update the Review tickler for a run. Kept in settings.json next to the run so
 * the target image path and the exact prompt remain attached to the mark.
 */
export const updateEvaluationReview = async (
  job: EvalJobRef,
  runId: string,
  input: EvalReviewInput,
): Promise<EvalRunSummary> => {
  const runFolder = await getRunFolder(job, runId);
  const settings = await readJson<EvalRunSettings>(path.join(runFolder, SETTINGS_FILE));
  if (!settings) throw new EvaluationStoreError('Run not found', 404);

  const review: EvalRunReview = { ...(settings.review || {}) };
  if (typeof input.starred === 'boolean') review.starred = input.starred;
  if (input.rating === null) {
    delete review.rating;
  } else if (typeof input.rating === 'number' && Number.isFinite(input.rating)) {
    review.rating = Math.max(1, Math.min(5, Math.round(input.rating)));
  }
  review.updated_at = new Date().toISOString();

  const next: EvalRunSettings = { ...settings, review };
  await writeJsonAtomic(path.join(runFolder, SETTINGS_FILE), next);
  return {
    ...summaryFromSettings(next),
    result_path: await resultImagePath(runFolder),
  };
};

const safeDatasetName = (value: unknown): string => {
  const name = String(value ?? '').trim();
  if (!name || name === '.' || name === '..') {
    throw new EvaluationStoreError('A dataset name is required', 400);
  }
  if (name.includes('/') || name.includes('\\') || name.includes('\0')) {
    throw new EvaluationStoreError('Dataset name must be a single folder name', 400);
  }
  return name;
};

const safeCaptionExt = (value: unknown, prompt: string): string => {
  const cleaned = String(value ?? '')
    .replace(/^\.+/, '')
    .trim()
    .toLowerCase();
  if (/^[a-z0-9][a-z0-9_-]*$/.test(cleaned)) return cleaned;
  const trimmed = prompt.trim();
  if (trimmed.startsWith('{')) {
    try {
      JSON.parse(trimmed);
      return 'json';
    } catch {
      // not JSON
    }
  }
  return 'txt';
};

const uniquePath = async (folder: string, stem: string, ext: string): Promise<string> => {
  let candidate = path.join(folder, `${stem}${ext}`);
  for (let index = 2; ; index += 1) {
    try {
      await fs.promises.access(candidate);
      candidate = path.join(folder, `${stem}_${index}${ext}`);
    } catch {
      return candidate;
    }
  }
};

export interface PromoteInput {
  job: EvalJobRef;
  runIds: string[];
  datasetName: string;
  captionExt?: string;
}

export interface PromoteResult {
  dataset: string;
  count: number;
  files: string[];
}

/** Copy finished runs into a dataset, writing the prompt as the caption. */
export const promoteEvaluationRuns = async (input: PromoteInput): Promise<PromoteResult> => {
  const datasetName = safeDatasetName(input.datasetName);
  const datasetsRoot = path.resolve(await getDatasetsRoot());
  const datasetFolder = path.resolve(datasetsRoot, datasetName);
  if (!isUnder(datasetFolder, datasetsRoot) || datasetFolder === datasetsRoot) {
    throw new EvaluationStoreError('Invalid dataset name', 400);
  }
  await fs.promises.mkdir(datasetFolder, { recursive: true });

  const files: string[] = [];
  for (const runId of input.runIds) {
    const run = await readEvaluationRun(input.job, runId);
    const runFolder = await getRunFolder(input.job, runId);
    const prompt = run.prompt;
    const ext = safeCaptionExt(input.captionExt, prompt);
    const resultExt = path.extname(run.resultPath) || '.png';
    const sourceStem = path
      .basename(run.settings.source?.image_path || 'target')
      .replace(/\.[^/.]+$/, '')
      .replace(/[^A-Za-z0-9._-]+/g, '_')
      .slice(0, 48);
    const step = run.settings.checkpoint?.step;
    const stem = safeSegment(
      `eval_${input.job.name}_${step != null ? `step${step}` : 'base'}_${sourceStem}_${runId.slice(-6)}`,
      `eval_${runId}`,
    );
    const destination = await uniquePath(datasetFolder, stem, resultExt);
    await fs.promises.copyFile(run.resultPath, destination);
    const captionPath = destination.replace(/\.[^/.]+$/, '') + `.${ext}`;
    await fs.promises.writeFile(captionPath, prompt, 'utf8');

    const promotions = [...(run.settings.promotions || [])];
    promotions.push({ dataset: datasetName, path: destination, at: new Date().toISOString() });
    await writeJsonAtomic(path.join(runFolder, SETTINGS_FILE), { ...run.settings, promotions });
    files.push(destination);
  }

  invalidateDatasetStatsCache(datasetFolder);
  invalidateCaptionIndex(datasetFolder);
  return { dataset: datasetName, count: files.length, files };
};
