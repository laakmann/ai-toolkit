import fs from 'fs';
import path from 'path';
import { getDatasetsRoot, getTrainingFolder } from '@/server/settings';
import { getProcessConfig, selectCheckpoints, type CheckpointChoice } from '@/helpers/previewJob';

export interface EvaluationDataset {
  /** Path relative to DATASETS_FOLDER, using forward slashes for display. */
  name: string;
  /** Absolute folder path. */
  path: string;
  caption_ext: string;
  /** Dataset-level trigger; falls back to the job trigger when absent. */
  trigger_word: string | null;
  exists: boolean;
  /** True when the job points outside DATASETS_FOLDER; it cannot be browsed. */
  outside_root: boolean;
}

export const parseJobConfig = (raw: unknown): any | null => {
  if (raw && typeof raw === 'object') return raw;
  if (typeof raw !== 'string' || raw.trim() === '') return null;
  try {
    return JSON.parse(raw);
  } catch {
    return null;
  }
};

export const normalizeCaptionExt = (ext: unknown): string => {
  const value = String(ext ?? '')
    .replace(/^\.+/, '')
    .trim()
    .toLowerCase();
  return /^[a-z0-9][a-z0-9_-]*$/.test(value) ? value : 'txt';
};

const isUnderRoot = (candidate: string, root: string): boolean => {
  const resolved = path.resolve(candidate);
  return resolved === root || resolved.startsWith(root + path.sep);
};

const resolveDatasetFolder = (folderPath: string, datasetsRoot: string): string => {
  if (path.isAbsolute(folderPath)) return path.resolve(folderPath);
  // Training configs are written relative to the toolkit root, but older configs
  // may use a path relative to DATASETS_FOLDER. Try both before giving up.
  const fromToolkitRoot = path.resolve(path.dirname(datasetsRoot), folderPath);
  if (isUnderRoot(fromToolkitRoot, datasetsRoot)) return fromToolkitRoot;
  const fromDatasetsRoot = path.resolve(datasetsRoot, folderPath);
  if (isUnderRoot(fromDatasetsRoot, datasetsRoot)) return fromDatasetsRoot;
  return fromToolkitRoot;
};

/** The datasets a job was trained on, resolving their configured caption type. */
export const getJobDatasets = async (jobConfig: unknown): Promise<EvaluationDataset[]> => {
  const processConfig = getProcessConfig(jobConfig);
  const rawDatasets = Array.isArray(processConfig?.datasets) ? processConfig.datasets : [];
  const datasetsRoot = path.resolve(await getDatasetsRoot());
  const seen = new Set<string>();
  const datasets: EvaluationDataset[] = [];

  for (const entry of rawDatasets) {
    const folderPath = typeof entry?.folder_path === 'string' ? entry.folder_path.trim() : '';
    if (!folderPath) continue;
    const resolved = resolveDatasetFolder(folderPath, datasetsRoot);
    if (seen.has(resolved)) continue;
    seen.add(resolved);

    let exists = false;
    try {
      exists = (await fs.promises.stat(resolved)).isDirectory();
    } catch {
      exists = false;
    }

    const outside = !isUnderRoot(resolved, datasetsRoot);
    const relative = outside ? path.basename(resolved) : path.relative(datasetsRoot, resolved);
    const trigger =
      typeof entry?.trigger_word === 'string' && entry.trigger_word.trim() !== ''
        ? entry.trigger_word.trim()
        : null;
    datasets.push({
      name: (relative || path.basename(resolved)).split(path.sep).join('/'),
      path: resolved,
      caption_ext: normalizeCaptionExt(entry?.caption_ext),
      trigger_word: trigger,
      exists,
      outside_root: outside,
    });
  }

  return datasets;
};

/** Saved checkpoints for a job, newest step first. */
export const getJobCheckpoints = async (job: { id: string; name: string }): Promise<CheckpointChoice[]> => {
  const jobFolder = path.join(await getTrainingFolder(), job.name);
  let names: string[];
  try {
    names = (await fs.promises.readdir(jobFolder)).filter(name => /\.safetensors$/i.test(name));
  } catch {
    return [];
  }
  const files = names.map(name => path.join(jobFolder, name));
  return selectCheckpoints(files, job.name);
};
