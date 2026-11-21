import fs from 'fs';
import path from 'path';
import { createHash } from 'crypto';
import prisma from '@/server/prisma';
import { getDatasetsRoot } from '@/server/settings';
import { getEvaluationRoot, getJobEvaluationFolder, isValidRunId, type EvalJobRef } from '@/server/evaluationStore';

/**
 * A jobless Evaluate context: a dataset plus the base-model settings used to
 * generate against it. It is deliberately not a Prisma job, so it never enters
 * the training queue or the Jobs table. The folder layout mirrors a job's
 * evaluation folder, with a context.json next to runs/.
 */
export interface StubEvaluationContext {
  version: 1;
  id: string;
  name: string;
  created_at: string;
  updated_at: string;
  dataset: string;
  caption_ext: string;
  arch: string;
  model: Record<string, any>;
  sample: Record<string, any>;
  trigger_word: string | null;
  jobConfig: Record<string, any>;
}

export interface CreateStubContextInput {
  name?: string;
  dataset: string;
  arch: string;
  model?: Record<string, any>;
  sample?: Record<string, any>;
  triggerWord?: string | null;
}

export interface EvaluationRef {
  kind: 'job' | 'dataset';
  ref: EvalJobRef;
  /** Present for dataset/base-model contexts. */
  context?: StubEvaluationContext;
}

const CONTEXT_FILE = 'context.json';
const CONTEXT_ID_RE = /^ctx_[a-f0-9]{8,32}$/i;

const isUnder = (candidate: string, root: string): boolean => {
  const resolved = path.resolve(candidate);
  const base = path.resolve(root);
  return resolved === base || resolved.startsWith(base + path.sep);
};

const safeDatasetName = (value: unknown): string => {
  const name = String(value ?? '').trim();
  if (!name || name === '.' || name === '..') throw new Error('A dataset name is required');
  if (name.includes('/') || name.includes('\\') || name.includes('\0')) {
    throw new Error('Dataset name must be a single folder name');
  }
  return name;
};

const safeContextName = (value: string | undefined, dataset: string, arch: string): string => {
  const raw = (value || `${dataset} · ${arch}`).trim();
  return raw.replace(/\s+/g, ' ').slice(0, 120) || `${dataset} · ${arch}`;
};

const contextIdFor = (dataset: string, arch: string, modelPath: string): string => {
  const hash = createHash('sha1')
    .update(`${dataset}\n${arch}\n${modelPath}`)
    .digest('hex')
    .slice(0, 12);
  return `ctx_${hash}`;
};

const contextFile = async (ref: EvalJobRef): Promise<string> =>
  path.join(await getJobEvaluationFolder(ref), CONTEXT_FILE);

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

const isStubContext = (value: any): value is StubEvaluationContext =>
  !!value &&
  value.version === 1 &&
  typeof value.id === 'string' &&
  CONTEXT_ID_RE.test(value.id) &&
  typeof value.name === 'string' &&
  typeof value.dataset === 'string' &&
  typeof value.arch === 'string';

export const listStubContexts = async (): Promise<StubEvaluationContext[]> => {
  const root = await getEvaluationRoot();
  let entries: fs.Dirent[];
  try {
    entries = await fs.promises.readdir(root, { withFileTypes: true });
  } catch {
    return [];
  }
  const contexts: StubEvaluationContext[] = [];
  for (const entry of entries) {
    if (!entry.isDirectory() || entry.name.startsWith('.')) continue;
    const context = await readJson<StubEvaluationContext>(path.join(root, entry.name, CONTEXT_FILE));
    if (isStubContext(context)) contexts.push(context);
  }
  contexts.sort((a, b) => String(b.updated_at).localeCompare(String(a.updated_at)));
  return contexts;
};

export const readStubContext = async (id: string): Promise<StubEvaluationContext | null> => {
  if (!CONTEXT_ID_RE.test(String(id || ''))) return null;
  const contexts = await listStubContexts();
  return contexts.find(context => context.id === id) || null;
};

/** Resolve either a training job id or a base-model context id. */
export const resolveEvaluationRef = async (id: string): Promise<EvaluationRef | null> => {
  if (!isValidRunId(id) && !/^[a-f0-9-]{8,}$/i.test(id)) return null;
  const job = await prisma.job.findUnique({ where: { id }, select: { id: true, name: true } });
  if (job) return { kind: 'job', ref: { id: job.id, name: job.name } };
  const context = await readStubContext(id);
  if (context) return { kind: 'dataset', ref: { id: context.id, name: context.name }, context };
  return null;
};

export const createStubContext = async (input: CreateStubContextInput): Promise<StubEvaluationContext> => {
  const dataset = safeDatasetName(input.dataset);
  const datasetsRoot = path.resolve(await getDatasetsRoot());
  const datasetPath = path.resolve(datasetsRoot, dataset);
  if (!isUnder(datasetPath, datasetsRoot) || datasetPath === datasetsRoot) {
    throw new Error('Invalid dataset name');
  }
  const stat = await fs.promises.stat(datasetPath).catch(() => null);
  if (!stat?.isDirectory()) throw new Error('Dataset not found');

  const arch = String(input.arch || '').trim();
  if (!arch) throw new Error('A model architecture is required');

  const model: Record<string, any> = { ...(input.model || {}), arch };
  const modelPath = typeof model.name_or_path === 'string' ? model.name_or_path : '';
  const triggerWord =
    typeof input.triggerWord === 'string' && input.triggerWord.trim() !== ''
      ? input.triggerWord.trim()
      : null;
  const sample = { ...(input.sample || {}) };
  const id = contextIdFor(dataset, arch, modelPath);
  const requestedName = safeContextName(input.name, dataset, arch);
  const existing = await readStubContext(id);
  const name = existing?.name || requestedName;
  const ref = { id, name };
  const folder = await getJobEvaluationFolder(ref);
  await fs.promises.mkdir(folder, { recursive: true });

  const now = new Date().toISOString();
  const jobConfig = {
    config: {
      process: [
        {
          model,
          network: { type: 'lora' },
          train: { trigger_word: triggerWord },
          sample,
        },
      ],
    },
  };
  const context: StubEvaluationContext = {
    version: 1,
    id,
    name,
    created_at: existing?.created_at || now,
    updated_at: now,
    dataset,
    caption_ext: 'txt',
    arch,
    model,
    sample,
    trigger_word: triggerWord,
    jobConfig,
  };
  await writeJsonAtomic(path.join(folder, CONTEXT_FILE), context);
  return context;
};

export const deleteStubContext = async (id: string): Promise<void> => {
  const context = await readStubContext(id);
  if (!context) throw new Error('Context not found');
  const folder = await getJobEvaluationFolder({ id: context.id, name: context.name });
  const root = await getEvaluationRoot();
  if (!isUnder(folder, root)) throw new Error('Invalid context path');
  await fs.promises.rm(folder, { recursive: true, force: true });
};

/** Dataset folder resolved for a stored context. */
export const contextDataset = async (
  context: StubEvaluationContext,
): Promise<{ name: string; path: string; caption_ext: string; exists: boolean; outside_root: boolean }> => {
  const root = path.resolve(await getDatasetsRoot());
  const folder = path.resolve(root, context.dataset);
  const inside = isUnder(folder, root) && folder !== root;
  let exists = false;
  try {
    exists = inside && (await fs.promises.stat(folder)).isDirectory();
  } catch {
    exists = false;
  }
  return {
    name: context.dataset,
    path: inside ? folder : '',
    caption_ext: context.caption_ext || 'txt',
    exists,
    outside_root: !inside,
  };
};
