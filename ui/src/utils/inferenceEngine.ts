'use client';

// Shared client side of the resident inference engine: the engine row, the
// reverse-proxy URL, starting/waiting for the process, and posting a
// generation. The Generate page and the sample preview both use these.
//
// The wire protocol itself (frames, latent previews) lives in
// ui/src/utils/engineStream.ts.

import { apiClient } from '@/utils/api';
import { startJob } from '@/utils/jobs';
import { startQueue } from '@/utils/queue';
import { defaultInferenceJobConfig } from '@/helpers/inferenceJobConfig';
import { isMac } from '@/helpers/basic';
import { readEngineFrames, type EngineFrame } from '@/utils/engineStream';

export interface EngineInfo {
  jobId: string;
  jobName: string;
  gpuIds: string;
  status: string;
  ready: boolean;
}

export interface EngineStatus {
  running: boolean;
  engine: EngineInfo | null;
  engines: EngineInfo[];
}

export interface EngineResultItem {
  request_id: string;
  path: string;
  relpath?: string;
  kind: string;
  ext: string;
  seed: number;
  width: number;
  height: number;
  num_frames?: number;
  fps?: number;
  seconds?: number;
  steps?: number;
  bytes?: number;
}

export const engineProxyUrl = (jobId: string | null | undefined, enginePath: string): string =>
  `/api/inference/${enginePath}${jobId ? `${enginePath.includes('?') ? '&' : '?'}job=${jobId}` : ''}`;

export const authHeaders = (): Record<string, string> => {
  const token = typeof window !== 'undefined' ? localStorage.getItem('AI_TOOLKIT_AUTH') : null;
  return token ? { Authorization: `Bearer ${token}` } : {};
};

export const fetchEngineStatus = (jobId?: string | null): Promise<EngineStatus> =>
  apiClient
    .get(`/api/inference/status${jobId ? `?job=${jobId}` : ''}`)
    .then(res => res.data as EngineStatus);

const findInferenceJob = async (name: string): Promise<{ id: string } | null> => {
  const jobs = await apiClient
    .get('/api/jobs', { params: { job_type: 'inference' } })
    .then(res => res.data.jobs || []);
  return jobs.find((job: any) => job.name === name) || null;
};

/**
 * Start (or reuse) the engine for one GPU and put it on that GPU's queue.
 *
 * Returns the job id; the engine is not ready yet. Poll `waitForEngineReady`
 * for progress.
 */
export const ensureInferenceEngine = async (gpuId: string): Promise<string> => {
  const gpu = isMac() ? 'mps' : gpuId;
  const name = `inference_engine_gpu${gpu}`;
  const existing = await findInferenceJob(name);
  const res = await apiClient.post('/api/jobs', {
    id: existing ? existing.id : null,
    name,
    gpu_ids: gpu,
    job_config: { ...defaultInferenceJobConfig, config: { ...defaultInferenceJobConfig.config, name } },
    job_type: 'inference',
  });
  await startJob(res.data.id);
  await startQueue(gpu);
  return res.data.id as string;
};

const delay = (ms: number) => new Promise(resolve => setTimeout(resolve, ms));

export interface WaitForEngineOptions {
  signal?: AbortSignal;
  /** Called on every poll with the engine row (or null once it disappears). */
  onStatus?: (engine: EngineInfo | null) => void;
  pollMs?: number;
  /** How long to wait for a queued engine before giving up. */
  timeoutMs?: number;
}

/**
 * Wait until the engine has published its endpoint.
 *
 * Resolves true when ready. Throws when the launch failed or the wait timed
 * out; a queued engine behind training can legitimately take a long time, so
 * the timeout is generous and the caller reports "queued" from onStatus.
 */
export const waitForEngineReady = async (
  jobId: string,
  { signal, onStatus, pollMs = 1500, timeoutMs = 30 * 60 * 1000 }: WaitForEngineOptions = {},
): Promise<void> => {
  const deadline = Date.now() + timeoutMs;
  while (true) {
    if (signal?.aborted) throw new Error('Cancelled');
    const status = await fetchEngineStatus(jobId).catch(() => null);
    const mine = status?.engines.find(engine => engine.jobId === jobId) ?? null;
    onStatus?.(mine);
    if (mine?.ready) return;
    if (!mine) {
      // the row vanished or was marked stopped: report the real reason
      const job = await apiClient
        .get('/api/jobs', { params: { id: jobId } })
        .then(res => res.data)
        .catch(() => null);
      if (!job || ['error', 'stopped', 'completed'].includes(job.status)) {
        throw new Error(job?.info ? `The engine did not start: ${job.info}` : 'The engine did not start.');
      }
    }
    if (Date.now() > deadline) throw new Error('Timed out waiting for the inference engine.');
    await delay(pollMs);
  }
};

/** POST a generation and return the streaming response. */
export const postEngineGenerate = async (
  jobId: string,
  body: unknown,
  signal?: AbortSignal,
): Promise<Response> => {
  const res = await fetch(engineProxyUrl(jobId, 'generate'), {
    method: 'POST',
    headers: { ...authHeaders(), 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok) throw new Error((await res.text()) || `HTTP ${res.status}`);
  return res;
};

export interface RunEngineGenerationOptions {
  signal?: AbortSignal;
  onFrame?: (frame: EngineFrame) => void;
  onRequestId?: (requestId: string) => void;
}

export interface EngineRunResult {
  requestId: string | null;
  results: EngineResultItem[];
}

/**
 * Run one generation to completion, collecting result frames.
 *
 * Result frames carry the engine's output path under its own `outputs/`
 * folder; persisting/copying it is the caller's job.
 */
export const runEngineGeneration = async (
  jobId: string,
  body: unknown,
  { signal, onFrame, onRequestId }: RunEngineGenerationOptions = {},
): Promise<EngineRunResult> => {
  const res = await postEngineGenerate(jobId, body, signal);
  const headerRequestId = res.headers.get('x-request-id');
  let requestId = headerRequestId;
  const results: EngineResultItem[] = [];

  await readEngineFrames(
    res,
    frame => {
      if (frame.header?.request_id) {
        requestId = frame.header.request_id;
        onRequestId?.(frame.header.request_id);
      }
      if (frame.header?.type === 'result') results.push(frame.header as EngineResultItem);
      onFrame?.(frame);
    },
    signal,
  );

  return { requestId, results };
};
