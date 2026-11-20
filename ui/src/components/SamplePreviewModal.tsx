'use client';

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Dialog, DialogBackdrop, DialogPanel, DialogTitle, Button } from '@headlessui/react';
import { Job } from '@prisma/client';
import { FaExternalLinkAlt, FaPlay, FaRedo, FaTimes } from 'react-icons/fa';
import classNames from 'classnames';
import { apiClient } from '@/utils/api';
import { JobConfig, SampleItem } from '@/types';
import useGPUInfo from '@/hooks/useGPUInfo';
import { buildPreviewPayload, previewSupport, selectCheckpoints, type CheckpointChoice } from '@/helpers/previewJob';
import {
  ensureInferenceEngine,
  engineProxyUrl,
  fetchEngineStatus,
  runEngineGeneration,
  waitForEngineReady,
  type EngineInfo,
} from '@/utils/inferenceEngine';
import { encodeFilePathForUrl, isAudio, isText, isVideo } from '@/utils/basic';
import type { SampleRound } from '@/utils/sampleRounds';

interface Props {
  job: Job;
  open: boolean;
  onClose: () => void;
  /** The row being previewed; its unsaved prompt is used as-is. */
  sample: SampleItem | null;
  sampleIndex: number;
  prompt: string;
}

interface SavedPreview {
  id: string;
  path: string;
  url: string;
  sample_id?: string | null;
  checkpoint_step?: number | null;
  prompt?: string;
  created_at?: string;
}

type Phase = 'idle' | 'starting' | 'generating' | 'saving' | 'done' | 'error';

const errorText = (error: any): string =>
  error?.response?.data?.error || error?.response?.data?.message || error?.message || String(error);

const splitGpuIds = (value: string | null | undefined): string[] =>
  String(value || '')
    .split(',')
    .map(part => part.trim())
    .filter(Boolean);

const previewMedia = (url: string, alt: string) => {
  if (isVideo(url)) {
    return <video src={url} className="max-h-[50vh] w-auto max-w-full" controls loop playsInline />;
  }
  if (isAudio(url)) {
    return <audio src={url} controls className="w-full" />;
  }
  if (isText(url)) {
    return (
      <a href={url} target="_blank" rel="noreferrer" className="text-blue-300 underline text-sm">
        Open text preview
      </a>
    );
  }
  return <img src={url} alt={alt} className="max-h-[50vh] w-auto max-w-full object-contain" />;
};

/**
 * Preview one prompt with the inference engine.
 *
 * The engine loads the base model plus the job's saved LoRA checkpoint, so this
 * works while the trainer is stopped and never touches `samples/`. Results are
 * persisted under `<jobFolder>/previews/` next to their metadata.
 */
export default function SamplePreviewModal({ job, open, onClose, sample, sampleIndex, prompt }: Props) {
  const { gpuList } = useGPUInfo();
  const jobConfig = useMemo<JobConfig | null>(() => {
    try {
      return JSON.parse(job.job_config) as JobConfig;
    } catch {
      return null;
    }
  }, [job.job_config]);

  const support = useMemo(() => previewSupport(jobConfig), [jobConfig]);

  const [checkpoints, setCheckpoints] = useState<CheckpointChoice[]>([]);
  const [checkpointPath, setCheckpointPath] = useState<string>('');
  const [gpuId, setGpuId] = useState<string>('');
  const [busyJobs, setBusyJobs] = useState<{ gpuKey: string; gpus: string[] }[]>([]);
  const [lastSample, setLastSample] = useState<{ path: string; step: number | null } | null>(null);
  const [previews, setPreviews] = useState<SavedPreview[]>([]);
  const [selectedPreview, setSelectedPreview] = useState<SavedPreview | null>(null);

  const [phase, setPhase] = useState<Phase>('idle');
  const [statusLine, setStatusLine] = useState('');
  const [progress, setProgress] = useState<{ step: number; total: number | null } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [engine, setEngine] = useState<EngineInfo | null>(null);
  const [requestId, setRequestId] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const engineIdRef = useRef<string | null>(null);

  const sampleKey = sample?.id || `legacy:${sampleIndex}`;

  const reset = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    engineIdRef.current = null;
    setPhase('idle');
    setStatusLine('');
    setProgress(null);
    setError(null);
    setEngine(null);
    setRequestId(null);
    setSelectedPreview(null);
  }, []);

  useEffect(() => {
    if (!open) {
      reset();
      return;
    }
    let cancelled = false;
    reset();

    const load = async () => {
      // checkpoints
      try {
        const files = await apiClient
          .get(`/api/jobs/${job.id}/files`)
          .then(res => (res.data.files || []).map((file: any) => file.path as string));
        if (cancelled) return;
        const choices = selectCheckpoints(files, job.name);
        setCheckpoints(choices);
        setCheckpointPath(choices[0]?.path || '');
      } catch {
        // preview can still run with the base model
      }

      // last training sample for this slot
      try {
        const data = await apiClient.get(`/api/jobs/${job.id}/samples`).then(res => res.data);
        if (cancelled) return;
        const rounds: SampleRound[] = Array.isArray(data.rounds) ? data.rounds : [];
        for (let i = rounds.length - 1; i >= 0; i--) {
          const slot = rounds[i].slots.find(candidate => candidate.key === sampleKey && candidate.path);
          if (slot?.path) {
            setLastSample({ path: slot.path, step: rounds[i].step });
            break;
          }
        }
      } catch {
        // a job that never sampled simply has nothing to compare against
      }

      // preview history for this slot
      try {
        const data = await apiClient.get(`/api/jobs/${job.id}/previews`).then(res => res.data);
        if (cancelled) return;
        const all: SavedPreview[] = Array.isArray(data.previews) ? data.previews : [];
        setPreviews(all.filter(preview => !sample?.id || preview.sample_id === sample.id));
      } catch {
        // history is optional
      }

      // which GPUs have a trainer on them
      try {
        const data = await apiClient.get('/api/jobs').then(res => res.data);
        if (cancelled) return;
        const occupied: { gpuKey: string; gpus: string[] }[] = [];
        for (const row of data.jobs || []) {
          if (row.job_type === 'inference') continue;
          if (!['running', 'queued', 'stopping'].includes(row.status)) continue;
          const gpus = splitGpuIds(row.gpu_ids);
          if (gpus.length > 0) occupied.push({ gpuKey: String(row.gpu_ids || ''), gpus });
        }
        setBusyJobs(occupied);
        const busy = new Set(occupied.flatMap(entry => entry.gpus));
        const jobGpus = splitGpuIds(job.gpu_ids);
        // prefer the job's own GPU, then any free one
        const jobGpuFree = jobGpus.find(id => !busy.has(id));
        const firstFree = gpuList.map(gpu => `${gpu.index}`).find(id => !busy.has(id));
        setGpuId(jobGpuFree || firstFree || jobGpus[0] || gpuList[0]?.index?.toString() || '0');
      } catch {
        const jobGpus = splitGpuIds(job.gpu_ids);
        setGpuId(jobGpus[0] || gpuList[0]?.index?.toString() || '0');
      }
    };

    load();
    return () => {
      cancelled = true;
      abortRef.current?.abort();
    };
    // `reset` is stable; `sampleKey` changes when another row is previewed
  }, [open, job.id, job.name, job.gpu_ids, sampleKey, reset]);

  useEffect(() => {
    return () => abortRef.current?.abort();
  }, []);

  const busyGpuIds = useMemo(() => new Set(busyJobs.flatMap(entry => entry.gpus)), [busyJobs]);
  const activeJobOnGpu = busyJobs.find(entry => entry.gpus.includes(gpuId)) || null;
  // The worker's queue is keyed by the raw `gpu_ids` string. A trainer on the
  // same single GPU shares the preview engine's queue and runs first; a trainer
  // spanning several GPUs has a different queue, so the engine could load
  // beside it. Refuse that case rather than guessing.
  const sharesTrainerQueue = activeJobOnGpu ? activeJobOnGpu.gpuKey === gpuId : false;
  const gpuBlocked = Boolean(activeJobOnGpu && !sharesTrainerQueue);

  const generate = async () => {
    if (!support.supported) return;
    if (gpuBlocked) {
      setError(`GPU #${gpuId} is used by a multi-GPU training job. Pick a free GPU.`);
      return;
    }
    const abort = new AbortController();
    abortRef.current = abort;
    setPhase('starting');
    setError(null);
    setProgress(null);
    setSelectedPreview(null);

    try {
      // reuse a ready engine on this GPU, otherwise start one (it queues behind
      // a trainer on the same GPU rather than loading alongside it)
      const status = await fetchEngineStatus().catch(() => null);
      const existing = status?.engines.find(
        candidate => candidate.gpuIds === gpuId && candidate.status !== 'stopping',
      );
      let engineId = existing?.jobId || null;
      if (!engineId) {
        setStatusLine('Starting the inference engine…');
        engineId = await ensureInferenceEngine(gpuId);
      }
      if (!existing?.ready) {
        await waitForEngineReady(engineId, {
          signal: abort.signal,
          onStatus: current => {
            setEngine(current);
            setStatusLine(
              current?.status === 'queued'
                ? 'Queued behind training on this GPU…'
                : `Engine ${current?.status || 'starting'}…`,
            );
          },
        });
      }
      engineIdRef.current = engineId;
      if (abort.signal.aborted) return;

      const payload = buildPreviewPayload({
        jobConfig,
        sample: sample || { prompt },
        prompt,
        sampleIndex,
        checkpointPath: checkpointPath || null,
        // previewing without a checkpoint means "what the job started from"
        includeBaseLora: !checkpointPath,
      });

      setPhase('generating');
      setStatusLine('Generating…');
      const run = await runEngineGeneration(
        engineId,
        {
          ...payload,
          stream: { latents: 'raw', every_n_steps: 2, max_frames: 0 },
        },
        {
          signal: abort.signal,
          onRequestId: id => setRequestId(id),
          onFrame: ({ header }) => {
            if (header?.type === 'status') setStatusLine(header.message);
            if (header?.type === 'progress') setProgress({ step: header.step, total: header.total ?? null });
            if (header?.type === 'error') {
              setError(header.cancelled ? 'Cancelled' : header.message);
            }
          },
        },
      );

      const first = run.results[0];
      if (!first) throw new Error('The engine returned no output file.');

      setPhase('saving');
      setStatusLine('Saving preview…');
      const saved = await apiClient.post(`/api/jobs/${job.id}/previews`, {
        sourcePath: first.path,
        sampleId: sample?.id,
        index: sampleIndex,
        prompt: payload.sample.prompt,
        checkpoint: checkpointPath || null,
        checkpointStep: checkpoints.find(choice => choice.path === checkpointPath)?.step,
        settings: payload.sample,
        requestId: run.requestId,
      });
      const preview: SavedPreview = {
        ...saved.data.metadata,
        url: saved.data.url,
      };
      setPreviews(previous => [preview, ...previous]);
      setSelectedPreview(preview);
      setPhase('done');
      setStatusLine('Preview ready');
    } catch (e: any) {
      if (e?.name === 'AbortError' || e?.message === 'Cancelled') {
        setPhase('idle');
        setStatusLine('Cancelled');
      } else {
        setError(errorText(e));
        setPhase('error');
      }
    } finally {
      abortRef.current = null;
    }
  };

  const cancel = async () => {
    if (requestId && engineIdRef.current) {
      try {
        await apiClient.post(engineProxyUrl(engineIdRef.current, `cancel/${requestId}`));
      } catch {
        // the abort below still tears the stream down
      }
    }
    abortRef.current?.abort();
  };

  const busy = phase === 'starting' || phase === 'generating' || phase === 'saving';
  const shownPreview = selectedPreview;

  const settingsSummary = useMemo(() => {
    const sampleConfig = jobConfig?.config?.process?.[0]?.sample;
    const width = sample?.width ?? sampleConfig?.width ?? '?';
    const height = sample?.height ?? sampleConfig?.height ?? '?';
    const steps = sample?.sample_steps ?? sampleConfig?.sample_steps ?? '?';
    const guidance = sample?.guidance_scale ?? sampleConfig?.guidance_scale ?? '?';
    const seed =
      sample?.seed ??
      (sampleConfig?.walk_seed ? (sampleConfig?.seed ?? 0) + sampleIndex : sampleConfig?.seed) ??
      '?';
    return `${width} × ${height} · ${steps} steps · CFG ${guidance} · seed ${seed}`;
  }, [jobConfig, sample, sampleIndex]);

  return (
    <Dialog open={open} onClose={onClose} className="relative z-40">
      <DialogBackdrop
        transition
        className="fixed inset-0 bg-gray-900/75 transition-opacity data-closed:opacity-0 data-enter:duration-200 data-enter:ease-out data-leave:duration-150 data-leave:ease-in"
      />
      <div className="fixed inset-0 z-10 w-screen overflow-y-auto p-0 sm:p-4">
        <div className="flex min-h-full items-center justify-center">
          <DialogPanel className="w-full sm:max-w-5xl max-h-[95vh] flex flex-col rounded-none sm:rounded-lg bg-gray-800 text-gray-200 shadow-xl overflow-hidden">
            <div className="flex items-center justify-between gap-3 px-4 py-3 border-b border-gray-700">
              <div className="min-w-0">
                <DialogTitle as="h3" className="text-base font-semibold">
                  Preview Sample
                </DialogTitle>
                <p className="text-xs text-gray-400 truncate">
                  {job.name} · {settingsSummary}
                </p>
              </div>
              <Button
                onClick={onClose}
                title={busy ? 'Cancel and close' : 'Close'}
                className="p-2 rounded hover:bg-gray-700 text-gray-400 hover:text-gray-100"
              >
                <FaTimes />
              </Button>
            </div>

            {!support.supported ? (
              <div className="p-6 space-y-3 text-sm">
                <p className="rounded bg-amber-950/40 border border-amber-900 px-3 py-2 text-amber-200">
                  {support.reason}
                </p>
                <a
                  href="/generate"
                  className="inline-flex items-center gap-1.5 text-blue-300 hover:text-blue-200"
                >
                  <FaExternalLinkAlt /> Open the Generate page
                </a>
              </div>
            ) : (
              <>
                <div className="px-4 py-3 border-b border-gray-700 flex flex-wrap items-center gap-2 text-xs">
                  <label className="flex items-center gap-1.5">
                    <span className="text-gray-400">Checkpoint</span>
                    <select
                      value={checkpointPath}
                      onChange={event => setCheckpointPath(event.target.value)}
                      disabled={busy}
                      className="bg-gray-950 border border-gray-700 rounded px-2 py-1 text-gray-100 max-w-[28rem]"
                    >
                      <option value="">Base model (no checkpoint)</option>
                      {checkpoints.map(choice => (
                        <option key={choice.path} value={choice.path}>
                          {choice.label}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="flex items-center gap-1.5">
                    <span className="text-gray-400">GPU</span>
                    <select
                      value={gpuId}
                      onChange={event => setGpuId(event.target.value)}
                      disabled={busy}
                      className="bg-gray-950 border border-gray-700 rounded px-2 py-1 text-gray-100"
                    >
                      {gpuList.length === 0 && <option value={gpuId}>{gpuId}</option>}
                      {gpuList.map(gpu => (
                        <option key={gpu.index} value={`${gpu.index}`}>
                          GPU #{gpu.index}
                          {busyGpuIds.has(`${gpu.index}`) ? ' (busy)' : ''}
                        </option>
                      ))}
                    </select>
                  </label>
                  <div className="flex-1" />
                  {busy ? (
                    <Button
                      onClick={cancel}
                      className="flex items-center gap-1.5 px-3 py-1 rounded bg-red-700 hover:bg-red-600 text-white"
                    >
                      <FaTimes /> Cancel
                    </Button>
                  ) : (
                    <Button
                      onClick={generate}
                      disabled={gpuBlocked}
                      className={classNames('flex items-center gap-1.5 px-3 py-1 rounded text-white', {
                        'bg-blue-600 hover:bg-blue-500': !gpuBlocked,
                        'bg-gray-700/50 text-gray-500 cursor-not-allowed': gpuBlocked,
                      })}
                    >
                      {phase === 'done' ? <FaRedo /> : <FaPlay />} {phase === 'done' ? 'Regenerate' : 'Generate'}
                    </Button>
                  )}
                </div>

                {activeJobOnGpu && !busy && (
                  <div className="px-4 py-2 text-xs bg-amber-950/40 text-amber-200 border-b border-amber-900/50">
                    {gpuBlocked ? (
                      <>
                        GPU #{gpuId} is part of a running multi-GPU job. The preview engine cannot share it;
                        pick a free GPU above or wait for that job to finish.
                      </>
                    ) : (
                      <>
                        GPU #{gpuId} is training or queued. The preview engine joins that GPU&apos;s queue and
                        starts after the trainer releases it; pick a free GPU above to preview now.
                      </>
                    )}
                  </div>
                )}
                {support.warnings.map((warning, index) => (
                  <div
                    key={index}
                    className="px-4 py-2 text-xs bg-amber-950/40 text-amber-200 border-b border-amber-900/50"
                  >
                    {warning}
                  </div>
                ))}

                <div className="px-4 py-2 border-b border-gray-700 text-xs min-h-9">
                  <div className="flex items-center gap-2">
                    {busy && <span className="inline-block w-3 h-3 rounded-full border-2 border-blue-400 border-t-transparent animate-spin" />}
                    <span className={classNames(error ? 'text-red-300' : 'text-gray-300')}>
                      {error || statusLine || (engine ? `Engine ${engine.status}` : 'Ready')}
                    </span>
                    {progress && (
                      <span className="text-gray-500">
                        step {progress.step}
                        {progress.total ? ` / ${progress.total}` : ''}
                      </span>
                    )}
                  </div>
                  {progress && (
                    <div className="mt-1 h-1 w-full rounded bg-gray-700 overflow-hidden">
                      <div
                        className="h-full bg-blue-500 transition-all duration-150"
                        style={{
                          width: `${progress.total ? Math.min(100, (progress.step / progress.total) * 100) : 20}%`,
                        }}
                      />
                    </div>
                  )}
                </div>

                <div className="overflow-y-auto p-4 grid gap-4 sm:grid-cols-2">
                  <div>
                    <div className="text-xs text-gray-400 mb-1">
                      Last training sample
                      {lastSample?.step != null ? ` · step ${lastSample.step.toLocaleString()}` : ''}
                    </div>
                    <div className="rounded border border-gray-700 bg-gray-950 min-h-40 flex items-center justify-center overflow-hidden">
                      {lastSample ? (
                        previewMedia(`/api/img/${encodeFilePathForUrl(lastSample.path)}`, 'Last training sample')
                      ) : (
                        <span className="text-xs text-gray-500 p-6 text-center">
                          No training image for this prompt yet.
                        </span>
                      )}
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-gray-400 mb-1">Preview (inference render)</div>
                    <div className="rounded border border-gray-700 bg-gray-950 min-h-40 flex items-center justify-center overflow-hidden">
                      {shownPreview ? (
                        previewMedia(shownPreview.url, 'Preview')
                      ) : (
                        <span className="text-xs text-gray-500 p-6 text-center">
                          Generate to see this prompt with the selected checkpoint.
                        </span>
                      )}
                    </div>
                    {shownPreview && (
                      <div className="mt-1 text-[11px] text-gray-500 truncate" title={shownPreview.prompt}>
                        {shownPreview.checkpoint_step ? `checkpoint step ${shownPreview.checkpoint_step} · ` : 'base model · '}
                        {shownPreview.prompt}
                      </div>
                    )}
                  </div>
                </div>

                {previews.length > 0 && (
                  <div className="px-4 pb-3">
                    <div className="text-xs text-gray-400 mb-1">Earlier previews for this prompt</div>
                    <div className="flex gap-2 overflow-x-auto pb-1">
                      {previews.map(preview => (
                        <button
                          key={preview.id}
                          type="button"
                          onClick={() => setSelectedPreview(preview)}
                          className={classNames(
                            'h-14 w-14 shrink-0 rounded border overflow-hidden bg-black',
                            selectedPreview?.id === preview.id
                              ? 'border-blue-500'
                              : 'border-gray-700 hover:border-gray-500',
                          )}
                          title={`${preview.prompt || ''}${preview.checkpoint_step ? ` (step ${preview.checkpoint_step})` : ''}`}
                        >
                          {isVideo(preview.url) || isAudio(preview.url) ? (
                            <span className="flex h-full w-full items-center justify-center text-[10px] text-gray-400">
                              {isVideo(preview.url) ? 'video' : 'audio'}
                            </span>
                          ) : (
                            <img src={preview.url} alt="Earlier preview" className="h-full w-full object-cover" />
                          )}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                <div className="px-4 py-3 border-t border-gray-700 text-[11px] text-gray-500">
                  Previews use the latest saved checkpoint and the inference engine, not the live trainer. They
                  are representative rather than byte-identical, and are saved under the job&apos;s{' '}
                  <code>previews/</code> folder, never in the samples grid.
                </div>
              </>
            )}
          </DialogPanel>
        </div>
      </div>
    </Dialog>
  );
}
