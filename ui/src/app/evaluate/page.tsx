'use client';

import React, { Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useSearchParams } from 'next/navigation';
import {
  Clipboard,
  ExternalLink,
  FlaskConical,
  Layers,
  Loader2,
  PanelLeft,
  PanelRight,
  Pencil,
  Play,
  RefreshCw,
  Sparkles,
} from 'lucide-react';
import { TopBar } from '@/components/layout';
import { openConfirm } from '@/components/ConfirmModal';
import DatasetImageViewer from '@/components/DatasetImageViewer';
import CompareStage, { type CompareMode } from '@/components/evaluate/CompareStage';
import ImageBrowser, { type SearchScope } from '@/components/evaluate/ImageBrowser';
import RunControls from '@/components/evaluate/RunControls';
import RunHistory from '@/components/evaluate/RunHistory';
import BatchDialog from '@/components/evaluate/BatchDialog';
import ActivityPanel from '@/components/evaluate/ActivityPanel';
import RunListPanel from '@/components/evaluate/RunListPanel';
import RunReviewControls from '@/components/evaluate/RunReviewControls';
import ContextDialog from '@/components/evaluate/ContextDialog';
import PromoteDialog from '@/components/evaluate/PromoteDialog';
import type {
  EvaluationContext,
  EvaluationDatasetSummary,
  EvaluationImage,
  EvaluationRunSummary,
  EvalQueueItem,
  EvalSampleSettings,
  FullEvaluationRun,
  ImageRunStat,
  SizeMode,
  TriggerMode,
} from '@/components/evaluate/types';
import { buildPreviewPayload, type CheckpointChoice } from '@/helpers/previewJob';
import {
  MEGAPIXEL,
  effectiveSeed,
  evaluationResultFilename,
  evaluationTargetFilename,
  exactSizeForTarget,
  inferSizeMode,
  promptsMatch,
  sizeForAspect,
  sortEvaluationRuns,
  type EvalRunStripSort,
  type EvalSeedMode,
} from '@/helpers/evaluation';
import { parseBoundingBoxes } from '@/components/BoundingBoxOverlay';
import { encodeFilePathForUrl, getFilename } from '@/utils/basic';
import { apiClient } from '@/utils/api';
import {
  ensureInferenceEngine,
  engineProxyUrl,
  fetchEngineStatus,
  runEngineGeneration,
  type EngineStatus,
} from '@/utils/inferenceEngine';
import useGPUInfo from '@/hooks/useGPUInfo';
import usePollLoop from '@/hooks/usePollLoop';

interface JobRow {
  id: string;
  name: string;
  status: string;
  gpu_ids: string;
  updated_at: string;
}

interface PersistedEvaluateState {
  jobId?: string;
  selectedPath?: string | null;
  gpuId?: string;
  browserOpen?: boolean;
  sidebarOpen?: boolean;
  tab?: RightTab;
  megapixels?: number;
  triggerMode?: TriggerMode;
  compareMode?: CompareMode;
  seedMode?: EvalSeedMode;
  stripSort?: EvalRunStripSort;
}

type RightTab = 'run' | 'history' | 'activity' | 'recent' | 'review';

interface EvaluateDraft {
  prompt?: string;
  sample?: EvalSampleSettings;
  sizeMode?: SizeMode;
  megapixels?: number;
  checkpointPath?: string;
  triggerMode?: TriggerMode;
  updatedAt?: number;
}

const STORAGE_KEY = 'aitk_evaluate_page';
const QUEUE_PREFIX = 'aitk_evaluate_queue_';
const DRAFT_PREFIX = 'aitk_evaluate_drafts_v2';
const SEED_PREFIX = 'aitk_evaluate_seeds_v1';

const loadJsonMap = <T,>(key: string): Record<string, T> => {
  if (typeof window === 'undefined') return {};
  try {
    const raw = localStorage.getItem(key);
    const parsed = raw ? JSON.parse(raw) : {};
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {};
  } catch {
    return {};
  }
};

const saveJsonMap = (key: string, value: Record<string, unknown>) => {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // storage unavailable
  }
};

const evaluationDraftKey = (contextId: string, imagePath: string): string => `${contextId}::${imagePath}`;

const loadPersisted = (): PersistedEvaluateState => {
  if (typeof window === 'undefined') return {};
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    const parsed = raw ? (JSON.parse(raw) as PersistedEvaluateState) : {};
    // Older builds called the combined queue/recent tab "batch"; the caption
    // tab was folded into Run.
    if ((parsed.tab as string) === 'batch') parsed.tab = 'activity';
    if ((parsed.tab as string) === 'caption') parsed.tab = 'run';
    return parsed;
  } catch {
    return {};
  }
};

const loadQueue = (jobId: string): EvalQueueItem[] => {
  if (typeof window === 'undefined') return [];
  try {
    const raw = localStorage.getItem(`${QUEUE_PREFIX}${jobId}`);
    const parsed = raw ? JSON.parse(raw) : [];
    if (!Array.isArray(parsed)) return [];
    // A tab closed mid-run leaves a "running" row behind. Never silently
    // duplicate it: surface it as interrupted and let the user retry.
    return parsed
      .filter((item: EvalQueueItem) => item.status !== 'done' && item.status !== 'cancelled')
      .map((item: EvalQueueItem) => (item.status === 'running' ? { ...item, status: 'interrupted' as const } : item));
  } catch {
    return [];
  }
};

const saveQueue = (jobId: string, queue: EvalQueueItem[]) => {
  try {
    localStorage.setItem(`${QUEUE_PREFIX}${jobId}`, JSON.stringify(queue.slice(-500)));
  } catch {
    // storage unavailable
  }
};

const errorText = (error: any): string =>
  error?.response?.data?.error || error?.response?.data?.message || error?.message || String(error);

const sampleFromRunDetail = (detail: FullEvaluationRun, run?: EvaluationRunSummary): EvalSampleSettings => {
  const sample = detail.settings.sample || {};
  return {
    width: typeof sample.width === 'number' ? sample.width : run?.width || 1024,
    height: typeof sample.height === 'number' ? sample.height : run?.height || 1024,
    num_inference_steps: typeof sample.num_inference_steps === 'number' ? sample.num_inference_steps : run?.steps || 30,
    guidance_scale: typeof sample.guidance_scale === 'number' ? sample.guidance_scale : 4,
    seed: typeof sample.seed === 'number' ? sample.seed : (run?.seed ?? -1),
    negative_prompt: typeof sample.negative_prompt === 'string' ? sample.negative_prompt : '',
  };
};

/** Sampling equality for form dirtiness; a random seed is a preference, not an edit. */
const sameSampleForMode = (a: EvalSampleSettings, b: EvalSampleSettings, mode: EvalSeedMode): boolean =>
  a.width === b.width &&
  a.height === b.height &&
  a.num_inference_steps === b.num_inference_steps &&
  a.guidance_scale === b.guidance_scale &&
  (mode === 'random' || a.seed === b.seed) &&
  a.negative_prompt === b.negative_prompt;

const validTriggerMode = (value: unknown): TriggerMode | null =>
  value === 'aitk' || value === 'tokens' || value === 'off' ? value : null;

const defaultSampleFrom = (context: EvaluationContext | null): EvalSampleSettings => {
  const sample = context?.jobConfig?.config?.process?.[0]?.sample || {};
  return {
    width: typeof sample.width === 'number' ? sample.width : 1024,
    height: typeof sample.height === 'number' ? sample.height : 1024,
    num_inference_steps:
      typeof sample.sample_steps === 'number'
        ? sample.sample_steps
        : typeof sample.num_inference_steps === 'number'
          ? sample.num_inference_steps
          : 30,
    guidance_scale: typeof sample.guidance_scale === 'number' ? sample.guidance_scale : 4,
    seed: -1,
    negative_prompt:
      typeof sample.neg === 'string'
        ? sample.neg
        : typeof sample.negative_prompt === 'string'
          ? sample.negative_prompt
          : '',
  };
};

function EvaluatePageInner() {
  const searchParams = useSearchParams();
  const preferredJob = searchParams.get('job');
  const preferredImage = searchParams.get('image');
  const preferredDataset = searchParams.get('dataset');
  const { gpuList } = useGPUInfo();
  const persisted = useMemo(loadPersisted, []);

  const [jobs, setJobs] = useState<JobRow[]>([]);
  const [stubContexts, setStubContexts] = useState<EvaluationDatasetSummary['contexts']>([]);
  const [contextDialogOpen, setContextDialogOpen] = useState(false);
  const [jobId, setJobId] = useState<string>(preferredJob || persisted.jobId || '');
  const [context, setContext] = useState<EvaluationContext | null>(null);
  const [contextStatus, setContextStatus] = useState<'idle' | 'loading' | 'success' | 'error'>('idle');
  const [contextError, setContextError] = useState<string | null>(null);
  const firstContextLoadRef = useRef(true);

  const [selectedDatasets, setSelectedDatasets] = useState<string[]>([]);
  const [images, setImages] = useState<EvaluationImage[]>([]);
  const [imagesStatus, setImagesStatus] = useState<'idle' | 'loading' | 'success' | 'error'>('idle');
  const [query, setQuery] = useState('');
  const [scope, setScope] = useState<SearchScope>('both');
  const [imagesRefresh, setImagesRefresh] = useState(0);
  const forceRefreshRef = useRef(false);

  const [selectedPath, setSelectedPath] = useState<string | null>(preferredImage || persisted.selectedPath || null);
  const [caption, setCaption] = useState('');
  const [sourcePrompt, setSourcePrompt] = useState('');
  const [prompt, setPrompt] = useState('');
  const [captionRefresh, setCaptionRefresh] = useState(0);
  const [promptEditorPath, setPromptEditorPath] = useState<string | null>(null);
  const lastCaptionImageRef = useRef<string | null>(null);
  const lastCaptionRef = useRef('');
  const promptRef = useRef(prompt);
  useEffect(() => {
    promptRef.current = prompt;
  }, [prompt]);

  const [checkpointPath, setCheckpointPath] = useState('');
  const [sample, setSample] = useState<EvalSampleSettings>(defaultSampleFrom(null));
  const [sizeMode, setSizeMode] = useState<SizeMode>('aspect');
  const [megapixels, setMegapixels] = useState<number>(persisted.megapixels ?? 1);
  const [triggerMode, setTriggerMode] = useState<TriggerMode>(persisted.triggerMode || 'aitk');
  const [compareMode, setCompareMode] = useState<CompareMode>(persisted.compareMode || 'side');
  const [seedMode, setSeedMode] = useState<EvalSeedMode>(persisted.seedMode || 'random');
  const [stripSort, setStripSort] = useState<EvalRunStripSort>(persisted.stripSort || 'oldest');
  const selectedStripRef = useRef<HTMLButtonElement | null>(null);
  const [drafts, setDrafts] = useState<Record<string, EvaluateDraft>>(() => loadJsonMap(DRAFT_PREFIX));
  const [seedMemory, setSeedMemory] = useState<Record<string, number>>(() => loadJsonMap(SEED_PREFIX));
  const draftsRef = useRef(drafts);
  const seedMemoryRef = useRef(seedMemory);
  const seedModeRef = useRef(seedMode);
  const skipDefaultsForImageRef = useRef<string | null>(null);
  const defaultsImageRef = useRef<string | null>(null);
  useEffect(() => {
    draftsRef.current = drafts;
  }, [drafts]);
  useEffect(() => {
    seedMemoryRef.current = seedMemory;
  }, [seedMemory]);
  useEffect(() => {
    seedModeRef.current = seedMode;
  }, [seedMode]);
  useEffect(() => saveJsonMap(DRAFT_PREFIX, drafts), [drafts]);
  useEffect(() => saveJsonMap(SEED_PREFIX, seedMemory), [seedMemory]);

  const [runs, setRuns] = useState<EvaluationRunSummary[]>([]);
  const [runsStatus, setRunsStatus] = useState<'idle' | 'loading' | 'success' | 'error'>('idle');
  const [runsRefresh, setRunsRefresh] = useState(0);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [selectedRunDetail, setSelectedRunDetail] = useState<FullEvaluationRun | null>(null);
  const [loadedRun, setLoadedRun] = useState<FullEvaluationRun | null>(null);
  const pendingHydrationRef = useRef<{ imagePath: string; prompt: string; sourcePrompt: string } | null>(null);

  const [tab, setTab] = useState<RightTab>(persisted.tab || 'run');
  const [browserOpen, setBrowserOpen] = useState<boolean>(persisted.browserOpen ?? true);
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(persisted.sidebarOpen ?? true);
  const [unreadQueue, setUnreadQueue] = useState(0);
  const [unreadRecent, setUnreadRecent] = useState(0);
  const tabRef = useRef(tab);
  const contextRef = useRef(context);
  const captionRef = useRef(caption);
  const runsRef = useRef(runs);
  useEffect(() => {
    tabRef.current = tab;
  }, [tab]);
  useEffect(() => {
    contextRef.current = context;
  }, [context]);
  useEffect(() => {
    captionRef.current = caption;
  }, [caption]);
  useEffect(() => {
    runsRef.current = runs;
  }, [runs]);

  const [checkedImages, setCheckedImages] = useState<Set<string>>(new Set());
  const [queue, setQueue] = useState<EvalQueueItem[]>([]);
  const [queueJobId, setQueueJobId] = useState<string>('');
  const [batchRunning, setBatchRunning] = useState(false);
  const batchPauseRef = useRef(false);
  const batchRunningRef = useRef(false);
  const autoStartPendingRef = useRef(false);
  const queueRef = useRef<EvalQueueItem[]>([]);
  const executeRunRef = useRef<((options: RunOptions) => Promise<EvaluationRunSummary>) | null>(null);

  const [batchOpen, setBatchOpen] = useState(false);
  const [batchImages, setBatchImages] = useState<EvaluationImage[]>([]);
  const [batchTitle, setBatchTitle] = useState('Queue evaluation runs');
  const [batchPrompt, setBatchPrompt] = useState('');
  const [batchSample, setBatchSample] = useState<EvalSampleSettings>(defaultSampleFrom(null));
  const [batchInitialCheckpoints, setBatchInitialCheckpoints] = useState<string[]>([]);
  const [batchParentRunId, setBatchParentRunId] = useState<string | null>(null);
  const [batchPromptMode, setBatchPromptMode] = useState<'current' | 'caption'>('current');
  const [batchSizeMode, setBatchSizeMode] = useState<'current' | 'aspect' | 'exact'>('current');

  const [promoteRuns, setPromoteRuns] = useState<EvaluationRunSummary[] | null>(null);
  const [datasetNames, setDatasetNames] = useState<string[]>([]);

  const [engineStatus, setEngineStatus] = useState<EngineStatus | null>(null);
  const [health, setHealth] = useState<any>(null);
  const [gpuId, setGpuId] = useState<string>(persisted.gpuId || '');
  const [engineBusy, setEngineBusy] = useState(false);

  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState<{ step: number; total: number | null } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const requestIdRef = useRef<string | null>(null);

  const engineJobId = engineStatus?.engine?.jobId || null;
  const ready = !!engineStatus?.running;

  useEffect(() => {
    if (!gpuId && gpuList.length > 0) setGpuId(`${gpuList[0].index}`);
  }, [gpuList, gpuId]);

  useEffect(() => {
    try {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          jobId,
          selectedPath,
          gpuId,
          browserOpen,
          sidebarOpen,
          tab,
          megapixels,
          triggerMode,
          compareMode,
          seedMode,
          stripSort,
        } satisfies PersistedEvaluateState),
      );
    } catch {
      // storage unavailable
    }
  }, [
    jobId,
    selectedPath,
    gpuId,
    browserOpen,
    sidebarOpen,
    tab,
    megapixels,
    triggerMode,
    compareMode,
    seedMode,
    stripSort,
  ]);

  useEffect(() => {
    if (!notice) return;
    const timer = setTimeout(() => setNotice(null), 5000);
    return () => clearTimeout(timer);
  }, [notice]);

  const loadStubContexts = useCallback(async () => {
    try {
      const response = await apiClient.get('/api/evaluate/contexts');
      setStubContexts(Array.isArray(response.data?.contexts) ? response.data.contexts : []);
    } catch {
      setStubContexts([]);
    }
  }, []);

  // ---- per-image drafts ---------------------------------------------------
  const draftKeyFor = useCallback(
    (imagePath: string | null | undefined) => (jobId && imagePath ? evaluationDraftKey(jobId, imagePath) : ''),
    [jobId],
  );

  const getDraft = useCallback(
    (imagePath: string | null | undefined): EvaluateDraft | undefined => {
      const key = draftKeyFor(imagePath);
      return key ? draftsRef.current[key] : undefined;
    },
    [draftKeyFor],
  );

  const updateDraft = useCallback(
    (imagePath: string | null | undefined, patch: Partial<EvaluateDraft>) => {
      const key = draftKeyFor(imagePath);
      if (!key) return;
      setDrafts(current => {
        const previous = current[key] || {};
        const next: EvaluateDraft = { ...previous };
        if ('prompt' in patch) {
          if (!patch.prompt || promptsMatch(patch.prompt, captionRef.current)) delete next.prompt;
          else next.prompt = patch.prompt;
        }
        if (patch.sample) next.sample = patch.sample;
        if (patch.sizeMode) next.sizeMode = patch.sizeMode;
        if (typeof patch.megapixels === 'number') next.megapixels = patch.megapixels;
        if (patch.checkpointPath !== undefined) next.checkpointPath = patch.checkpointPath;
        if (patch.triggerMode) next.triggerMode = patch.triggerMode;
        const hasValues = Object.keys(next).some(entry => entry !== 'updatedAt');
        const merged = { ...current };
        if (hasValues) merged[key] = { ...next, updatedAt: Date.now() };
        else delete merged[key];
        draftsRef.current = merged;
        return merged;
      });
    },
    [draftKeyFor],
  );

  const clearDraft = useCallback(
    (imagePath: string | null | undefined) => {
      const key = draftKeyFor(imagePath);
      if (!key) return;
      setDrafts(current => {
        if (!(key in current)) return current;
        const next = { ...current };
        delete next[key];
        draftsRef.current = next;
        return next;
      });
    },
    [draftKeyFor],
  );

  const rememberSeed = useCallback(
    (imagePath: string | null | undefined, seed: number | null | undefined) => {
      const key = draftKeyFor(imagePath);
      if (!key || typeof seed !== 'number' || !Number.isFinite(seed) || seed < 0) return;
      setSeedMemory(current => {
        if (current[key] === seed) return current;
        const next = { ...current, [key]: seed };
        seedMemoryRef.current = next;
        return next;
      });
    },
    [draftKeyFor],
  );

  const latestRunSeed = useCallback((imagePath: string): number | null => {
    const latest = [...runsRef.current]
      .filter(run => run.source_image_path === imagePath && typeof run.seed === 'number' && run.seed >= 0)
      .sort((a, b) => b.created_at.localeCompare(a.created_at) || b.id.localeCompare(a.id))[0];
    return latest?.seed ?? null;
  }, []);

  const fixedSeedForImage = useCallback(
    (imagePath: string): number => {
      const key = draftKeyFor(imagePath);
      const remembered = key ? seedMemoryRef.current[key] : undefined;
      return remembered ?? latestRunSeed(imagePath) ?? 0;
    },
    [draftKeyFor, latestRunSeed],
  );

  // ---- jobs + context -----------------------------------------------------
  useEffect(() => {
    loadStubContexts();
    apiClient
      .get('/api/jobs', { params: { job_type: 'train' } })
      .then(response => {
        const list: JobRow[] = response.data.jobs || [];
        setJobs(list);
        if (preferredDataset) {
          setContextDialogOpen(true);
          return;
        }
        if (!jobId && list.length > 0) setJobId(preferredJob || list[0].id);
      })
      .catch(() => {});
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loadStubContexts]);

  useEffect(() => {
    if (!jobId) {
      setContext(null);
      setContextStatus('idle');
      return;
    }
    let cancelled = false;
    setContextStatus('loading');
    setContextError(null);
    setSelectedDatasets([]);
    setImages([]);
    setImagesStatus('idle');
    setRuns([]);
    apiClient
      .get('/api/evaluate/context', { params: { job: jobId } })
      .then(response => {
        if (cancelled) return;
        const next = response.data as EvaluationContext;
        setContext(next);
        setContextStatus('success');
        const datasets = next.datasets
          .filter(dataset => !dataset.outside_root && dataset.exists)
          .map(dataset => dataset.name);
        setSelectedDatasets(datasets);
        setCheckpointPath(next.checkpoints[0]?.path || '');
        setSample(defaultSampleFrom(next));
        setSizeMode('aspect');
        if (!firstContextLoadRef.current) setSelectedPath(null);
        firstContextLoadRef.current = false;
        setSelectedRunId(null);
        setSelectedRunDetail(null);
        setLoadedRun(null);
        pendingHydrationRef.current = null;
        defaultsImageRef.current = null;
        setRuns([]);
        setCheckedImages(new Set());
        setNotice(
          next.datasets.some(dataset => dataset.outside_root)
            ? 'Some datasets are outside DATASETS_FOLDER and cannot be browsed here.'
            : null,
        );
      })
      .catch(err => {
        if (cancelled) return;
        setContextStatus('error');
        setContextError(errorText(err));
      });
    return () => {
      cancelled = true;
    };
  }, [jobId]);

  useEffect(() => {
    apiClient
      .get('/api/datasets/list')
      .then(response => setDatasetNames(Array.isArray(response.data) ? response.data : []))
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (jobId || preferredDataset) return;
    if (jobs.length > 0) setJobId(jobs[0].id);
    else if (stubContexts.length > 0) setJobId(stubContexts[0].id);
  }, [jobId, jobs, stubContexts, preferredDataset]);

  // ---- image search -------------------------------------------------------
  const datasetKey = selectedDatasets.join('\n');
  const visibleSelection = (next: EvaluationImage[]) => {
    setSelectedPath(current => {
      if (current && next.some(image => image.path === current)) return current;
      const preferred = preferredImage ? next.find(image => image.path === preferredImage) : null;
      return preferred?.path || next[0]?.path || null;
    });
  };

  useEffect(() => {
    if (!jobId || selectedDatasets.length === 0) {
      setImages([]);
      setImagesStatus('success');
      return;
    }
    let cancelled = false;
    const refresh = forceRefreshRef.current;
    forceRefreshRef.current = false;
    const timer = setTimeout(
      () => {
        setImagesStatus('loading');
        apiClient
          .post('/api/evaluate/images', {
            jobId,
            datasets: selectedDatasets,
            query,
            scope,
            refresh,
          })
          .then(response => {
            if (cancelled) return;
            const triggers = new Map(
              (context?.datasets || []).map(dataset => [
                dataset.name,
                dataset.trigger_word || context?.triggerWord || null,
              ]),
            );
            const next: EvaluationImage[] = (response.data.images || []).map((image: EvaluationImage) => ({
              ...image,
              trigger_word: triggers.get(image.dataset) ?? context?.triggerWord ?? null,
            }));
            setImages(next);
            setImagesStatus('success');
            visibleSelection(next);
          })
          .catch(err => {
            if (cancelled) return;
            setImages([]);
            setImagesStatus('error');
            setError(errorText(err));
          });
      },
      query ? 250 : 0,
    );
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jobId, datasetKey, query, scope, imagesRefresh, context]);

  const selectedImage = useMemo(
    () => (selectedPath ? images.find(image => image.path === selectedPath) || null : null),
    [images, selectedPath],
  );

  const targetWidth = selectedImage?.width ?? null;
  const targetHeight = selectedImage?.height ?? null;

  // Restore a saved draft when you return to an image; otherwise reset the
  // form to fresh defaults so stale settings from the previous image cannot
  // masquerade as unsaved edits.
  useEffect(() => {
    if (!selectedPath) {
      defaultsImageRef.current = null;
      return;
    }
    if (defaultsImageRef.current === selectedPath) return;
    defaultsImageRef.current = selectedPath;

    if (skipDefaultsForImageRef.current === selectedPath) {
      skipDefaultsForImageRef.current = null;
      return;
    }

    const draft = getDraft(selectedPath);
    const base = defaultSampleFrom(contextRef.current);
    if (draft) {
      const draftSeed = draft.sample?.seed;
      const seed =
        seedModeRef.current === 'random'
          ? -1
          : typeof draftSeed === 'number' && draftSeed >= 0
            ? draftSeed
            : fixedSeedForImage(selectedPath);
      if (seedModeRef.current === 'random' && typeof draftSeed === 'number' && draftSeed >= 0) {
        rememberSeed(selectedPath, draftSeed);
      }
      setSample({ ...base, ...(draft.sample || {}), seed });
      if (draft.prompt !== undefined) setPrompt(draft.prompt);
      if (draft.sizeMode) setSizeMode(draft.sizeMode);
      if (typeof draft.megapixels === 'number') setMegapixels(draft.megapixels);
      if (draft.checkpointPath !== undefined) setCheckpointPath(draft.checkpointPath);
      if (draft.triggerMode) setTriggerMode(draft.triggerMode);
      return;
    }

    const seed = seedModeRef.current === 'fixed' ? fixedSeedForImage(selectedPath) : -1;
    setSample({ ...base, seed });
    setPrompt('');
    setSizeMode('aspect');
    setMegapixels(persisted.megapixels ?? 1);
    setCheckpointPath(contextRef.current?.checkpoints[0]?.path || '');
    setTriggerMode(persisted.triggerMode || 'aitk');
    // Deliberately keyed to the image: restore/reset once per image, not on
    // every context or draft update.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedPath, jobId]);

  useEffect(() => {
    if (!selectedImage) {
      setCaption('');
      setSourcePrompt('');
      setPrompt('');
      lastCaptionImageRef.current = null;
      lastCaptionRef.current = '';
      return;
    }
    let cancelled = false;
    const controller = new AbortController();
    const imageChanged = lastCaptionImageRef.current !== selectedImage.path;
    const previousCaption = lastCaptionRef.current;
    const draftPrompt = imageChanged ? getDraft(selectedImage.path)?.prompt : undefined;
    // A run selected from another image hydrates the prompt before/while this
    // fetch is in flight. Never let the caption seed overwrite it.
    if (pendingHydrationRef.current && pendingHydrationRef.current.imagePath !== selectedImage.path) {
      pendingHydrationRef.current = null;
    }
    const applyPendingHydration = (text: string) => {
      const pending = pendingHydrationRef.current;
      if (pending && pending.imagePath === selectedImage.path) {
        setCaption(text);
        setSourcePrompt(pending.sourcePrompt);
        setPrompt(pending.prompt);
        pendingHydrationRef.current = null;
        return true;
      }
      return false;
    };
    apiClient
      .post(
        '/api/caption/get',
        { imgPath: selectedImage.path, ext: selectedImage.caption_ext },
        { signal: controller.signal, transformResponse: [(data: any) => data] },
      )
      .then(response => {
        if (cancelled) return;
        const text = typeof response.data === 'string' ? response.data : '';
        if (!applyPendingHydration(text)) {
          setCaption(text);
          setSourcePrompt(text);
          // A saved draft prompt wins over the caption. On a caption reload,
          // only replace a prompt that still matched the old caption.
          if (imageChanged) setPrompt(draftPrompt !== undefined ? draftPrompt : text);
          else if (promptsMatch(promptRef.current, previousCaption)) setPrompt(text);
        }
        lastCaptionImageRef.current = selectedImage.path;
        lastCaptionRef.current = text;
      })
      .catch(err => {
        if (cancelled || err?.name === 'AbortError' || err?.code === 'ERR_CANCELED') return;
        if (!applyPendingHydration('')) {
          setCaption('');
          setSourcePrompt('');
          if (imageChanged) setPrompt(draftPrompt !== undefined ? draftPrompt : '');
        }
        lastCaptionImageRef.current = selectedImage.path;
        lastCaptionRef.current = '';
      });
    return () => {
      cancelled = true;
      controller.abort();
    };
    // captionRefresh is a manual reload key; changing it must refetch.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedImage?.path, captionRefresh]);

  const sizeMultiple = context?.sizeMultiple || 16;
  const currentTriggerWord = selectedImage?.trigger_word || context?.triggerWord || null;

  useEffect(() => {
    if (!targetWidth || !targetHeight || sizeMode === 'custom') return;
    const size =
      sizeMode === 'exact'
        ? exactSizeForTarget(targetWidth, targetHeight, sizeMultiple)
        : sizeForAspect(targetWidth, targetHeight, {
            area: megapixels * MEGAPIXEL,
            multiple: sizeMultiple,
          });
    setSample(current =>
      current.width === size.width && current.height === size.height
        ? current
        : { ...current, width: size.width, height: size.height },
    );
  }, [targetWidth, targetHeight, sizeMode, megapixels, sizeMultiple]);

  const generatedSize = useMemo(() => {
    if (targetWidth && targetHeight && sizeMode !== 'custom') {
      return sizeMode === 'exact'
        ? exactSizeForTarget(targetWidth, targetHeight, sizeMultiple)
        : sizeForAspect(targetWidth, targetHeight, {
            area: megapixels * MEGAPIXEL,
            multiple: sizeMultiple,
          });
    }
    return { width: sample.width, height: sample.height };
  }, [targetWidth, targetHeight, sizeMode, megapixels, sizeMultiple, sample.width, sample.height]);

  const promptModified = !promptsMatch(caption, prompt);
  const promptBoxes = useMemo(() => parseBoundingBoxes(prompt), [prompt]);
  const captionBoxes = useMemo(() => parseBoundingBoxes(caption), [caption]);
  // The prompt is what the engine sees, so prefer its boxes; fall back to the
  // dataset caption for plain-text prompts that never carried any.
  const targetBoxes = promptBoxes ?? captionBoxes;

  // ---- form handlers ------------------------------------------------------
  // Every user edit writes a per-image draft. Navigation and run loading never
  // write one, so a confirmation only appears when there is something to lose.
  const handlePromptChange = (value: string) => {
    setPrompt(value);
    updateDraft(selectedPath, { prompt: value });
  };

  const handleResetPrompt = () => {
    setPrompt(caption);
    updateDraft(selectedPath, { prompt: caption });
  };

  const handleSampleChange = (patch: Partial<EvalSampleSettings>) => {
    const next = { ...sample, ...patch };
    setSample(next);
    updateDraft(selectedPath, { sample: next });
  };

  const handleSizeModeChange = (mode: SizeMode) => {
    if (mode === sizeMode) return;
    setSizeMode(mode);
    updateDraft(selectedPath, { sizeMode: mode });
  };

  const handleMegapixelsChange = (value: number) => {
    const next = Math.max(0.1, Math.min(16, value || 1));
    setMegapixels(next);
    updateDraft(selectedPath, { megapixels: next });
  };

  const handleCheckpointChange = (path: string) => {
    setCheckpointPath(path);
    updateDraft(selectedPath, { checkpointPath: path });
  };

  const handleTriggerModeChange = (mode: TriggerMode) => {
    setTriggerMode(mode);
    updateDraft(selectedPath, { triggerMode: mode });
  };

  const handleSeedModeChange = (mode: EvalSeedMode) => {
    if (mode === seedMode) return;
    if (mode === 'random') {
      if (seedMode === 'fixed' && sample.seed >= 0) rememberSeed(selectedPath, sample.seed);
      setSample(current => ({ ...current, seed: -1 }));
    } else {
      const seed =
        seedMode === 'fixed' && sample.seed >= 0 ? sample.seed : selectedPath ? fixedSeedForImage(selectedPath) : 0;
      setSample(current => ({ ...current, seed }));
    }
    setSeedMode(mode);
  };

  const handleCompareModeChange = (mode: CompareMode) => setCompareMode(mode);

  // ---- runs ---------------------------------------------------------------
  useEffect(() => {
    if (!jobId) {
      setRuns([]);
      return;
    }
    let cancelled = false;
    setRunsStatus('loading');
    apiClient
      .get('/api/evaluate/runs', { params: { job: jobId } })
      .then(response => {
        if (cancelled) return;
        setRuns(response.data.runs || []);
        setRunsStatus('success');
      })
      .catch(() => {
        if (cancelled) return;
        setRuns([]);
        setRunsStatus('error');
      });
    return () => {
      cancelled = true;
    };
  }, [jobId, runsRefresh]);

  const runsByImage = useMemo(() => {
    const map = new Map<string, ImageRunStat>();
    for (const run of runs) {
      if (!run.source_image_path) continue;
      const existing = map.get(run.source_image_path);
      if (!existing) {
        map.set(run.source_image_path, {
          count: 1,
          lastAt: run.created_at,
          modified: run.prompt_modified,
          lastRunId: run.id,
          lastSeconds: run.seconds,
        });
      } else {
        existing.count += 1;
        existing.modified = existing.modified || run.prompt_modified;
        if (run.created_at > existing.lastAt) {
          existing.lastAt = run.created_at;
          existing.lastRunId = run.id;
          existing.lastSeconds = run.seconds;
        }
      }
    }
    return map;
  }, [runs]);

  const imageRuns = useMemo(
    () =>
      selectedPath
        ? runs
            .filter(run => run.source_image_path === selectedPath)
            .sort((a, b) => b.created_at.localeCompare(a.created_at) || b.id.localeCompare(a.id))
        : [],
    [runs, selectedPath],
  );

  const recentRuns = useMemo(
    () => [...runs].sort((a, b) => b.created_at.localeCompare(a.created_at) || b.id.localeCompare(a.id)).slice(0, 100),
    [runs],
  );

  const stripRuns = useMemo(() => sortEvaluationRuns(imageRuns, stripSort), [imageRuns, stripSort]);
  useEffect(() => {
    selectedStripRef.current?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }, [selectedRunId, stripSort]);

  const reviewRuns = useMemo(
    () =>
      runs
        .filter(run => run.starred || run.rating != null)
        .sort(
          (a, b) =>
            (b.rating ?? 0) - (a.rating ?? 0) || b.created_at.localeCompare(a.created_at) || b.id.localeCompare(a.id),
        ),
    [runs],
  );

  const currentDraftKey = selectedPath && jobId ? evaluationDraftKey(jobId, selectedPath) : '';
  const rememberedSeed = currentDraftKey ? seedMemory[currentDraftKey] : undefined;
  const knownSeed =
    rememberedSeed ?? imageRuns.find(run => typeof run.seed === 'number' && run.seed >= 0)?.seed ?? null;

  useEffect(() => {
    if (!selectedPath) {
      setSelectedRunId(null);
      return;
    }
    setSelectedRunId(current =>
      current && imageRuns.some(run => run.id === current) ? current : imageRuns[0]?.id || null,
    );
  }, [selectedPath, imageRuns]);

  const selectedRun = useMemo(
    () => imageRuns.find(run => run.id === selectedRunId) || null,
    [imageRuns, selectedRunId],
  );

  useEffect(() => {
    if (!jobId || !selectedRunId) {
      setSelectedRunDetail(null);
      return;
    }
    let cancelled = false;
    apiClient
      .get('/api/evaluate/runs', { params: { job: jobId, run: selectedRunId } })
      .then(response => {
        if (!cancelled) setSelectedRunDetail(response.data as FullEvaluationRun);
      })
      .catch(() => {
        if (!cancelled) setSelectedRunDetail(null);
      });
    return () => {
      cancelled = true;
    };
  }, [jobId, selectedRunId]);

  const loadedRunForImage = useMemo(
    () => (loadedRun && loadedRun.settings.source?.image_path === selectedPath ? loadedRun : null),
    [loadedRun, selectedPath],
  );

  const promptDiffersFromCaption = !promptsMatch(caption, prompt);
  const loadedRunPrompt = loadedRunForImage?.prompt || null;
  const editedSinceRun = !!loadedRunPrompt && !promptsMatch(loadedRunPrompt, prompt);
  const loadedRunLabel = loadedRunForImage
    ? `${loadedRunForImage.settings.checkpoint?.label || 'Base model'} · seed ${
        loadedRunForImage.settings.result?.seed ?? '?'
      }`
    : null;
  const loadedRunSettingsMatch = useMemo(() => {
    if (!loadedRunForImage) return true;
    const baseline = sampleFromRunDetail(loadedRunForImage);
    if (!sameSampleForMode(baseline, sample, seedMode)) return false;
    if ((loadedRunForImage.settings.checkpoint?.path || '') !== checkpointPath) return false;
    const runTrigger = validTriggerMode(loadedRunForImage.settings.prompt?.trigger_mode);
    if (runTrigger && runTrigger !== triggerMode) return false;
    return true;
  }, [loadedRunForImage, sample, checkpointPath, triggerMode, seedMode]);

  // ---- engine -------------------------------------------------------------
  usePollLoop(
    async () => {
      const status = await fetchEngineStatus();
      setEngineStatus(status);
      if (status.running && status.engine) {
        const nextHealth = await apiClient
          .get(engineProxyUrl(status.engine.jobId, 'health'))
          .then(response => response.data)
          .catch(() => null);
        setHealth(nextHealth);
      } else {
        setHealth(null);
      }
    },
    2500,
    [],
  );

  const startEngine = async () => {
    setEngineBusy(true);
    setError(null);
    try {
      await ensureInferenceEngine(gpuId || '0');
      setNotice('Starting the inference engine…');
    } catch (err: any) {
      setError(errorText(err));
    } finally {
      setEngineBusy(false);
    }
  };

  // ---- generation ---------------------------------------------------------
  interface RunOptions {
    image: EvaluationImage;
    prompt: string;
    sourcePrompt: string;
    sample: EvalSampleSettings;
    checkpoint: CheckpointChoice | null;
    parentRunId: string | null;
    promptModified: boolean;
    triggerWord?: string | null;
    triggerMode?: TriggerMode;
    onProgress?: (progress: { step: number; total: number | null } | null) => void;
  }

  const executeRun = useCallback(
    async (options: RunOptions): Promise<EvaluationRunSummary> => {
      if (!context) throw new Error('No evaluation context selected.');
      if (!engineJobId) throw new Error('Start the inference engine first.');
      if (!options.prompt.trim()) throw new Error('The prompt is empty.');

      const payload = buildPreviewPayload({
        jobConfig: context.jobConfig,
        sample: {
          prompt: options.prompt,
          width: options.sample.width,
          height: options.sample.height,
          seed: options.sample.seed,
          neg: options.sample.negative_prompt,
          guidance_scale: options.sample.guidance_scale,
          sample_steps: options.sample.num_inference_steps,
        },
        prompt: options.prompt,
        sampleIndex: 0,
        checkpointPath: options.checkpoint?.path || null,
        includeBaseLora: !options.checkpoint?.path,
        triggerWord: options.triggerWord,
        triggerMode: options.triggerMode || triggerMode,
      });

      const abort = new AbortController();
      abortRef.current = abort;
      requestIdRef.current = null;
      let startSettings: any = null;
      let usedPrompt = String(payload.sample.prompt || options.prompt);
      let triggerInjected = usedPrompt !== options.prompt;
      let streamError: string | null = null;

      try {
        const { results } = await runEngineGeneration(
          engineJobId,
          {
            model: payload.model,
            sample: payload.sample,
            stream: { latents: 'raw', every_n_steps: 1, max_frames: 0 },
          },
          {
            signal: abort.signal,
            onFrame: frame => {
              const header = frame.header;
              if (header?.request_id) requestIdRef.current = header.request_id;
              if (header?.type === 'start') {
                if (header.settings?.model && header.settings?.sample) startSettings = header.settings;
                if (typeof header.settings?.sample?.prompt === 'string') {
                  usedPrompt = header.settings.sample.prompt;
                  triggerInjected = usedPrompt !== options.prompt;
                }
              }
              if (header?.type === 'progress') {
                options.onProgress?.({ step: header.step, total: header.total ?? null });
              }
              if (header?.type === 'error') streamError = header.message || 'Generation failed';
            },
          },
        );

        if (results.length === 0) throw new Error(streamError || 'The engine returned no result.');
        const result = results[results.length - 1];
        const settings = startSettings?.model && startSettings?.sample ? startSettings : payload;

        const response = await apiClient.post('/api/evaluate/runs', {
          jobId: context.ref.id,
          sourcePath: result.path,
          prompt: usedPrompt,
          sourcePrompt: options.sourcePrompt,
          source: {
            dataset: options.image.dataset,
            image_path: options.image.path,
            width: options.image.width,
            height: options.image.height,
            caption_ext: options.image.caption_ext,
          },
          checkpoint: options.checkpoint
            ? {
                path: options.checkpoint.path,
                step: options.checkpoint.step,
                label: options.checkpoint.label,
              }
            : { path: '', step: null, label: 'Base model' },
          settings,
          result: {
            width: result.width,
            height: result.height,
            seed: result.seed,
            steps: result.steps,
            seconds: result.seconds,
            request_id: result.request_id,
          },
          parentRunId: options.parentRunId,
          promptModified: options.promptModified,
          triggerInjected,
          triggerWord: options.triggerWord || null,
          triggerMode: options.triggerMode || triggerMode,
        });
        const saved = response.data.run as EvaluationRunSummary;
        setRunsRefresh(value => value + 1);
        return saved;
      } catch (err: any) {
        if (abort.signal.aborted) throw new Error('Cancelled');
        throw err;
      } finally {
        if (abortRef.current === abort) abortRef.current = null;
        requestIdRef.current = null;
      }
    },
    [context, engineJobId, triggerMode],
  );

  useEffect(() => {
    executeRunRef.current = executeRun;
  }, [executeRun]);

  const currentCheckpoint = useMemo(
    () => context?.checkpoints.find(checkpoint => checkpoint.path === checkpointPath) || null,
    [context, checkpointPath],
  );

  const generateCurrent = () => {
    if (!selectedImage || !context) return;
    const now = Date.now();
    const item: EvalQueueItem = {
      id: `${now}_${Math.random().toString(36).slice(2, 7)}`,
      imagePath: selectedImage.path,
      imageName: selectedImage.filename,
      dataset: selectedImage.dataset,
      prompt,
      sourcePrompt: caption,
      captionExt: selectedImage.caption_ext,
      checkpoint: currentCheckpoint || {
        path: '',
        step: 0,
        label: 'Base model',
        filename: '',
      },
      sample: {
        ...sample,
        width: generatedSize.width,
        height: generatedSize.height,
        seed: effectiveSeed(sample.seed, seedMode),
      },
      targetWidth: selectedImage.width,
      targetHeight: selectedImage.height,
      parentRunId: null,
      promptModified,
      triggerWord: currentTriggerWord,
      triggerMode,
      status: 'pending',
    };
    enqueueItems([item], true);
  };

  const cancelCurrent = () => {
    const id = requestIdRef.current;
    abortRef.current?.abort();
    if (engineJobId && id) {
      apiClient.post(engineProxyUrl(engineJobId, `cancel/${id}`)).catch(() => {});
    }
  };

  // ---- queue --------------------------------------------------------------
  useEffect(() => {
    if (!jobId) return;
    const loaded = loadQueue(jobId);
    queueRef.current = loaded;
    setQueue(loaded);
    setQueueJobId(jobId);
    setUnreadQueue(0);
    setUnreadRecent(0);
  }, [jobId]);

  useEffect(() => {
    queueRef.current = queue;
  }, [queue]);

  useEffect(() => {
    if (jobId && queueJobId === jobId) saveQueue(jobId, queue);
  }, [queue, queueJobId, jobId]);

  const setQueueItem = (id: string, patch: Partial<EvalQueueItem>) => {
    setQueue(current => {
      const next = current.map(item => (item.id === id ? { ...item, ...patch } : item));
      queueRef.current = next;
      return next;
    });
  };

  const removeQueueItem = (id: string) => {
    setQueue(current => {
      const next = current.filter(item => item.id !== id);
      queueRef.current = next;
      return next;
    });
  };

  const replaceQueue = (next: EvalQueueItem[]) => {
    queueRef.current = next;
    setQueue(next);
  };

  const clearPendingQueue = () => {
    const before = queueRef.current;
    const next = before.filter(item => item.status !== 'pending' && item.status !== 'interrupted');
    if (next.length === before.length) return;
    replaceQueue(next);
    setNotice(
      `Cleared ${before.length - next.length} pending run${
        before.length - next.length === 1 ? '' : 's'
      }. The active run will finish.`,
    );
  };

  const clearFailedQueue = () => {
    const before = queueRef.current;
    const next = before.filter(item => !['error', 'interrupted', 'cancelled'].includes(item.status));
    if (next.length === before.length) return;
    replaceQueue(next);
    setNotice(
      `Cleared ${before.length - next.length} failed queue entr${before.length - next.length === 1 ? 'y' : 'ies'}.`,
    );
  };

  const clearInactiveQueue = () => {
    const before = queueRef.current;
    // Never remove the active row: its progress and Cancel action must stay.
    const next = before.filter(item => item.status === 'running');
    if (next.length === before.length) return;
    replaceQueue(next);
    setNotice(
      `Cleared ${before.length - next.length} queued run${
        before.length - next.length === 1 ? '' : 's'
      }. The active run will finish.`,
    );
  };

  const enqueueItems = (items: EvalQueueItem[], autoStart: boolean) => {
    if (items.length === 0) return;
    const next = [...queueRef.current, ...items];
    queueRef.current = next;
    setQueue(next);
    setSidebarOpen(true);
    if (!autoStart) setTab('activity');
    if (tabRef.current !== 'activity') setUnreadQueue(value => value + items.length);
    setNotice(
      `${items.length} run${items.length === 1 ? '' : 's'} added to the queue.${
        autoStart && !ready ? ' Start the engine to run it.' : ''
      }`,
    );
    if (autoStart) {
      if (ready) void runBatch();
      else autoStartPendingRef.current = true;
    }
  };

  const addToQueue = (items: EvalQueueItem[]) => {
    enqueueItems(items, false);
  };

  async function runBatch() {
    if (batchRunningRef.current) return;
    if (!ready) {
      setError('Start the inference engine before running the queue.');
      return;
    }
    batchRunningRef.current = true;
    batchPauseRef.current = false;
    setBatchRunning(true);
    setError(null);
    setNotice(null);
    const attempted = new Set<string>();
    try {
      while (!batchPauseRef.current) {
        const item = queueRef.current.find(
          entry => (entry.status === 'pending' || entry.status === 'interrupted') && !attempted.has(entry.id),
        );
        if (!item || !executeRunRef.current) break;
        attempted.add(item.id);
        setQueueItem(item.id, { status: 'running', error: undefined, startedAt: Date.now(), progress: null });
        setRunning(true);
        setProgress(null);
        try {
          const saved = await executeRunRef.current({
            image: {
              path: item.imagePath,
              filename: item.imageName,
              dataset: item.dataset,
              width: item.targetWidth,
              height: item.targetHeight,
              caption_ext: item.captionExt,
              caption_preview: '',
              filename_text: '',
              prompt_text: '',
              trigger_word: item.triggerWord,
            },
            prompt: item.prompt,
            sourcePrompt: item.sourcePrompt,
            sample: item.sample,
            checkpoint: item.checkpoint.path ? item.checkpoint : null,
            parentRunId: item.parentRunId,
            promptModified: item.promptModified,
            triggerWord: item.triggerWord,
            triggerMode: item.triggerMode || triggerMode,
            onProgress: nextProgress => {
              setProgress(nextProgress);
              setQueueItem(item.id, { progress: nextProgress });
            },
          });
          removeQueueItem(item.id);
          if (typeof saved.seed === 'number' && saved.seed >= 0) rememberSeed(item.imagePath, saved.seed);
          if (tabRef.current !== 'recent') setUnreadRecent(value => value + 1);
        } catch (err: any) {
          const message = errorText(err);
          if (message === 'Cancelled') {
            removeQueueItem(item.id);
            break;
          }
          setQueueItem(item.id, { status: 'error', error: message });
        } finally {
          setRunning(false);
          setProgress(null);
        }
      }
      if (batchPauseRef.current) setNotice('Batch paused after the current run.');
    } finally {
      batchRunningRef.current = false;
      setBatchRunning(false);
      setRunning(false);
      setProgress(null);
      // A Generate click can land in the gap between the loop's last check and
      // this finally block. Pick that item up rather than leaving it pending.
      if (
        !batchPauseRef.current &&
        executeRunRef.current &&
        queueRef.current.some(entry => entry.status === 'pending' || entry.status === 'interrupted')
      ) {
        setTimeout(() => void runBatch(), 0);
      }
    }
  }

  const pauseBatch = () => {
    batchPauseRef.current = true;
    setNotice('The batch will pause after the current run.');
  };

  useEffect(() => {
    if (!ready || !autoStartPendingRef.current || batchRunningRef.current || batchPauseRef.current) return;
    autoStartPendingRef.current = false;
    void runBatch();
    // runBatch is intentionally omitted: this effect is a one-shot response to
    // the engine becoming ready after a Generate click queued a run.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready]);

  const retryQueueItem = (id: string) => {
    setQueue(current =>
      current.map(item =>
        item.id === id && ['error', 'interrupted', 'cancelled'].includes(item.status)
          ? { ...item, status: 'pending', error: undefined }
          : item,
      ),
    );
  };

  // ---- batch dialog -------------------------------------------------------
  const openBatchForCurrent = () => {
    if (!selectedImage) return;
    setBatchImages([selectedImage]);
    setBatchTitle('Queue this image');
    setBatchPrompt(prompt);
    setBatchSample({
      ...sample,
      width: generatedSize.width,
      height: generatedSize.height,
      seed: effectiveSeed(sample.seed, seedMode),
    });
    setBatchInitialCheckpoints([checkpointPath]);
    setBatchParentRunId(null);
    setBatchPromptMode('current');
    setBatchSizeMode('current');
    setBatchOpen(true);
  };

  const openBatchForChecked = () => {
    const chosen = images.filter(image => checkedImages.has(image.path));
    if (chosen.length === 0) return;
    setBatchImages(chosen);
    setBatchTitle(`Queue ${chosen.length} image${chosen.length === 1 ? '' : 's'}`);
    setBatchPrompt(prompt);
    setBatchSample({ ...sample, seed: effectiveSeed(sample.seed, seedMode) });
    setBatchInitialCheckpoints([checkpointPath]);
    setBatchParentRunId(null);
    setBatchPromptMode(chosen.length > 1 ? 'caption' : 'current');
    setBatchSizeMode('aspect');
    setBatchOpen(true);
  };

  const openBatchForRun = async (run: EvaluationRunSummary) => {
    let detail = selectedRunDetail;
    if (!detail || detail.settings.run_id !== run.id) {
      detail = await apiClient
        .get('/api/evaluate/runs', { params: { job: jobId, run: run.id } })
        .then(response => response.data as FullEvaluationRun)
        .catch(() => null as any);
    }
    if (!detail) {
      setError('Could not load that run.');
      return;
    }
    const runSample = detail.settings.sample || {};
    const fromList = images.find(image => image.path === run.source_image_path);
    const sourceImage: EvaluationImage =
      fromList ||
      (selectedImage && selectedImage.path === run.source_image_path
        ? selectedImage
        : {
            path: run.source_image_path,
            filename: getFilename(run.source_image_path),
            dataset: run.dataset || '',
            width: detail.settings.source?.width ?? run.width,
            height: detail.settings.source?.height ?? run.height,
            caption_ext: detail.settings.source?.caption_ext || selectedImage?.caption_ext || 'txt',
            caption_preview: '',
            filename_text: '',
            prompt_text: '',
          });
    setBatchImages([sourceImage]);
    setBatchTitle('Repeat this prompt across checkpoints');
    setBatchPrompt(detail.prompt);
    setBatchSample({
      width: typeof runSample.width === 'number' ? runSample.width : run.width || 1024,
      height: typeof runSample.height === 'number' ? runSample.height : run.height || 1024,
      num_inference_steps:
        typeof runSample.num_inference_steps === 'number' ? runSample.num_inference_steps : run.steps || 30,
      guidance_scale: typeof runSample.guidance_scale === 'number' ? runSample.guidance_scale : 4,
      seed: typeof runSample.seed === 'number' ? runSample.seed : (run.seed ?? -1),
      negative_prompt: typeof runSample.negative_prompt === 'string' ? runSample.negative_prompt : '',
    });
    setBatchInitialCheckpoints(
      context && context.checkpoints.length > 0 ? context.checkpoints.map(checkpoint => checkpoint.path) : [''],
    );
    setBatchParentRunId(run.id);
    setBatchPromptMode('current');
    setBatchSizeMode('current');
    setBatchOpen(true);
    setTab('activity');
  };

  const fetchRunDetail = async (run: EvaluationRunSummary): Promise<FullEvaluationRun | null> => {
    if (selectedRunDetail?.settings.run_id === run.id) return selectedRunDetail;
    return apiClient
      .get('/api/evaluate/runs', { params: { job: jobId, run: run.id } })
      .then(response => response.data as FullEvaluationRun)
      .catch(() => null);
  };

  const applyRunDetail = (
    detail: FullEvaluationRun,
    run: EvaluationRunSummary,
    { switchTab = false }: { switchTab?: boolean } = {},
  ) => {
    const imagePath = detail.settings.source?.image_path || run.source_image_path || selectedPath || '';
    const runPrompt = detail.prompt;
    const runSourcePrompt = detail.sourcePrompt;
    if (imagePath && (imagePath !== selectedPath || lastCaptionImageRef.current !== imagePath)) {
      pendingHydrationRef.current = {
        imagePath,
        prompt: runPrompt,
        sourcePrompt: runSourcePrompt,
      };
    }
    if (imagePath && imagePath !== selectedPath) {
      skipDefaultsForImageRef.current = imagePath;
      setSelectedPath(imagePath);
    }

    setPrompt(runPrompt);
    setSourcePrompt(runSourcePrompt);
    let runCheckpoint = detail.settings.checkpoint?.path || '';
    if (runCheckpoint && context && !context.checkpoints.some(checkpoint => checkpoint.path === runCheckpoint)) {
      runCheckpoint = '';
      setNotice(`The checkpoint for ${run.checkpoint_label} is no longer available; using the base model.`);
    }
    setCheckpointPath(runCheckpoint);
    const runTrigger = validTriggerMode(detail.settings.prompt?.trigger_mode);
    if (runTrigger) setTriggerMode(runTrigger);

    const runSample = sampleFromRunDetail(detail, run);
    const targetW = detail.settings.source?.width ?? (selectedImage?.path === imagePath ? selectedImage.width : null);
    const targetH = detail.settings.source?.height ?? (selectedImage?.path === imagePath ? selectedImage.height : null);
    const inferred = inferSizeMode(targetW, targetH, runSample.width, runSample.height, {
      multiple: context?.sizeMultiple || 16,
      preferredMegapixels: megapixels,
    });
    setSizeMode(inferred.mode);
    if (inferred.megapixels != null) setMegapixels(inferred.megapixels);
    setSample({
      ...runSample,
      seed: seedModeRef.current === 'random' ? -1 : runSample.seed,
    });
    if (imagePath) {
      rememberSeed(imagePath, runSample.seed);
      clearDraft(imagePath);
    }
    setLoadedRun(detail);
    setSelectedRunId(run.id);
    if (switchTab) setTab('run');
  };

  const selectRun = async (
    run: EvaluationRunSummary,
    {
      switchTab = false,
      switchToImage = false,
      skipConfirm = false,
    }: {
      switchTab?: boolean;
      switchToImage?: boolean;
      skipConfirm?: boolean;
    } = {},
  ) => {
    const detail = await fetchRunDetail(run);
    if (!detail) {
      setError('Could not load that run.');
      return;
    }
    const targetImage = detail.settings.source?.image_path || run.source_image_path;
    if (switchToImage && targetImage && targetImage !== selectedPath) {
      setQuery('');
      if (context) {
        setSelectedDatasets(
          context.datasets.filter(dataset => !dataset.outside_root && dataset.exists).map(dataset => dataset.name),
        );
      }
    }
    const alreadyLoaded = selectedRunId === run.id && loadedRunForImage?.settings.run_id === run.id;
    const targetDraft = targetImage ? getDraft(targetImage) : undefined;
    const apply = () => applyRunDetail(detail, run, { switchTab });
    if (skipConfirm || alreadyLoaded || !targetDraft) {
      apply();
      return;
    }
    openConfirm({
      title: 'Replace the saved draft for this image?',
      message: `Loading this run replaces the prompt and settings you edited for ${
        targetImage ? getFilename(targetImage) : 'this image'
      }. The run itself is not changed.`,
      type: 'warning',
      confirmText: 'Load run',
      onConfirm: apply,
    });
  };

  const loadRunSettings = (run: EvaluationRunSummary) => {
    void selectRun(run, { switchTab: true, skipConfirm: true });
  };

  // ---- promote / delete ---------------------------------------------------
  const openPromote = (run: EvaluationRunSummary) => {
    setPromoteRuns([run]);
  };

  const promote = async (datasetName: string, captionExt: string) => {
    if (!promoteRuns || !jobId) return;
    const response = await apiClient.post('/api/evaluate/promote', {
      jobId,
      runIds: promoteRuns.map(run => run.id),
      datasetName,
      captionExt: captionExt || undefined,
    });
    setRunsRefresh(value => value + 1);
    apiClient.get('/api/datasets/list').then(res => setDatasetNames(Array.isArray(res.data) ? res.data : []));
    setNotice(
      `Copied ${response.data.count} image${response.data.count === 1 ? '' : 's'} to ${response.data.dataset}.`,
    );
  };

  const deleteRun = (run: EvaluationRunSummary) => {
    openConfirm({
      title: 'Delete evaluation run',
      message: 'Delete this generated image and its prompt/settings? The source dataset image is not touched.',
      type: 'warning',
      confirmText: 'Delete',
      onConfirm: () => {
        apiClient
          .delete('/api/evaluate/runs', { params: { job: jobId, run: run.id } })
          .then(() => {
            setRunsRefresh(value => value + 1);
            if (selectedRunId === run.id) setSelectedRunId(null);
          })
          .catch(err => setError(errorText(err)));
      },
    });
  };

  // ---- prompt draft editor ------------------------------------------------
  // Evaluate only ever edits the prompt. The editor is opened in `prompt` mode,
  // so nothing here can write to the dataset caption.
  const handlePromptDraftSaved = (imgPath: string, nextPrompt: string) => {
    if (imgPath !== selectedImage?.path) return;
    setPrompt(nextPrompt);
    updateDraft(imgPath, { prompt: nextPrompt });
  };

  // ---- review -------------------------------------------------------------
  const updateRunReview = async (run: EvaluationRunSummary, patch: { starred?: boolean; rating?: number | null }) => {
    setRuns(current => current.map(entry => (entry.id === run.id ? { ...entry, ...patch } : entry)));
    try {
      const response = await apiClient.patch('/api/evaluate/runs', {
        jobId,
        runId: run.id,
        ...patch,
      });
      const updated = response.data?.run as EvaluationRunSummary | undefined;
      if (updated) {
        setRuns(current => current.map(entry => (entry.id === run.id ? { ...entry, ...updated } : entry)));
      }
    } catch (err: any) {
      setError(errorText(err));
      setRunsRefresh(value => value + 1);
    }
  };

  // ---- keyboard navigation ------------------------------------------------
  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
      if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return;
      const target = event.target as HTMLElement | null;
      const tag = target?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target?.isContentEditable) return;
      if (batchOpen || contextDialogOpen || promoteRuns || promptEditorPath) return;

      const inRunList = tab === 'recent' || tab === 'review';
      const list: EvaluationRunSummary[] = inRunList ? (tab === 'review' ? reviewRuns : recentRuns) : stripRuns;
      if (list.length === 0) return;
      const currentIndex = list.findIndex(run => run.id === selectedRunId);
      const delta = event.key === 'ArrowRight' ? 1 : -1;
      const nextIndex =
        currentIndex < 0
          ? delta > 0
            ? 0
            : list.length - 1
          : Math.max(0, Math.min(list.length - 1, currentIndex + delta));
      if (nextIndex === currentIndex) return;
      event.preventDefault();
      const next = list[nextIndex];
      if (inRunList) void selectRun(next, { switchToImage: true });
      else void selectRun(next);
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
    // selectRun is intentionally read from the current render via the deps
    // below; the list and tab are what determine what a key press means.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    tab,
    recentRuns,
    reviewRuns,
    stripRuns,
    selectedRunId,
    batchOpen,
    contextDialogOpen,
    promoteRuns,
    promptEditorPath,
  ]);

  // ---- URL ---------------------------------------------------------------
  useEffect(() => {
    const url = new URL(window.location.href);
    if (jobId) url.searchParams.set('job', jobId);
    else url.searchParams.delete('job');
    if (selectedPath) url.searchParams.set('image', selectedPath);
    else url.searchParams.delete('image');
    window.history.replaceState(null, '', `${url.pathname}${url.search}`);
  }, [jobId, selectedPath]);

  const targetUrl = selectedImage ? `/api/img/${encodeFilePathForUrl(selectedImage.path)}` : '';
  const resultUrl = selectedRun ? `/api/img/${encodeFilePathForUrl(selectedRun.result_path)}` : null;
  const targetDownloadName = selectedImage
    ? evaluationTargetFilename({
        dataset: selectedImage.dataset,
        filename: selectedImage.filename,
        width: selectedImage.width,
        height: selectedImage.height,
      })
    : undefined;
  const resultDownloadName = selectedRun
    ? evaluationResultFilename({
        jobName: context?.job?.name || context?.ref.name,
        checkpointLabel: selectedRun.checkpoint_label,
        checkpointStep: selectedRun.checkpoint_step,
        sourceFilename: selectedImage?.filename || getFilename(selectedRun.source_image_path),
        seed: selectedRun.seed,
        runId: selectedRun.id,
        resultPath: selectedRun.result_path,
      })
    : undefined;
  const comparePrompt =
    selectedRunDetail && selectedRun && selectedRunDetail.settings.run_id === selectedRun.id
      ? selectedRunDetail.prompt
      : selectedRun?.prompt_preview || prompt;
  const compareSourcePrompt =
    selectedRunDetail && selectedRun && selectedRunDetail.settings.run_id === selectedRun.id
      ? selectedRunDetail.sourcePrompt
      : caption;
  const compareModified = selectedRun ? selectedRun.prompt_modified : promptModified;

  const tabs: { value: RightTab; label: string; count?: number; dot?: boolean }[] = [
    { value: 'run', label: 'Run' },
    { value: 'history', label: 'History', count: imageRuns.length },
    {
      value: 'activity',
      label: 'Queue',
      count: queue.filter(item => ['pending', 'running', 'interrupted', 'error'].includes(item.status)).length,
      dot: batchRunning || unreadQueue > 0,
    },
    { value: 'recent', label: 'Recent', count: recentRuns.length, dot: unreadRecent > 0 },
    { value: 'review', label: 'Review', count: reviewRuns.length },
  ];

  useEffect(() => {
    if (tab === 'activity') setUnreadQueue(0);
    if (tab === 'recent' || tab === 'review') setUnreadRecent(0);
  }, [tab]);

  return (
    <>
      <TopBar>
        <div className="flex items-center gap-2 min-w-0">
          <FlaskConical className="w-5 h-5 text-emerald-400 shrink-0" />
          <h1 className="text-base sm:text-lg whitespace-nowrap">Evaluate</h1>
          <select
            value={jobId}
            onChange={event => setJobId(event.target.value)}
            disabled={running || batchRunning}
            className="ml-1 max-w-[16rem] bg-gray-950 border border-gray-700 rounded px-2 py-1 text-xs text-gray-100 disabled:opacity-50"
            title="Evaluation context"
          >
            {jobs.length === 0 && stubContexts.length === 0 && <option value="">No contexts</option>}
            {jobs.length > 0 && (
              <optgroup label="Training jobs">
                {jobs.map(job => (
                  <option key={job.id} value={job.id}>
                    {job.name} ({job.status})
                  </option>
                ))}
              </optgroup>
            )}
            {stubContexts.length > 0 && (
              <optgroup label="Dataset contexts">
                {stubContexts.map(context => (
                  <option key={context.id} value={context.id}>
                    {context.name}
                  </option>
                ))}
              </optgroup>
            )}
          </select>
          <button
            type="button"
            onClick={() => setContextDialogOpen(true)}
            disabled={running || batchRunning}
            className="px-2 py-1 rounded bg-gray-800 hover:bg-gray-700 text-[11px] text-gray-200 disabled:opacity-40 flex items-center gap-1"
            title="Browse datasets, their jobs, and base-model contexts"
          >
            <Layers className="w-3.5 h-3.5" /> Datasets
          </button>
          {context && (
            <span className="hidden xl:inline text-[11px] text-gray-500">
              {context.datasets.length} dataset{context.datasets.length === 1 ? '' : 's'} · {context.checkpoints.length}{' '}
              checkpoint{context.checkpoints.length === 1 ? '' : 's'}
              {context.linkedJob ? ` · LoRA from ${context.linkedJob.name}` : ''}
            </span>
          )}
          {context?.kind === 'job' && (
            <a
              href={`/jobs/new?id=${encodeURIComponent(context.ref.id)}`}
              target="_blank"
              rel="noreferrer"
              className="px-1.5 py-1 rounded text-[11px] text-gray-400 hover:text-gray-100 hover:bg-gray-800 flex items-center gap-1"
              title="Open this job in the Edit context"
            >
              <ExternalLink className="w-3.5 h-3.5" /> Edit job
            </a>
          )}
          {context?.kind === 'dataset' && context.dataset && (
            <a
              href={`/datasets/${encodeURIComponent(context.dataset.name)}`}
              target="_blank"
              rel="noreferrer"
              className="px-1.5 py-1 rounded text-[11px] text-gray-400 hover:text-gray-100 hover:bg-gray-800 flex items-center gap-1"
              title="Open the dataset"
            >
              <ExternalLink className="w-3.5 h-3.5" /> Dataset
            </a>
          )}
        </div>
        <div className="flex-1" />
        <div className="flex items-center gap-1.5 text-xs">
          <button
            type="button"
            onClick={() => setBrowserOpen(value => !value)}
            className={`p-1.5 rounded ${browserOpen ? 'bg-gray-800 text-gray-100' : 'text-gray-400 hover:text-gray-100'}`}
            title="Toggle image browser"
          >
            <PanelLeft className="w-4 h-4" />
          </button>
          <button
            type="button"
            onClick={() => setSidebarOpen(value => !value)}
            className={`p-1.5 rounded ${sidebarOpen ? 'bg-gray-800 text-gray-100' : 'text-gray-400 hover:text-gray-100'}`}
            title="Toggle run settings"
          >
            <PanelRight className="w-4 h-4" />
          </button>
          <span className="text-gray-500 hidden sm:inline">
            {ready
              ? health?.current
                ? `engine busy · ${health.current.arch}`
                : 'engine ready'
              : engineStatus?.engine
                ? `engine ${engineStatus.engine.status}`
                : 'engine stopped'}
          </span>
          {!ready && (
            <>
              <select
                value={gpuId}
                onChange={event => setGpuId(event.target.value)}
                className="bg-gray-950 border border-gray-700 rounded px-1.5 py-1 text-[11px] text-gray-200"
                title="GPU"
              >
                {gpuList.length === 0 && <option value={gpuId || '0'}>{gpuId || 'GPU'}</option>}
                {gpuList.map(gpu => (
                  <option key={gpu.index} value={`${gpu.index}`}>
                    GPU #{gpu.index}
                  </option>
                ))}
              </select>
              <button
                type="button"
                onClick={startEngine}
                disabled={engineBusy}
                className="px-2 py-1 rounded bg-blue-700 hover:bg-blue-600 text-white text-[11px] flex items-center gap-1 disabled:opacity-40"
              >
                {engineBusy ? <Loader2 className="w-3 h-3 animate-spin" /> : <Play className="w-3 h-3" />} Start engine
              </button>
            </>
          )}
          <button
            type="button"
            onClick={() => {
              setRunsRefresh(value => value + 1);
              forceRefreshRef.current = true;
              setImagesRefresh(value => value + 1);
            }}
            className="p-1.5 rounded text-gray-400 hover:text-gray-100 hover:bg-gray-800"
            title="Refresh images and runs"
          >
            <RefreshCw className="w-4 h-4" />
          </button>
        </div>
      </TopBar>

      <div className="absolute inset-0 top-12 flex overflow-hidden bg-gray-950">
        {browserOpen && (
          <ImageBrowser
            images={images}
            datasets={context?.datasets.filter(dataset => !dataset.outside_root && dataset.exists) || []}
            selectedDatasets={selectedDatasets}
            onToggleDataset={name =>
              setSelectedDatasets(current =>
                current.includes(name) ? current.filter(item => item !== name) : [...current, name],
              )
            }
            onSelectDatasets={names => setSelectedDatasets(names)}
            query={query}
            onQueryChange={setQuery}
            scope={scope}
            onScopeChange={setScope}
            status={imagesStatus}
            onRefresh={() => {
              forceRefreshRef.current = true;
              setImagesRefresh(value => value + 1);
            }}
            selectedPath={selectedPath}
            onSelect={image => setSelectedPath(image.path)}
            checked={checkedImages}
            onToggleChecked={path =>
              setCheckedImages(current => {
                const next = new Set(current);
                if (next.has(path)) next.delete(path);
                else next.add(path);
                return next;
              })
            }
            onCheckAll={paths => setCheckedImages(new Set(paths))}
            runsByImage={runsByImage}
            onQueueSelected={openBatchForChecked}
          />
        )}

        <div className="flex-1 min-w-0 flex flex-col">
          {!selectedImage ? (
            <div className="flex-1 flex items-center justify-center text-sm text-gray-500">
              {contextStatus === 'loading' || imagesStatus === 'loading' ? (
                <span className="flex items-center gap-2">
                  <Loader2 className="w-4 h-4 animate-spin" /> Loading dataset…
                </span>
              ) : contextError ? (
                <span className="text-rose-300">{contextError}</span>
              ) : (
                'Pick a training job or dataset context, then an image to evaluate.'
              )}
            </div>
          ) : (
            <>
              <div className="shrink-0 flex items-center gap-2 px-3 py-1 text-[11px] text-gray-400 border-b border-gray-800">
                <span className="truncate text-gray-200" title={selectedImage.path}>
                  {selectedImage.filename}
                </span>
                <span className="text-gray-600">{selectedImage.dataset}</span>
                <span className="text-gray-600">
                  {selectedImage.width && selectedImage.height
                    ? `${selectedImage.width}×${selectedImage.height}`
                    : 'dimensions unknown'}
                </span>
                <div className="flex-1" />
                {running && progress ? (
                  <span className="text-blue-300">
                    step {progress.step}
                    {progress.total ? `/${progress.total}` : ''}
                  </span>
                ) : null}
                <span className={runsByImage.has(selectedImage.path) ? 'text-emerald-300' : 'text-gray-600'}>
                  {runsByImage.get(selectedImage.path)?.count || 0} tested
                </span>
                <button
                  type="button"
                  onClick={() => setPromptEditorPath(selectedImage.path)}
                  className="flex items-center gap-1 text-gray-400 hover:text-gray-100"
                  title="Edit the prompt and bounding boxes (draft only)"
                >
                  <Pencil className="w-3 h-3" /> Prompt
                </button>
              </div>

              <CompareStage
                target={{
                  url: targetUrl,
                  label: selectedImage.filename,
                  width: selectedImage.width,
                  height: selectedImage.height,
                  filename: selectedImage.filename,
                  downloadName: targetDownloadName,
                }}
                result={
                  selectedRun
                    ? {
                        url: resultUrl!,
                        label: `${selectedRun.checkpoint_label} · ${selectedRun.width || '?'}×${selectedRun.height || '?'}${
                          selectedRun.seconds != null ? ` · ${selectedRun.seconds.toFixed(1)}s` : ''
                        }`,
                        width: selectedRun.width,
                        height: selectedRun.height,
                        filename: getFilename(selectedRun.result_path),
                        downloadName: resultDownloadName,
                      }
                    : null
                }
                boxes={targetBoxes}
                prompt={comparePrompt}
                sourcePrompt={compareSourcePrompt}
                promptModified={compareModified}
                mode={compareMode}
                onModeChange={handleCompareModeChange}
              />

              <div className="shrink-0 mx-2 mb-2">
                <div className="flex items-center gap-2 h-5 text-[10px] text-gray-500">
                  <span className="text-gray-400">Runs</span>
                  <span>{imageRuns.length}</span>
                  {selectedRun ? (
                    <RunReviewControls
                      compact
                      starred={selectedRun.starred}
                      rating={selectedRun.rating}
                      onToggleStar={() => void updateRunReview(selectedRun, { starred: !selectedRun.starred })}
                      onRate={rating =>
                        void updateRunReview(selectedRun, {
                          rating: selectedRun.rating === rating ? null : rating,
                        })
                      }
                    />
                  ) : (
                    <span>no result selected</span>
                  )}
                  <div className="flex-1" />
                  <select
                    value={stripSort}
                    onChange={event => setStripSort(event.target.value as EvalRunStripSort)}
                    className="bg-gray-900 border border-gray-700 rounded text-[10px] text-gray-300 px-1 py-0.5"
                    title="Run strip order. Oldest first follows the order the results were generated."
                  >
                    <option value="oldest">Oldest first</option>
                    <option value="newest">Newest first</option>
                    <option value="step">Checkpoint step</option>
                    <option value="seed">Seed</option>
                  </select>
                </div>
                <div className="mt-0.5 h-16 flex items-center gap-2 overflow-x-auto">
                  {imageRuns.length === 0 ? (
                    <span className="text-[11px] text-gray-600 px-1">No runs for this image yet.</span>
                  ) : (
                    stripRuns.map(run => {
                      const selected = selectedRunId === run.id;
                      return (
                        <button
                          key={run.id}
                          ref={selected ? selectedStripRef : undefined}
                          type="button"
                          onClick={() => void selectRun(run)}
                          title={`${run.checkpoint_label}\nCreated ${new Date(run.created_at).toLocaleString()}\n${
                            run.width && run.height ? `${run.width}×${run.height} · ` : ''
                          }seed ${run.seed ?? '?'}${
                            run.seconds != null ? ` · ${run.seconds.toFixed(1)}s` : ''
                          }\n${run.prompt_preview}`}
                          className={`relative h-16 w-16 shrink-0 rounded-md overflow-hidden border-2 ${
                            selected ? 'border-blue-500' : 'border-transparent hover:border-gray-600'
                          } bg-gray-900`}
                        >
                          {/* eslint-disable-next-line @next/next/no-img-element */}
                          <img
                            src={`/api/img/${encodeFilePathForUrl(run.result_path)}`}
                            alt={run.prompt_preview}
                            loading="lazy"
                            className="w-full h-full object-cover"
                          />
                          {(run.starred || run.rating != null) && (
                            <span className="absolute top-0.5 right-0.5 rounded bg-amber-950/90 px-0.5 text-[8px] text-amber-200">
                              ★
                            </span>
                          )}
                          <span className="absolute bottom-0 left-0 right-0 bg-gray-950/80 px-0.5 text-[8px] text-gray-300 truncate">
                            {run.checkpoint_step != null ? `s${run.checkpoint_step}` : 'base'}
                            {run.prompt_modified ? ' · mod' : ''}
                          </span>
                        </button>
                      );
                    })
                  )}
                </div>
              </div>
            </>
          )}
        </div>

        {sidebarOpen && (
          <div className="w-[360px] shrink-0 border-l border-gray-800 bg-gray-950/60 flex flex-col min-h-0">
            <div className="shrink-0 flex border-b border-gray-800">
              {tabs.map(entry => (
                <button
                  key={entry.value}
                  type="button"
                  onClick={() => setTab(entry.value)}
                  className={`flex-1 px-1 py-2 text-[11px] border-b-2 ${
                    tab === entry.value
                      ? 'border-emerald-500 text-gray-100'
                      : 'border-transparent text-gray-500 hover:text-gray-300'
                  }`}
                >
                  {entry.label}
                  {entry.count ? <span className="ml-1 text-[9px] text-gray-500">{entry.count}</span> : null}
                  {entry.dot ? (
                    <span className="ml-1 inline-block w-1.5 h-1.5 rounded-full bg-sky-400 animate-pulse align-middle" />
                  ) : null}
                </button>
              ))}
            </div>
            <div className="flex-1 min-h-0 overflow-y-auto p-2">
              {tab === 'run' && (
                <RunControls
                  checkpoints={context?.checkpoints || []}
                  checkpointPath={checkpointPath}
                  onCheckpointChange={handleCheckpointChange}
                  prompt={prompt}
                  onPromptChange={handlePromptChange}
                  promptModified={promptModified}
                  editedSinceRun={editedSinceRun}
                  loadedRunLabel={loadedRunLabel}
                  settingsDirtySinceRun={!!loadedRunForImage && !loadedRunSettingsMatch}
                  onResetPrompt={handleResetPrompt}
                  targetWidth={targetWidth}
                  targetHeight={targetHeight}
                  sample={sample}
                  onSampleChange={handleSampleChange}
                  sizeMode={sizeMode}
                  onSizeModeChange={handleSizeModeChange}
                  megapixels={megapixels}
                  onMegapixelsChange={handleMegapixelsChange}
                  sizeMultiple={sizeMultiple}
                  generatedSize={generatedSize}
                  seedMode={seedMode}
                  onSeedModeChange={handleSeedModeChange}
                  knownSeed={knownSeed}
                  triggerWord={currentTriggerWord}
                  triggerMode={triggerMode}
                  onTriggerModeChange={handleTriggerModeChange}
                  onGenerate={generateCurrent}
                  onCancel={() => {
                    cancelCurrent();
                    batchPauseRef.current = true;
                  }}
                  onPause={pauseBatch}
                  onQueue={openBatchForCurrent}
                  running={running}
                  queueRunning={batchRunning}
                  ready={ready}
                  hasImage={!!selectedImage}
                  warnings={context?.support.warnings || []}
                  reason={context?.support.reason || null}
                  onEditPrompt={() => selectedImage && setPromptEditorPath(selectedImage.path)}
                />
              )}

              {tab === 'run' && (
                <details className="mt-2 rounded border border-gray-800 bg-gray-900/40 p-2">
                  <summary className="cursor-pointer text-[11px] font-semibold uppercase tracking-wide text-gray-400">
                    Dataset caption (read-only)
                  </summary>
                  <textarea
                    readOnly
                    value={caption}
                    rows={6}
                    spellCheck={false}
                    placeholder="No caption for this image."
                    className="mt-2 w-full rounded border border-gray-800 bg-gray-950 p-2 font-mono text-[10px] text-gray-300 resize-y"
                  />
                  <div className="mt-1.5 flex flex-wrap gap-1.5">
                    <button
                      type="button"
                      onClick={handleResetPrompt}
                      disabled={!caption}
                      className="px-2 py-1 rounded bg-gray-800 hover:bg-gray-700 text-[10px] text-gray-200 disabled:opacity-40 flex items-center gap-1"
                    >
                      <Clipboard className="w-3 h-3" /> Use caption as prompt
                    </button>
                    <button
                      type="button"
                      onClick={() => selectedImage && setPromptEditorPath(selectedImage.path)}
                      disabled={!selectedImage}
                      className="px-2 py-1 rounded bg-gray-800 hover:bg-gray-700 text-[10px] text-gray-200 disabled:opacity-40 flex items-center gap-1"
                    >
                      <Pencil className="w-3 h-3" /> Edit prompt &amp; boxes
                    </button>
                    <button
                      type="button"
                      onClick={() => setCaptionRefresh(value => value + 1)}
                      className="px-2 py-1 rounded bg-gray-800 hover:bg-gray-700 text-[10px] text-gray-200 flex items-center gap-1"
                    >
                      <RefreshCw className="w-3 h-3" /> Reload
                    </button>
                  </div>
                  <p className="mt-1 text-[10px] text-gray-600">
                    Evaluate never edits the dataset. Prompt edits stay in this run's draft.
                  </p>
                </details>
              )}

              {tab === 'history' && (
                <RunHistory
                  runs={imageRuns}
                  selectedRunId={selectedRunId}
                  onSelect={run => void selectRun(run)}
                  onLoadSettings={loadRunSettings}
                  onRepeat={openBatchForRun}
                  onPromote={openPromote}
                  onDelete={deleteRun}
                  onToggleStar={run => void updateRunReview(run, { starred: !run.starred })}
                  onRate={(run, rating) => void updateRunReview(run, { rating: run.rating === rating ? null : rating })}
                />
              )}

              {tab === 'activity' && (
                <ActivityPanel
                  queue={queue}
                  running={batchRunning}
                  unreadQueue={unreadQueue}
                  onStart={() => {
                    setUnreadQueue(0);
                    void runBatch();
                  }}
                  onPause={pauseBatch}
                  onClearPending={clearPendingQueue}
                  onClearFailed={clearFailedQueue}
                  onClearAll={clearInactiveQueue}
                  onRemove={removeQueueItem}
                  onRetry={retryQueueItem}
                />
              )}

              {tab === 'recent' && (
                <RunListPanel
                  runs={recentRuns}
                  selectedRunId={selectedRunId}
                  empty="No completed runs yet."
                  hint="← → moves through recent results."
                  onOpen={run => void selectRun(run, { switchToImage: true })}
                  onToggleStar={run => void updateRunReview(run, { starred: !run.starred })}
                  onRate={(run, rating) => void updateRunReview(run, { rating: run.rating === rating ? null : rating })}
                  onPromote={openPromote}
                />
              )}

              {tab === 'review' && (
                <RunListPanel
                  runs={reviewRuns}
                  selectedRunId={selectedRunId}
                  empty="Star or rate a result to keep it here for review."
                  hint="← → moves through starred and rated results."
                  onOpen={run => void selectRun(run, { switchToImage: true })}
                  onToggleStar={run => void updateRunReview(run, { starred: !run.starred })}
                  onRate={(run, rating) => void updateRunReview(run, { rating: run.rating === rating ? null : rating })}
                  onPromote={openPromote}
                />
              )}
            </div>
          </div>
        )}
      </div>

      {error && (
        <div className="fixed bottom-3 left-1/2 -translate-x-1/2 z-[60] max-w-[90vw] rounded border border-rose-900 bg-rose-950/90 px-3 py-2 text-xs text-rose-100 whitespace-pre-wrap">
          {error}
          <button type="button" onClick={() => setError(null)} className="ml-3 text-rose-300 hover:text-white">
            dismiss
          </button>
        </div>
      )}
      {notice && !error && (
        <div className="fixed bottom-3 left-1/2 -translate-x-1/2 z-[60] max-w-[90vw] rounded border border-sky-900 bg-sky-950/90 px-3 py-2 text-xs text-sky-100">
          {notice}
        </div>
      )}
      {(running || batchRunning) && progress?.total ? (
        <div className="fixed bottom-0 left-0 right-0 h-0.5 bg-gray-900 z-[60]">
          <div
            className="h-0.5 bg-blue-500"
            style={{ width: `${Math.min(100, (progress.step / progress.total) * 100)}%` }}
          />
        </div>
      ) : null}

      <BatchDialog
        isOpen={batchOpen}
        onClose={() => setBatchOpen(false)}
        title={batchTitle}
        images={batchImages}
        currentPrompt={batchPrompt}
        currentSample={batchSample}
        checkpoints={context?.checkpoints || []}
        initialCheckpointPaths={batchInitialCheckpoints}
        parentRunId={batchParentRunId}
        defaultPromptMode={batchPromptMode}
        defaultSizeMode={batchSizeMode}
        megapixels={megapixels}
        sizeMultiple={sizeMultiple}
        triggerWord={currentTriggerWord}
        triggerMode={triggerMode}
        onQueue={addToQueue}
      />

      <ContextDialog
        isOpen={contextDialogOpen}
        onClose={() => setContextDialogOpen(false)}
        initialDataset={preferredDataset}
        onOpenJob={id => setJobId(id)}
        onOpenContext={id => {
          setJobId(id);
          void loadStubContexts();
        }}
      />

      <PromoteDialog
        isOpen={!!promoteRuns}
        onClose={() => setPromoteRuns(null)}
        count={promoteRuns?.length || 0}
        datasets={datasetNames}
        onPromote={promote}
      />

      <DatasetImageViewer
        imgPath={promptEditorPath}
        imageList={promptEditorPath ? [promptEditorPath] : []}
        onChange={setPromptEditorPath}
        onCaptionSaved={handlePromptDraftSaved}
        mode="prompt"
        initialCaption={prompt || caption}
        captionExt={selectedImage?.caption_ext || 'txt'}
        hideDelete
      />
    </>
  );
}

export default function EvaluatePage() {
  return (
    <Suspense fallback={null}>
      <EvaluatePageInner />
    </Suspense>
  );
}
