import type { CheckpointChoice, TriggerInjectionMode } from '@/helpers/previewJob';

export type TriggerMode = TriggerInjectionMode;

export interface EvaluationJob {
  id: string;
  name: string;
  status: string;
  gpu_ids: string;
  updated_at: string;
}

export interface EvaluationDataset {
  name: string;
  path: string;
  caption_ext: string;
  trigger_word?: string | null;
  exists: boolean;
  outside_root: boolean;
}

export interface EvaluationRef {
  id: string;
  name: string;
}

export interface EvaluationContext {
  kind: 'job' | 'dataset';
  ref: EvaluationRef;
  /** Null for a dataset/base-model context. */
  job: EvaluationJob | null;
  /** The dataset entry for a dataset/base-model context. */
  dataset: EvaluationDataset | null;
  /** Present when a dataset context uses a training job's checkpoints. */
  linkedJob?: EvaluationJob | null;
  associatedJobs?: EvaluationJob[];
  jobConfig: any;
  support: { supported: boolean; reason: string | null; warnings: string[] };
  datasets: EvaluationDataset[];
  checkpoints: CheckpointChoice[];
  baseLora: string | null;
  triggerWord: string | null;
  sizeMultiple: number;
}

export interface EvaluationDatasetSummary {
  name: string;
  path: string;
  jobs: Array<{ id: string; name: string; status: string; updated_at: string }>;
  contexts: Array<{
    id: string;
    name: string;
    arch: string;
    dataset: string;
    updated_at: string;
    linked_job?: { id: string; name: string } | null;
  }>;
}

export interface EvaluationImage {
  path: string;
  filename: string;
  dataset: string;
  width: number | null;
  height: number | null;
  caption_ext: string;
  caption_preview: string;
  filename_text: string;
  prompt_text: string;
  trigger_word?: string | null;
}

export interface EvaluationPromotion {
  dataset: string;
  path: string;
  at: string;
}

export interface EvaluationRunSummary {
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
  seconds: number | null;
  prompt_preview: string;
  prompt_modified: boolean;
  parent_run_id: string | null;
  result_path: string;
  promotions: EvaluationPromotion[];
  /** A run is in the Review tickler when it is starred or rated. */
  starred: boolean;
  rating: number | null;
}

export interface ImageRunStat {
  count: number;
  lastAt: string;
  modified: boolean;
  lastRunId: string;
  lastSeconds: number | null;
}

export interface EvaluationRunSettings {
  version: 1;
  run_id: string;
  created_at: string;
  job: { id: string; name: string };
  source: {
    dataset?: string;
    image_path: string;
    width?: number | null;
    height?: number | null;
    caption_ext?: string;
  };
  checkpoint: { path: string; step: number | null; label: string };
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
  promotions: EvaluationPromotion[];
  review?: EvaluationRunReview;
}

export interface EvaluationRunReview {
  starred?: boolean;
  rating?: number | null;
  updated_at?: string;
}

export interface FullEvaluationRun {
  settings: EvaluationRunSettings;
  prompt: string;
  sourcePrompt: string;
  resultPath: string;
}

export interface EvalSampleSettings {
  width: number;
  height: number;
  num_inference_steps: number;
  guidance_scale: number;
  seed: number;
  negative_prompt: string;
}

export type SizeMode = 'aspect' | 'exact' | 'custom';

export interface EvalQueueItem {
  id: string;
  imagePath: string;
  imageName: string;
  dataset: string;
  prompt: string;
  sourcePrompt: string;
  captionExt: string;
  checkpoint: CheckpointChoice;
  sample: EvalSampleSettings;
  targetWidth: number | null;
  targetHeight: number | null;
  parentRunId: string | null;
  promptModified: boolean;
  triggerWord?: string | null;
  triggerMode?: TriggerMode;
  status: 'pending' | 'running' | 'done' | 'error' | 'cancelled' | 'interrupted';
  runId?: string;
  error?: string;
  requestId?: string;
  progress?: { step: number; total: number | null } | null;
  startedAt?: number;
  seconds?: number | null;
}
