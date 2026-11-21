import type { CheckpointChoice } from '@/helpers/previewJob';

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
  exists: boolean;
  outside_root: boolean;
}

export interface EvaluationContext {
  job: EvaluationJob;
  jobConfig: any;
  support: { supported: boolean; reason: string | null; warnings: string[] };
  datasets: EvaluationDataset[];
  checkpoints: CheckpointChoice[];
  baseLora: string | null;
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
  prompt_preview: string;
  prompt_modified: boolean;
  parent_run_id: string | null;
  result_path: string;
  promotions: EvaluationPromotion[];
}

export interface ImageRunStat {
  count: number;
  lastAt: string;
  modified: boolean;
  lastRunId: string;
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
  };
  model: Record<string, any>;
  sample: Record<string, any>;
  result: Record<string, any>;
  promotions: EvaluationPromotion[];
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
  status: 'pending' | 'running' | 'done' | 'error' | 'cancelled' | 'interrupted';
  runId?: string;
  error?: string;
}
