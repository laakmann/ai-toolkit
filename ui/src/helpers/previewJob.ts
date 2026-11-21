// Build the inference-engine request for previewing one training sample.
//
// The engine loads a base model plus LoRA files; it cannot resume a trainer and
// cannot read in-flight weights. So a preview is: the job's model settings, the
// job's LoRA checkpoint (or the pretrained base LoRA), and one sample's prompt
// and generation settings — the same shape the Generate page posts.
//
// Kept free of `@/` imports so `node --test` can load it directly.

export interface PreviewProcessConfig {
  model?: Record<string, any> | null;
  network?: Record<string, any> | null;
  adapter?: unknown;
  embedding?: unknown;
  clip_vision?: unknown;
  decorator?: unknown;
  train?: Record<string, any> | null;
  sample?: Record<string, any> | null;
  [key: string]: unknown;
}

export interface PreviewSampleInput {
  prompt: string;
  width?: number | null;
  height?: number | null;
  seed?: number | null;
  neg?: string | null;
  guidance_scale?: number | null;
  sample_steps?: number | null;
  sigmas?: number[] | null;
  network_multiplier?: number | null;
  num_frames?: number | null;
  fps?: number | null;
  duration?: number | null;
  ctrl_img?: string | string[] | null;
  ctrl_idx?: number | null;
  ctrl_img_1?: string | null;
  ctrl_img_2?: string | null;
  ctrl_img_3?: string | null;
}

export interface PreviewPayload {
  model: Record<string, any>;
  sample: Record<string, any>;
}

export interface PreviewSupport {
  supported: boolean;
  /** Why preview is unavailable; null when it is available. */
  reason: string | null;
  /** Supported, but the result will not match the trainer exactly. */
  warnings: string[];
}

// The training adapter (e.g. Z-Image Turbo's de-distill LoRA) and inference-only
// helper LoRAs must not load for a preview. The selected checkpoint is passed
// explicitly instead.
//
// `unconditional_lora_path` is deliberately kept: on Ideogram 4 the trainer
// switches that LoRA on for the negative CFG pass of every sample
// (ideogram4/src/pipeline.py), so dropping it changes the guidance baseline and
// makes previews look worse than the samples they are compared against.
// FORK(id4-preview): matches the `generate` override in the diffusion_models UI
// entry; remove both when upstream handles Ideogram 4's sampling-time LoRA.
export const TRAINING_ONLY_MODEL_KEYS = [
  'assistant_lora_path',
  'inference_lora_path',
  'lora_path',
] as const;

export const getProcessConfig = (jobConfig: unknown): PreviewProcessConfig | null => {
  const config = (jobConfig as { config?: { process?: unknown } } | null)?.config;
  const processList = config?.process;
  if (!Array.isArray(processList) || processList.length === 0) return null;
  const processConfig = processList[0];
  return processConfig && typeof processConfig === 'object' ? (processConfig as PreviewProcessConfig) : null;
};

/**
 * Can this job be previewed by the inference engine?
 *
 * The engine loads base + LoRA. A full fine-tune saves a full model, and an
 * adapter/embedding-only run saves weights the engine does not load, so both
 * point at the Generate page instead of guessing.
 */
export const previewSupport = (jobConfig: unknown): PreviewSupport => {
  const processConfig = getProcessConfig(jobConfig);
  const warnings: string[] = [];
  if (!processConfig) {
    return { supported: false, reason: 'This job has no process config.', warnings };
  }
  if (!processConfig.model?.arch) {
    return { supported: false, reason: 'This job has no model architecture recorded.', warnings };
  }
  const network = processConfig.network;
  if (!network || typeof network !== 'object') {
    return {
      supported: false,
      reason:
        'This job does not train a LoRA, so its checkpoints are full models or adapter weights the preview cannot load. Use the Generate page with the saved model instead.',
      warnings,
    };
  }
  if (processConfig.adapter) {
    warnings.push(
      'This job also trains an adapter. The preview loads the base model and the LoRA checkpoint only, so it will not include the adapter.',
    );
  }
  if (processConfig.embedding) {
    warnings.push(
      'This job also trains an embedding. The preview loads the base model and the LoRA checkpoint only, so it will not include the embedding.',
    );
  }
  if (processConfig.clip_vision) {
    warnings.push(
      'This job also trains ClipVision weights. The preview loads the base model and the LoRA checkpoint only, so it will not include them.',
    );
  }
  return { supported: true, reason: null, warnings };
};

export type TriggerInjectionMode = 'aitk' | 'tokens' | 'off';

/**
 * Match Python's `inject_trigger_into_prompt`, with an explicit option for the
 * trainer's `add_if_not_present` behavior. `addIfNotPresent` is off by default
 * because Generate and the sample preview historically only replaced tokens.
 */
export const injectTrigger = (
  prompt: string,
  trigger?: string | null,
  { addIfNotPresent = false }: { addIfNotPresent?: boolean } = {},
): string => {
  const replacement = trigger ?? '';
  let output = prompt.replace(/\[name\]/g, replacement).replace(/\[trigger\]/g, replacement);
  if (addIfNotPresent && replacement.trim() !== '' && !output.includes(replacement)) {
    output = `${replacement} ${output}`;
  }
  return output;
};

/** The trainer's non-regularization caption behavior: replace tokens, add if absent. */
export const injectTriggerAitk = (prompt: string, trigger?: string | null): string =>
  injectTrigger(prompt, trigger, { addIfNotPresent: true });

/** Apply the trigger mode chosen in Evaluate. */
export const applyTriggerMode = (
  prompt: string,
  trigger: string | null | undefined,
  mode: TriggerInjectionMode,
): string => {
  if (mode === 'off') return prompt;
  return injectTrigger(prompt, trigger, { addIfNotPresent: mode === 'aitk' });
};

export interface BuildPreviewPayloadInput {
  jobConfig: unknown;
  sample: PreviewSampleInput;
  /** Prompt text as it currently stands in the editor (may be unsaved). */
  prompt: string;
  /** Position of the sample in the config, for `walk_seed`. */
  sampleIndex: number;
  /** Saved checkpoint to attach as a LoRA, or null for the base model. */
  checkpointPath?: string | null;
  /** Include `network.pretrained_lora_path`, e.g. when previewing the base model. */
  includeBaseLora?: boolean;
  /** Override the config's trigger word, e.g. with a dataset-level trigger. */
  triggerWord?: string | null;
  /** How to apply the trigger. Defaults to the historical token-only behavior. */
  triggerMode?: TriggerInjectionMode;
}

const firstNumber = (...values: Array<number | null | undefined>): number | undefined => {
  for (const value of values) {
    if (typeof value === 'number' && Number.isFinite(value)) return value;
  }
  return undefined;
};

/**
 * Build the engine request. Throws when the job cannot be previewed; call
 * `previewSupport` first for a user-facing message.
 */
export const buildPreviewPayload = ({
  jobConfig,
  sample,
  prompt,
  sampleIndex,
  checkpointPath,
  includeBaseLora,
  triggerWord,
  triggerMode = 'tokens',
}: BuildPreviewPayloadInput): PreviewPayload => {
  const processConfig = getProcessConfig(jobConfig);
  if (!processConfig?.model?.arch) {
    throw new Error('This job has no model architecture recorded.');
  }
  if (!processConfig.network) {
    throw new Error('This job does not train a LoRA, so there is no checkpoint to preview.');
  }

  const model: Record<string, any> = { ...processConfig.model };
  for (const key of TRAINING_ONLY_MODEL_KEYS) {
    delete model[key];
  }
  // the trainer accepts `arch:tag` and the retired `flex1` alias; the engine
  // registry only knows the base arch name
  if (typeof model.arch === 'string') {
    const baseArch = model.arch.split(':')[0];
    model.arch = baseArch === 'flex1' ? 'flux' : baseArch;
  }

  const sampleConfig = processConfig.sample ?? {};
  const loras: Array<{ path: string; strength: number }> = [];
  const baseLora = processConfig.network?.pretrained_lora_path;
  if (includeBaseLora && typeof baseLora === 'string' && baseLora.trim() !== '') {
    loras.push({ path: baseLora, strength: 1.0 });
  }
  if (typeof checkpointPath === 'string' && checkpointPath.trim() !== '') {
    if (!loras.some(lora => lora.path === checkpointPath)) {
      loras.push({
        path: checkpointPath,
        strength: firstNumber(sample.network_multiplier, sampleConfig.network_multiplier) ?? 1.0,
      });
    }
  }
  if (loras.length > 0) model.loras = loras;

  const seed =
    firstNumber(sample.seed) ??
    (sampleConfig.walk_seed
      ? firstNumber(sampleConfig.seed) !== undefined
        ? (firstNumber(sampleConfig.seed) as number) + sampleIndex
        : -1
      : (firstNumber(sampleConfig.seed) ?? -1));

  const payloadSample: Record<string, any> = {
    prompt: applyTriggerMode(
      prompt,
      triggerWord !== undefined
        ? triggerWord
        : (processConfig.train?.trigger_word as string | undefined),
      triggerMode,
    ),
    width: firstNumber(sample.width, sampleConfig.width),
    height: firstNumber(sample.height, sampleConfig.height),
    seed,
    negative_prompt: sample.neg ?? sampleConfig.neg ?? '',
    guidance_scale: firstNumber(sample.guidance_scale, sampleConfig.guidance_scale),
    num_inference_steps: firstNumber(sample.sample_steps, sampleConfig.sample_steps),
    guidance_rescale: firstNumber(sampleConfig.guidance_rescale),
    network_multiplier: firstNumber(sample.network_multiplier, sampleConfig.network_multiplier),
    num_frames: firstNumber(sample.num_frames, sampleConfig.num_frames),
    fps: firstNumber(sample.fps, sampleConfig.fps),
    duration: firstNumber(sample.duration, sampleConfig.duration),
    sampler: typeof sampleConfig.sampler === 'string' ? sampleConfig.sampler : undefined,
    sigmas: Array.isArray(sample.sigmas) && sample.sigmas.length > 0 ? sample.sigmas : undefined,
    ctrl_img: sample.ctrl_img ?? undefined,
    ctrl_idx: firstNumber(sample.ctrl_idx),
    ctrl_img_1: sample.ctrl_img_1 ?? undefined,
    ctrl_img_2: sample.ctrl_img_2 ?? undefined,
    ctrl_img_3: sample.ctrl_img_3 ?? undefined,
  };

  // The engine fills missing fields from its arch defaults; sending `undefined`
  // would overwrite that behavior, so drop unset keys.
  for (const key of Object.keys(payloadSample)) {
    if (payloadSample[key] === undefined) delete payloadSample[key];
  }

  return { model, sample: payloadSample };
};

const basename = (filePath: string): string => {
  const normalized = filePath.replace(/\\/g, '/');
  return normalized.split('/').pop() || normalized;
};

export interface CheckpointChoice {
  path: string;
  filename: string;
  step: number;
  /** "Step 4,000" plus a marker for the `_LoRA` (named LoRA) save variant. */
  label: string;
}

/**
 * Recognize a training checkpoint: `<job>_<9-digit step>.safetensors`, with the
 * optional `_LoRA` marker used when the run also trains a named LoRA.
 */
export const parseCheckpoint = (filePath: string, jobName?: string | null): CheckpointChoice | null => {
  const filename = basename(filePath);
  if (!/\.safetensors$/i.test(filename)) return null;
  const match = /_(\d{9})\.safetensors$/i.exec(filename);
  if (!match) return null;
  const prefix = filename.slice(0, match.index);
  if (jobName && prefix !== jobName && !prefix.startsWith(`${jobName}_`)) return null;
  const step = Number(match[1]);
  if (!Number.isFinite(step)) return null;
  return {
    path: filePath,
    filename,
    step,
    label: `Step ${step.toLocaleString()}${/_LoRA$/i.test(prefix) ? ' (named LoRA)' : ''}`,
  };
};

/** Checkpoints newest first, ready for a dropdown. */
export const selectCheckpoints = (files: readonly string[], jobName?: string | null): CheckpointChoice[] =>
  files
    .map(file => parseCheckpoint(file, jobName))
    .filter((choice): choice is CheckpointChoice => choice !== null)
    .sort((a, b) => b.step - a.step || a.filename.localeCompare(b.filename));
