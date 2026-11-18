import type { DatasetConfig, JobConfig, SelectOption, TrainConfig } from '@/types';

export type AuditSeverity = 'error' | 'warning' | 'info';

/** Minimal structural shape of the parts of ModelArch the audit needs. */
export interface AuditArch {
  name?: string;
  group?: string;
  disableSections?: string[];
  additionalSections?: string[];
  isVideoModel?: boolean;
}

export interface AuditIssue {
  id: string;
  /** Config path shown in the UI, e.g. datasets[0].timestep_weights */
  path: string;
  severity: AuditSeverity;
  /** Grouping label, e.g. Training or Dataset 1 */
  section: string;
  /** DOM target used by the Jump action */
  target: string;
  title: string;
  message: string;
}

export interface AuditContext {
  config: JobConfig;
  arch?: AuditArch | null;
}

// Timestep schedules the trainer accepts. This lives here, next to the rules
// that validate it, so the global Training select, the per-dataset override,
// and the audit all read the same list. (A separate options module would make
// the audit unimportable by the plain `node --test` harness, which cannot
// resolve extensionless specifiers.)
export const TIMESTEP_TYPE_OPTIONS: SelectOption[] = [
  { value: 'linear', label: 'Linear' },
  { value: 'sigmoid', label: 'Sigmoid' },
  { value: 'shift', label: 'Shift' },
  // flux_shift / lumina2_shift are the arch-named aliases of shift used by the
  // example configs. Listed so an imported job still shows its real value
  // instead of an empty select.
  { value: 'flux_shift', label: 'Flux shift' },
  { value: 'lumina2_shift', label: 'Lumina2 shift' },
  { value: 'lognorm_blend', label: 'Lognorm blend' },
  { value: 'weighted', label: 'Weighted' },
  { value: 'one_step', label: 'One step' },
  { value: 'two_step', label: 'Two step' },
  { value: 'four_step', label: 'Four step' },
  { value: 'eight_step', label: 'Eight step' },
  { value: 'next_sample', label: 'Next sample' },
];

export const TIMESTEP_TYPES: string[] = TIMESTEP_TYPE_OPTIONS.map(option => option.value);

// Loss types a dataset may choose for itself. Mirrors PER_SAMPLE_LOSS_TYPES in
// toolkit/util/losses.py: elementwise metrics, so they can be applied to any
// subset of a batch and two datasets can share one.
export const DATASET_LOSS_TYPES: string[] = ['mse', 'mae', 'pseudo_huber'];

// Recognized by the trainer but batch-level only: they take extra inputs, batch
// statistics, or replace the whole step, so they cannot be sliced per dataset.
export const BATCH_ONLY_LOSS_TYPES: string[] = ['wavelet', 'band', 'stepped', 'mean_flow'];

export const DATASET_LOSS_TYPE_OPTIONS: SelectOption[] = [
  { value: 'mse', label: 'Mean Squared Error' },
  { value: 'mae', label: 'Mean Absolute Error' },
  { value: 'pseudo_huber', label: 'Pseudo-Huber' },
];

// Cubic timestep bias. Shared by the global Training select and the per-dataset
// override so imported configs always show a real value.
export const TIMESTEP_BIAS_OPTIONS: SelectOption[] = [
  { value: 'balanced', label: 'Balanced' },
  { value: 'content', label: 'High Noise' },
  { value: 'style', label: 'Low Noise' },
];

export const TIMESTEP_BIASES: string[] = TIMESTEP_BIAS_OPTIONS.map(option => option.value);

export const FIXED_STEP_TIMESTEP_TYPES = new Set(['one_step', 'two_step', 'four_step', 'eight_step']);

/** Types that do not use the normal [min, max] timestep window. */
export const RANGE_IGNORING_TIMESTEP_TYPES = new Set([...FIXED_STEP_TIMESTEP_TYPES, 'next_sample']);

/**
 * Archs whose latent layout the E-LatentLPIPS-based loss cannot interpret.
 * Keep in sync with toolkit/latent_perceptual.py.
 */
const LATENT_PERCEPTUAL_UNSUPPORTED_ARCHS = new Set(['ideogram4']);

/** Keep in sync with toolkit/train_tools.py compute_reg_consistency_loss. */
const REG_CONSISTENCY_LOSS_TYPES = new Set([
  'mse',
  'smooth_l1',
  'mse_deadzone',
  'smooth_l1_deadzone',
  'cosine',
]);

interface AuxLossRule {
  key: string;
  label: string;
  weightKey: keyof DatasetConfig;
  minKey?: keyof DatasetConfig;
  maxKey?: keyof DatasetConfig;
  minCosKey?: keyof DatasetConfig;
  /** Global block that must exist for a dataset override to have any effect. */
  globalBlock?: 'face_id' | 'depth_consistency' | 'train';
  globalWeightKey?: string;
  /** Optional explicit global keys for train-block losses. */
  globalMinKey?: string;
  globalMaxKey?: string;
  /**
   * Train-block losses normally require a positive global weight before a
   * dataset override can apply. Augmentation restoration instead treats the
   * global weight as a default, so a dataset override is enough on its own.
   */
  allowOverrideWithoutGlobal?: boolean;
}

const AUX_LOSSES: AuxLossRule[] = [
  {
    key: 'depth',
    label: 'Depth consistency',
    weightKey: 'depth_loss_weight',
    minKey: 'depth_loss_min_t',
    maxKey: 'depth_loss_max_t',
    globalBlock: 'depth_consistency',
    globalWeightKey: 'loss_weight',
  },
  {
    key: 'identity',
    label: 'Identity',
    weightKey: 'identity_loss_weight',
    minKey: 'identity_loss_min_t',
    maxKey: 'identity_loss_max_t',
    minCosKey: 'identity_loss_min_cos',
    globalBlock: 'face_id',
    globalWeightKey: 'identity_loss_weight',
  },
  {
    key: 'landmark',
    label: 'Landmark',
    weightKey: 'landmark_loss_weight',
    globalBlock: 'face_id',
    globalWeightKey: 'landmark_loss_weight',
  },
  {
    key: 'body_proportion',
    label: 'Body proportion',
    weightKey: 'body_proportion_loss_weight',
    minKey: 'body_proportion_loss_min_t',
    maxKey: 'body_proportion_loss_max_t',
    globalBlock: 'face_id',
    globalWeightKey: 'body_proportion_loss_weight',
  },
  {
    key: 'body_shape',
    label: 'Body shape',
    weightKey: 'body_shape_loss_weight',
    minKey: 'body_shape_loss_min_t',
    maxKey: 'body_shape_loss_max_t',
    globalBlock: 'face_id',
    globalWeightKey: 'body_shape_loss_weight',
  },
  {
    key: 'normal',
    label: 'Normal map',
    weightKey: 'normal_loss_weight',
    minKey: 'normal_loss_min_t',
    maxKey: 'normal_loss_max_t',
    globalBlock: 'face_id',
    globalWeightKey: 'normal_loss_weight',
  },
  {
    key: 'vae_anchor',
    label: 'VAE anchor',
    weightKey: 'vae_anchor_loss_weight',
    minKey: 'vae_anchor_loss_min_t',
    maxKey: 'vae_anchor_loss_max_t',
    globalBlock: 'face_id',
    globalWeightKey: 'vae_anchor_loss_weight',
  },
  {
    key: 'latent_perceptual',
    label: 'Latent perceptual',
    weightKey: 'latent_perceptual_loss_weight',
    minKey: 'latent_perceptual_loss_min_t',
    maxKey: 'latent_perceptual_loss_max_t',
    globalBlock: 'train',
    globalWeightKey: 'latent_perceptual_loss_weight',
    globalMinKey: 'latent_perceptual_loss_min_t',
    globalMaxKey: 'latent_perceptual_loss_max_t',
  },
  {
    key: 'augmentation_restoration',
    label: 'Augmentation restoration',
    weightKey: 'augmentation_restoration_loss_weight',
    minKey: 'augmentation_restoration_loss_min_t',
    maxKey: 'augmentation_restoration_loss_max_t',
    globalBlock: 'train',
    globalWeightKey: 'augmentation_restoration_loss_weight',
    globalMinKey: 'augmentation_restoration_loss_min_t',
    globalMaxKey: 'augmentation_restoration_loss_max_t',
    allowOverrideWithoutGlobal: true,
  },
];

const hasValue = (obj: any, key: PropertyKey): boolean => {
  if (obj == null) return false;
  const value = obj[key];
  return value !== undefined && value !== null && value !== '';
};

const asNumber = (value: unknown): number | null => {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value === 'string' && value.trim() !== '' && Number.isFinite(Number(value))) return Number(value);
  return null;
};

const datasetLabel = (dataset: DatasetConfig, index: number): string => {
  const raw = dataset?.folder_path || (dataset as any)?.dataset_path;
  if (!raw) return `Dataset ${index + 1}`;
  const parts = String(raw).replace(/\\/g, '/').split('/').filter(Boolean);
  return `Dataset ${index + 1} (${parts[parts.length - 1] || raw})`;
};

export function auditJobConfig({ config, arch }: AuditContext): AuditIssue[] {
  const issues: AuditIssue[] = [];
  const process = config?.config?.process?.[0];
  if (!process) return issues;

  const train: TrainConfig = process.train;
  const datasets: DatasetConfig[] = process.datasets || [];
  const add = (issue: AuditIssue) => issues.push(issue);

  const globalType = String(train?.timestep_type || '');
  const numTrainTimesteps = asNumber((train as any)?.num_train_timesteps) ?? 1000;

  const effectiveType = (dataset: DatasetConfig): string => {
    return String(dataset?.timestep_type || globalType || '');
  };

  // ---------------------------------------------------------
  // Global timestep rules
  // ---------------------------------------------------------
  if (globalType && !TIMESTEP_TYPES.includes(globalType)) {
    add({
      id: 'train.timestep_type.invalid',
      path: 'train.timestep_type',
      severity: 'error',
      section: 'Training',
      target: 'training',
      title: 'Unknown timestep type',
      message: `"${globalType}" is not a recognized timestep type.`,
    });
  }

  if (numTrainTimesteps <= 0) {
    add({
      id: 'train.num_train_timesteps.invalid',
      path: 'train.num_train_timesteps',
      severity: 'error',
      section: 'Training',
      target: 'training',
      title: 'Invalid schedule length',
      message: 'num_train_timesteps must be greater than zero.',
    });
  }

  if (train?.timestep_type === 'weighted' && train?.noise_scheduler !== 'flowmatch') {
    add({
      id: 'train.timestep_type.weighted.non_flowmatch',
      path: 'train.timestep_type',
      severity: 'warning',
      section: 'Training',
      target: 'training',
      title: 'Weighted timesteps need flow matching',
      message:
        'The built-in "weighted" loss curve is only applied to flow-matching models. It will be ignored with this noise scheduler.',
    });
  }

  if (train?.timestep_type === 'lognorm_blend' && train?.noise_scheduler !== 'flowmatch') {
    add({
      id: 'train.timestep_type.lognorm_non_flowmatch',
      path: 'train.timestep_type',
      severity: 'warning',
      section: 'Training',
      target: 'training',
      title: 'Lognorm blend needs flow matching',
      message:
        'lognorm_blend is only used by the custom flow-match sampler. It will be ignored with this noise scheduler.',
    });
  }

  if (
    train?.content_or_style &&
    train.content_or_style !== 'balanced' &&
    RANGE_IGNORING_TIMESTEP_TYPES.has(globalType)
  ) {
    add({
      id: 'train.content_or_style.ignored',
      path: 'train.content_or_style',
      severity: 'warning',
      section: 'Training',
      target: 'training',
      title: 'Timestep bias is unused',
      message: `Timestep Bias is ignored when Timestep Type is "${globalType}".`,
    });
  }

  // ---------------------------------------------------------
  // High-pass loss rules
  // ---------------------------------------------------------
  const globalHighpass = asNumber((train as any).loss_highpass_bands) ?? 0;
  const lossType = String(train?.loss_type || 'mse');
  if (globalHighpass !== 0 && (globalHighpass < 0 || globalHighpass > 4)) {
    add({
      id: 'train.loss_highpass_bands.range',
      path: 'train.loss_highpass_bands',
      severity: 'error',
      section: 'Training',
      target: 'training',
      title: 'Invalid high-pass band count',
      message: 'High-pass bands must be between 0 (off) and 4.',
    });
  }
  if (globalHighpass > 0 && lossType !== 'mse') {
    add({
      id: 'train.loss_highpass_bands.loss_type',
      path: 'train.loss_highpass_bands',
      severity: 'error',
      section: 'Training',
      target: 'training',
      title: 'High-pass loss needs MSE',
      message: `The high-pass loss defines its own residual metric, so it requires Loss Type "Mean Squared Error" (currently "${lossType}").`,
    });
  }
  if (globalHighpass > 0) {
    add({
      id: 'train.loss_highpass_bands.magnitude',
      path: 'train.loss_highpass_bands',
      severity: 'info',
      section: 'Training',
      target: 'training',
      title: 'Loss values are not comparable',
      message:
        'The high-pass loss keeps only fine detail, so its value is much smaller than a full-band MSE and cannot be compared with earlier runs. Prefer the per-dataset override so other datasets keep the normal loss.',
    });
  }

  // ---------------------------------------------------------
  // Per-dataset loss type rules
  // ---------------------------------------------------------
  // A dataset may pick its own elementwise metric. The trainer applies it per
  // sample, so a mixed batch is allowed; what needs checking is the paths that
  // bypass the residual loss, and the fact that a batch mean weights by loss
  // magnitude rather than by sample count.
  const datasetLossOverrides = datasets.filter(dataset => hasValue(dataset, 'loss_type'));
  if (datasetLossOverrides.length > 0 && !DATASET_LOSS_TYPES.includes(lossType)) {
    add({
      id: 'train.loss_mixed_types.unsupported_global',
      path: 'train.loss_type',
      severity: 'error',
      section: 'Training',
      target: 'training',
      title: 'Per-dataset loss needs a per-sample global loss',
      message:
        `A dataset overrides Loss Type, but the job's Loss Type is "${lossType}". Batches cannot mix a batch-level ` +
        `loss with a per-dataset one; set it to ${DATASET_LOSS_TYPES.join(', ')}.`,
    });
  }
  if (datasetLossOverrides.length > 0) {
    const effectiveLossTypes = new Set(
      datasets.map(dataset => String(dataset.loss_type || lossType)),
    );
    const batchSize = asNumber(train?.batch_size) ?? 1;
    // With buckets on (the default) batches are built inside each dataset, so a
    // mixed metric only reaches one batch when datasets are pooled or buckets
    // are off. Both disable the per-dataset boundary.
    const canMixInBatch =
      batchSize > 1 && (Boolean((train as any)?.pool_datasets) || datasets.some(dataset => (dataset as any)?.buckets === false));

    if (effectiveLossTypes.size > 1 && canMixInBatch) {
      const huberDelta = asNumber((train as any)?.loss_pseudo_huber_delta);
      const tinyHuber = effectiveLossTypes.has('pseudo_huber') && huberDelta !== null && huberDelta <= 0.02;
      add({
        id: 'train.loss_mixed_types.magnitude',
        path: 'datasets',
        severity: tinyHuber ? 'warning' : 'info',
        section: 'Training',
        target: 'training',
        title: 'Mixed losses are weighted by magnitude',
        message:
          'This batch can contain more than one dataset, and the batch mean weights each sample by its loss value, ' +
          'not by its share of the batch. A metric with a much smaller value therefore contributes less per step. ' +
          'Compensate with the dataset Loss Multiplier' +
          (tinyHuber
            ? '; Delta is 0.02 or less, where Pseudo-Huber is roughly 1/delta smaller than MSE.'
            : '.'),
      });
    }
  }

  // ---------------------------------------------------------
  // Pseudo-Huber delta rules
  // ---------------------------------------------------------
  const huberDelta = asNumber((train as any).loss_pseudo_huber_delta);
  const huberSigmaScale = asNumber((train as any).loss_pseudo_huber_sigma_scale);
  if (huberDelta !== null && (!(huberDelta > 0) || huberDelta > 5)) {
    add({
      id: 'train.loss_pseudo_huber_delta.range',
      path: 'train.loss_pseudo_huber_delta',
      severity: 'error',
      section: 'Training',
      target: 'training',
      title: 'Invalid Pseudo-Huber delta',
      message: 'The Pseudo-Huber delta must be greater than 0. 0.05-0.2 is the usual range; above ~0.5 approaches MSE.',
    });
  }
  if (lossType === 'pseudo_huber' && huberDelta !== null && huberDelta <= 0.02) {
    add({
      id: 'train.loss_pseudo_huber_delta.effectively_mae',
      path: 'train.loss_pseudo_huber_delta',
      severity: 'info',
      section: 'Training',
      target: 'training',
      title: 'Pseudo-Huber is effectively MAE',
      message:
        'A delta this small makes Pseudo-Huber behave like plain MAE, because almost every real residual is far above it. Raise it to 0.05-0.2 for a genuine Huber that keeps legitimate fine detail quadratic.',
    });
  }
  if (huberDelta !== null && huberDelta !== 0.01 && lossType !== 'pseudo_huber') {
    add({
      id: 'train.loss_pseudo_huber_delta.ignored',
      path: 'train.loss_pseudo_huber_delta',
      severity: 'warning',
      section: 'Training',
      target: 'training',
      title: 'Pseudo-Huber delta is unused',
      message: `The Pseudo-Huber delta only applies when Loss Type is "Pseudo-Huber" (currently "${lossType}").`,
    });
  }
  if (huberSigmaScale !== null && huberSigmaScale < 0) {
    add({
      id: 'train.loss_pseudo_huber_sigma_scale.range',
      path: 'train.loss_pseudo_huber_sigma_scale',
      severity: 'error',
      section: 'Training',
      target: 'training',
      title: 'Invalid delta sigma scaling',
      message: 'Delta sigma scaling must be 0 (off) or greater.',
    });
  }
  if (huberSigmaScale !== null && huberSigmaScale > 0 && lossType !== 'pseudo_huber') {
    add({
      id: 'train.loss_pseudo_huber_sigma_scale.ignored',
      path: 'train.loss_pseudo_huber_sigma_scale',
      severity: 'warning',
      section: 'Training',
      target: 'training',
      title: 'Delta sigma scaling is unused',
      message: `Delta sigma scaling only applies when Loss Type is "Pseudo-Huber" (currently "${lossType}").`,
    });
  }

  // ---------------------------------------------------------
  // Per-dataset timestep rules
  // ---------------------------------------------------------
  datasets.forEach((dataset, index) => {
    const label = datasetLabel(dataset, index);
    const type = effectiveType(dataset);
    const target = `dataset-${index}-timestep`;
    const rangeOverride =
      hasValue(dataset, 'timestep_type') ||
      hasValue(dataset, 'min_denoising_steps') ||
      hasValue(dataset, 'max_denoising_steps');

    if (hasValue(dataset, 'timestep_type') && !TIMESTEP_TYPES.includes(String(dataset.timestep_type))) {
      add({
        id: `dataset.${index}.timestep_type.invalid`,
        path: `datasets[${index}].timestep_type`,
        severity: 'error',
        section: label,
        target,
        title: 'Unknown timestep type',
        message: `"${dataset.timestep_type}" is not a recognized timestep type.`,
      });
    }

    if (hasValue(dataset, 'content_or_style') && !TIMESTEP_BIASES.includes(String(dataset.content_or_style))) {
      add({
        id: `dataset.${index}.content_or_style.invalid`,
        path: `datasets[${index}].content_or_style`,
        severity: 'error',
        section: label,
        target,
        title: 'Unknown timestep bias',
        message: `"${dataset.content_or_style}" is not a recognized timestep bias. Use balanced, content, or style.`,
      });
    }

    if (hasValue(dataset, 'content_or_style') && RANGE_IGNORING_TIMESTEP_TYPES.has(type)) {
      add({
        id: `dataset.${index}.content_or_style.ignored`,
        path: `datasets[${index}].content_or_style`,
        severity: 'warning',
        section: label,
        target,
        title: 'Timestep bias is unused',
        message: `The "${type}" timestep type selects its own steps, so this dataset's timestep bias is ignored.`,
      });
    }

    const datasetHighpass = asNumber(dataset.loss_highpass_bands);
    const datasetLossType = String(dataset.loss_type || lossType);
    const effectiveHighpass = datasetHighpass === null ? globalHighpass : datasetHighpass;

    if (hasValue(dataset, 'loss_type') && !DATASET_LOSS_TYPES.includes(String(dataset.loss_type))) {
      const value = String(dataset.loss_type);
      const batchOnly = BATCH_ONLY_LOSS_TYPES.includes(value);
      add({
        id: `dataset.${index}.loss_type.${batchOnly ? 'unsupported' : 'invalid'}`,
        path: `datasets[${index}].loss_type`,
        severity: 'error',
        section: label,
        target: `dataset-${index}-loss`,
        title: batchOnly ? 'Loss type needs the whole batch' : 'Unknown dataset loss type',
        message: batchOnly
          ? `"${value}" is computed from the whole batch, so it cannot be set per dataset. Use it as the job's Loss Type, ` +
            `or pick one of ${DATASET_LOSS_TYPES.join(', ')} here.`
          : `"${value}" is not a per-dataset loss type. Use one of ${DATASET_LOSS_TYPES.join(', ')}.`,
      });
    }

    if (hasValue(dataset, 'loss_type')) {
      const lossTarget = String((train as any)?.loss_target || 'noise');
      const bypass = String((dataset as any)?.unconditional_path || '')
        ? 'this dataset sets Unconditional Path, which trains through the guided loss'
        : lossTarget === 'source' || lossTarget === 'unaugmented'
          ? `Loss Target is "${lossTarget}", which computes a fixed weighted MSE`
          : '';
      if (bypass) {
        add({
          id: `dataset.${index}.loss_type.bypass`,
          path: `datasets[${index}].loss_type`,
          severity: 'error',
          section: label,
          target: `dataset-${index}-loss`,
          title: 'Loss type is not applied here',
          message: `This dataset sets Loss Type, but ${bypass}. The per-dataset choice only reaches the standard diffusion loss.`,
        });
      }
    }

    if (datasetHighpass !== null && (datasetHighpass < 0 || datasetHighpass > 4)) {
      add({
        id: `dataset.${index}.loss_highpass_bands.range`,
        path: `datasets[${index}].loss_highpass_bands`,
        severity: 'error',
        section: label,
        target: `dataset-${index}-loss`,
        title: 'Invalid high-pass band count',
        message: 'High-pass bands must be between 0 (normal loss) and 4.',
      });
    }
    if (effectiveHighpass > 0 && datasetLossType !== 'mse') {
      const inherited = datasetHighpass === null ? ' (inherited from the job)' : '';
      add({
        id: `dataset.${index}.loss_highpass_bands.loss_type`,
        path: `datasets[${index}].loss_highpass_bands`,
        severity: 'error',
        section: label,
        target: `dataset-${index}-loss`,
        title: 'High-pass loss needs MSE',
        message:
          `This dataset resolves to Loss Type "${datasetLossType}" with High-Pass Bands ${effectiveHighpass}${inherited}. ` +
          'The high-pass loss defines its own residual metric, so it requires Mean Squared Error: set this dataset to MSE or its bands to 0.',
      });
    }

    const min = asNumber(dataset.min_denoising_steps);
    const max = asNumber(dataset.max_denoising_steps);
    if (min !== null && max !== null && min > max) {
      add({
        id: `dataset.${index}.timestep_range.inverted`,
        path: `datasets[${index}].min_denoising_steps`,
        severity: 'error',
        section: label,
        target,
        title: 'Timestep range is inverted',
        message: `min_denoising_steps (${min}) is greater than max_denoising_steps (${max}).`,
      });
    } else if (min !== null && max !== null && min === max) {
      add({
        id: `dataset.${index}.timestep_range.single`,
        path: `datasets[${index}].min_denoising_steps`,
        severity: 'warning',
        section: label,
        target,
        title: 'Only one timestep will be sampled',
        message:
          'min_denoising_steps and max_denoising_steps are equal, so every batch item uses the same noise level.',
      });
    }

    if (rangeOverride && FIXED_STEP_TIMESTEP_TYPES.has(type)) {
      add({
        id: `dataset.${index}.timestep_range.ignored`,
        path: `datasets[${index}].min_denoising_steps`,
        severity: 'warning',
        section: label,
        target,
        title: 'Timestep range is unused',
        message: `The fixed "${type}" timestep type does not use the min/max denoising range.`,
      });
    }

    if ((rangeOverride || hasValue(dataset, 'content_or_style')) && datasets.length > 1 && asNumber(train?.batch_size) !== 1) {
      add({
        id: `dataset.${index}.timestep_range.mixed_batch`,
        path: `datasets[${index}].timestep_type`,
        severity: 'error',
        section: label,
        target,
        title: 'Dataset timestep override needs a homogeneous batch',
        message:
          'Dataset-level timestep type/range/bias overrides require batch_size 1 or a batch containing only this dataset. Timestep weights are per-sample and do not have this restriction.',
      });
    }

    const weights = dataset.timestep_weights;
    if (weights != null) {
      if (!Array.isArray(weights) || weights.length === 0) {
        add({
          id: `dataset.${index}.timestep_weights.empty`,
          path: `datasets[${index}].timestep_weights`,
          severity: 'error',
          section: label,
          target,
          title: 'Timestep weights are empty',
          message: 'Provide at least one non-negative weight, for example 10, 4, 4, 1, 0.',
        });
      } else {
        const values = weights.map(v => asNumber(v));
        const invalid = values.some(v => v === null || v < 0);
        if (invalid) {
          add({
            id: `dataset.${index}.timestep_weights.invalid`,
            path: `datasets[${index}].timestep_weights`,
            severity: 'error',
            section: label,
            target,
            title: 'Invalid timestep weights',
            message: 'Timestep weights must be finite, non-negative numbers.',
          });
        } else {
          const nums = values as number[];
          if (!nums.some(v => v > 0)) {
            add({
              id: `dataset.${index}.timestep_weights.zero`,
              path: `datasets[${index}].timestep_weights`,
              severity: 'error',
              section: label,
              target,
              title: 'All timestep weights are zero',
              message: 'At least one bucket must have a positive weight.',
            });
          } else if (nums.every(v => v === nums[0])) {
            add({
              id: `dataset.${index}.timestep_weights.uniform`,
              path: `datasets[${index}].timestep_weights`,
              severity: 'info',
              section: label,
              target,
              title: 'Timestep weights are uniform',
              message: 'All buckets have the same weight, so this is equivalent to the normal sampler.',
            });
          }

          if (FIXED_STEP_TIMESTEP_TYPES.has(type)) {
            add({
              id: `dataset.${index}.timestep_weights.fixed_steps`,
              path: `datasets[${index}].timestep_weights`,
              severity: 'warning',
              section: label,
              target,
              title: 'Timestep weights are ignored',
              message: `The fixed "${type}" timestep type selects its own steps, so timestep weights are ignored.`,
            });
          }

          const scheduleLength = type === 'next_sample' ? 8 : numTrainTimesteps;
          if (scheduleLength > 0 && nums.length > scheduleLength) {
            add({
              id: `dataset.${index}.timestep_weights.too_many`,
              path: `datasets[${index}].timestep_weights`,
              severity: 'warning',
              section: label,
              target,
              title: 'More weight buckets than timesteps',
              message: `There are ${nums.length} weights but the active schedule has about ${scheduleLength} timesteps. Empty buckets are ignored.`,
            });
          }
        }
      }

      if ((asNumber(train?.first_timestep_chance) ?? 0) > 0) {
        add({
          id: `dataset.${index}.timestep_weights.first_chance`,
          path: `datasets[${index}].timestep_weights`,
          severity: 'info',
          section: label,
          target,
          title: 'First-step chance overrides weights',
          message:
            'first_timestep_chance can force some samples to the noisiest step, bypassing these weights for those samples.',
        });
      }
    }
  });

  // ---------------------------------------------------------
  // Auxiliary loss rules
  // ---------------------------------------------------------
  const block = (name: 'face_id' | 'depth_consistency' | 'train') => {
    if (name === 'train') return train as any;
    return (process as any)[name];
  };

  const globalDepthWeight = asNumber((process as any)?.depth_consistency?.loss_weight) ?? 0;
  let anyDepthWeight = globalDepthWeight > 0;
  datasets.forEach(ds => {
    const weight = asNumber(ds.depth_loss_weight);
    if (weight !== null && weight > 0) anyDepthWeight = true;
  });
  // Mirrors the trainer gate: a positive global weight, or preview_only with a
  // dataset override, is what actually enables the depth loss.
  const anyDepthOverride = datasets.some(ds => (asNumber(ds.depth_loss_weight) ?? 0) > 0);
  const depthLossActive =
    globalDepthWeight > 0 ||
    ((process as any)?.depth_consistency?.preview_only === true && anyDepthOverride);

  const checkAuxRange = (index: number, label: string, target: string, rule: AuxLossRule) => {
    const min = rule.minKey ? asNumber((datasets[index] as any)[rule.minKey]) : null;
    const max = rule.maxKey ? asNumber((datasets[index] as any)[rule.maxKey]) : null;
    if (min !== null && max !== null && min > max) {
      add({
        id: `dataset.${index}.${rule.key}.range_inverted`,
        path: `datasets[${index}].${String(rule.minKey)}`,
        severity: 'error',
        section: label,
        target,
        title: `${rule.label} range is inverted`,
        message: `${String(rule.minKey)} (${min}) is greater than ${String(rule.maxKey)} (${max}).`,
      });
    }
  };

  datasets.forEach((dataset, index) => {
    const label = datasetLabel(dataset, index);
    const target = `dataset-${index}-aux`;

    if (hasValue(dataset, 'diffusion_loss_weight')) {
      add({
        id: `dataset.${index}.diffusion_loss_weight.unused`,
        path: `datasets[${index}].diffusion_loss_weight`,
        severity: 'info',
        section: label,
        target,
        title: 'Diffusion loss weight is unused',
        message:
          'The trainer currently always uses a diffusion loss multiplier of 1.0 unless loss_split gates the step; diffusion_loss_weight is not read.',
      });
    }

    AUX_LOSSES.forEach(rule => {
      const weight = asNumber((dataset as any)[rule.weightKey]);
      const hasMin = rule.minKey ? hasValue(dataset, rule.minKey) : false;
      const hasMax = rule.maxKey ? hasValue(dataset, rule.maxKey) : false;
      const hasMinCos = rule.minCosKey ? hasValue(dataset, rule.minCosKey) : false;
      const hasRange = hasMin || hasMax || hasMinCos;

      if (weight !== null && weight < 0) {
        add({
          id: `dataset.${index}.${rule.key}.negative`,
          path: `datasets[${index}].${String(rule.weightKey)}`,
          severity: 'error',
          section: label,
          target,
          title: `${rule.label} weight is negative`,
          message: 'Loss weights must be zero or greater.',
        });
      }

      if (weight === 0 && hasRange) {
        add({
          id: `dataset.${index}.${rule.key}.unused_range`,
          path: `datasets[${index}].${String(rule.minKey || rule.weightKey)}`,
          severity: 'warning',
          section: label,
          target,
          title: `${rule.label} range is unused`,
          message: 'A min/max/min_cos value is set while the loss weight is zero, so it has no effect.',
        });
      }

      if (weight !== null && weight > 0) {
        if (rule.globalBlock === 'train') {
          // Some train-level losses let a dataset override enable the loss even
          // when the global default is zero. Only warn when the loss truly needs
          // a positive global weight.
          if (!rule.allowOverrideWithoutGlobal) {
            const globalWeight = asNumber((train as any)?.[rule.globalWeightKey || '']);
            if (globalWeight === null || globalWeight <= 0) {
              add({
                id: `dataset.${index}.${rule.key}.global_gate`,
                path: `datasets[${index}].${String(rule.weightKey)}`,
                severity: 'warning',
                section: label,
                target,
                title: `${rule.label} is gated off`,
                message: `train.${rule.globalWeightKey || 'loss_weight'} must be greater than zero before per-dataset ${rule.label.toLowerCase()} weights can apply.`,
              });
            }
          }
        } else if (rule.globalBlock) {
          const globalBlock = (process as any)[rule.globalBlock];
          if (globalBlock == null) {
            add({
              id: `dataset.${index}.${rule.key}.missing_block`,
              path: `datasets[${index}].${String(rule.weightKey)}`,
              severity: 'warning',
              section: label,
              target,
              title: `${rule.label} has no global setup`,
              message: `Set a ${rule.globalBlock} block in the advanced config or the loss will be skipped.`,
            });
          } else if (
            rule.globalBlock === 'depth_consistency' &&
            (asNumber(globalBlock.loss_weight) ?? 0) <= 0 &&
            globalBlock.preview_only !== true
          ) {
            add({
              id: `dataset.${index}.${rule.key}.global_disabled`,
              path: `datasets[${index}].${String(rule.weightKey)}`,
              severity: 'warning',
              section: label,
              target,
              title: 'Depth loss is gated off',
              message:
                'depth_consistency.loss_weight is 0, so per-dataset depth overrides are ignored and depth targets are not cached. Set the global depth loss weight above zero.',
            });
          } else if (
            rule.key === 'vae_anchor' &&
            (asNumber(globalBlock.vae_anchor_loss_weight) ?? 0) <= 0
          ) {
            add({
              id: `dataset.${index}.${rule.key}.global_disabled`,
              path: `datasets[${index}].${String(rule.weightKey)}`,
              severity: 'warning',
              section: label,
              target,
              title: 'VAE anchor loss is gated off',
              message:
                'face_id.vae_anchor_loss_weight is 0. Unlike the identity/body losses, a per-dataset override cannot enable the VAE anchor loss.',
            });
          }
        }
      }

      if (hasRange) checkAuxRange(index, label, target, rule);
    });

    if (hasValue(dataset, 'face_suppression_weight')) {
      const w = asNumber(dataset.face_suppression_weight);
      if (w !== null && w < 0) {
        add({
          id: `dataset.${index}.face_suppression.negative`,
          path: `datasets[${index}].face_suppression_weight`,
          severity: 'error',
          section: label,
          target,
          title: 'Face suppression weight is negative',
          message: 'Loss weights must be zero or greater.',
        });
      }
      if (w === 0 && (hasValue(dataset, 'face_suppression_expand') || hasValue(dataset, 'face_suppression_soft'))) {
        add({
          id: `dataset.${index}.face_suppression.unused`,
          path: `datasets[${index}].face_suppression_weight`,
          severity: 'warning',
          section: label,
          target,
          title: 'Face suppression options are unused',
          message: 'Expand/soft settings have no effect while face_suppression_weight is zero.',
        });
      }
      if (w !== null && w > 0 && (process as any).face_id == null) {
        add({
          id: `dataset.${index}.face_suppression.missing_block`,
          path: `datasets[${index}].face_suppression_weight`,
          severity: 'warning',
          section: label,
          target,
          title: 'Face suppression has no global setup',
          message: 'Set a face_id block in the advanced config or face suppression will be skipped.',
        });
      }
    }

    if (dataset.perceptual_restrict_to_body === true) {
      add({
        id: `dataset.${index}.perceptual_restrict_to_body.unsupported`,
        path: `datasets[${index}].perceptual_restrict_to_body`,
        severity: 'warning',
        section: label,
        target,
        title: 'Perceptual body restriction is not implemented',
        message:
          'The trainer accepts perceptual_restrict_to_body but no loss reads it, so enabling it has no effect.',
      });
    }

    if (hasValue(dataset, 'loss_split') && !depthLossActive) {
      add({
        id: `dataset.${index}.loss_split.unused`,
        path: `datasets[${index}].loss_split`,
        severity: 'warning',
        section: label,
        target: `dataset-${index}-loss`,
        title: 'Loss split is unused',
        message: 'loss_split only has an effect when a depth consistency loss weight is active.',
      });
    }
  });

  // Global auxiliary blocks
  const checkGlobalRange = (
    sectionName: string,
    path: string,
    target: string,
    weight: number | null,
    min: number | null,
    max: number | null,
    label: string,
    hasActiveOverride = false,
  ) => {
    if (min !== null && max !== null && min > max) {
      add({
        id: `global.${sectionName}.range_inverted`,
        path,
        severity: 'error',
        section: 'Auxiliary Losses',
        target,
        title: `${label} range is inverted`,
        message: 'The minimum timestep is greater than the maximum timestep.',
      });
    }
    if (weight === 0 && !hasActiveOverride && (min !== null || max !== null)) {
      add({
        id: `global.${sectionName}.unused_range`,
        path,
        severity: 'warning',
        section: 'Auxiliary Losses',
        target,
        title: `${label} range is unused`,
        message: 'The loss weight is zero, so its min/max timestep range has no effect.',
      });
    }
  };

  const depthCfg = (process as any)?.depth_consistency;
  if (depthCfg != null) {
    checkGlobalRange(
      'depth_consistency',
      'depth_consistency.loss_weight',
      'aux',
      asNumber(depthCfg.loss_weight),
      asNumber(depthCfg.loss_min_t),
      asNumber(depthCfg.loss_max_t),
      'Depth consistency',
      anyDepthWeight,
    );
  }

  const faceCfg = (process as any)?.face_id;
  if (faceCfg != null) {
    AUX_LOSSES.filter(r => r.globalBlock === 'face_id').forEach(rule => {
      const hasOverride = datasets.some(dataset => (asNumber((dataset as any)[rule.weightKey]) ?? 0) > 0);
      checkGlobalRange(
        `face_id.${rule.key}`,
        `face_id.${rule.globalWeightKey || ''}`,
        'aux',
        asNumber(faceCfg[rule.globalWeightKey || '']),
        rule.minKey ? asNumber(faceCfg[rule.minKey as string]) : null,
        rule.maxKey ? asNumber(faceCfg[rule.maxKey as string]) : null,
        rule.label,
        hasOverride,
      );
    });
  }

  checkGlobalRange(
    'train.latent_perceptual',
    'train.latent_perceptual_loss_weight',
    'aux',
    asNumber(train?.latent_perceptual_loss_weight),
    asNumber(train?.latent_perceptual_loss_min_t),
    asNumber(train?.latent_perceptual_loss_max_t),
    'Latent perceptual',
  );

  checkGlobalRange(
    'train.augmentation_restoration',
    'train.augmentation_restoration_loss_weight',
    'aux',
    asNumber(train?.augmentation_restoration_loss_weight),
    asNumber(train?.augmentation_restoration_loss_min_t),
    asNumber(train?.augmentation_restoration_loss_max_t),
    'Augmentation restoration',
    datasets.some(dataset => (asNumber((dataset as any).augmentation_restoration_loss_weight) ?? 0) > 0),
  );

  const latentPerceptualRequested =
    (asNumber(train?.latent_perceptual_loss_weight) ?? 0) > 0 ||
    datasets.some(dataset => (asNumber((dataset as any).latent_perceptual_loss_weight) ?? 0) > 0);
  if (latentPerceptualRequested) {
    const archName = String(arch?.name || '').split(':')[0];
    if (LATENT_PERCEPTUAL_UNSUPPORTED_ARCHS.has(archName)) {
      add({
        id: 'train.latent_perceptual.unsupported_arch',
        path: 'train.latent_perceptual_loss_weight',
        severity: 'warning',
        section: 'Auxiliary Losses',
        target: 'aux',
        title: 'Latent perceptual is not supported for this model',
        message:
          `${archName} uses 128-channel latents with a different packing order than the Flux/Flux2 ` +
          'metrics, so the trainer will skip this loss. Use a pixel-space loss (depth/identity) instead.',
      });
    } else if (arch?.isVideoModel || arch?.group === 'video') {
      add({
        id: 'train.latent_perceptual.unsupported_video',
        path: 'train.latent_perceptual_loss_weight',
        severity: 'warning',
        section: 'Auxiliary Losses',
        target: 'aux',
        title: 'Latent perceptual does not support video',
        message: 'Latent perceptual only handles 4D image latents, so it will be skipped for video models.',
      });
    }
  }

  const restorationGlobalWeight = asNumber(train?.augmentation_restoration_loss_weight) ?? 0;
  const restorationRequested =
    restorationGlobalWeight > 0 ||
    datasets.some(dataset => (asNumber((dataset as any).augmentation_restoration_loss_weight) ?? 0) > 0);
  if (restorationRequested) {
    const geometricMethods = new Set([
      'HorizontalFlip',
      'VerticalFlip',
      'Rotate',
      'Affine',
      'Perspective',
      'ElasticTransform',
      'GridDistortion',
      'OpticalDistortion',
      'RandomResizedCrop',
    ]);
    const datasetsWithAugmentations = datasets.filter(
      dataset => Array.isArray(dataset.augmentations) && dataset.augmentations.length > 0,
    );
    const effectiveRestorationWeight = (dataset: DatasetConfig) => {
      const weight = asNumber(dataset.augmentation_restoration_loss_weight);
      return weight === null ? restorationGlobalWeight : weight;
    };
    const activeWithAugmentations = datasetsWithAugmentations.filter(
      dataset => effectiveRestorationWeight(dataset) > 0,
    );

    if (datasetsWithAugmentations.length === 0) {
      add({
        id: 'train.augmentation_restoration.no_augmentations',
        path: 'train.augmentation_restoration_loss_weight',
        severity: 'warning',
        section: 'Auxiliary Losses',
        target: 'aux',
        title: 'Augmentation restoration has no augmentations',
        message:
          'This loss compares the x0 prediction against the unaugmented image, so it needs at least one dataset with augmentations. Add augmentations or set the weight to 0.',
      });
    } else {
      if (activeWithAugmentations.length === 0) {
        add({
          id: 'train.augmentation_restoration.no_active_pair',
          path: 'train.augmentation_restoration_loss_weight',
          severity: 'warning',
          section: 'Auxiliary Losses',
          target: 'aux',
          title: 'Augmentation restoration is inactive',
          message:
            'No dataset has both a positive augmentation restoration weight and augmentations, so the loss will be skipped.',
        });
      }
      const geometric = activeWithAugmentations.find(dataset =>
        dataset.augmentations!.some(entry => geometricMethods.has(entry.method)),
      );
      if (geometric) {
        add({
          id: 'train.augmentation_restoration.geometric',
          path: 'train.augmentation_restoration_loss_weight',
          severity: 'warning',
          section: 'Auxiliary Losses',
          target: 'aux',
          title: 'Augmentation restoration is paired with geometric transforms',
          message:
            'Geometric transforms move the image, so the clean target no longer lines up with the augmented input. Use photometric, blur, noise, or compression augmentations for this loss.',
        });
      }
    }
    if ((train as any)?.train_turbo === true) {
      add({
        id: 'train.augmentation_restoration.train_turbo',
        path: 'train.augmentation_restoration_loss_weight',
        severity: 'warning',
        section: 'Auxiliary Losses',
        target: 'aux',
        title: 'Augmentation restoration may conflict with train_turbo',
        message:
          'train_turbo trains on very few timesteps. The restoration term is most useful in the low-noise refinement range, so verify it still helps with turbo training.',
      });
    }
    if ((train as any)?.cache_restoration_targets !== false) {
      const cacheIncompatible = activeWithAugmentations.find(
        dataset => (dataset as any).random_crop === true || (dataset as any).random_scale === true,
      );
      if (cacheIncompatible) {
        add({
          id: 'train.augmentation_restoration.cache_random_crop',
          path: 'train.cache_restoration_targets',
          severity: 'warning',
          section: 'Auxiliary Losses',
          target: 'aux',
          title: 'Restoration target caching is disabled by random crop',
          message:
            'This dataset uses random_crop or random_scale, so its clean target changes on every load. The restoration loss will encode the target every step instead of caching it. Disable target caching or turn off random cropping to make the cache effective.',
        });
      }
    }
  }

  if ((process as any)?.subject_mask?.perceptual_restrict_to_body === true) {
    add({
      id: 'global.subject_mask.perceptual_restrict_to_body.unsupported',
      path: 'subject_mask.perceptual_restrict_to_body',
      severity: 'warning',
      section: 'Auxiliary Losses',
      target: 'aux',
      title: 'Perceptual body restriction is not implemented',
      message:
        'The trainer accepts subject_mask.perceptual_restrict_to_body but no loss reads it, so enabling it has no effect.',
    });
  }

  if (hasValue(train, 'loss_split') && !depthLossActive) {
    add({
      id: 'train.loss_split.unused',
      path: 'train.loss_split',
      severity: 'warning',
      section: 'Auxiliary Losses',
      target: 'aux',
      title: 'Loss split is unused',
      message: 'train.loss_split only has an effect when a depth consistency loss weight is active.',
    });
  }

  const guard = train?.bad_state_guard;
  if (guard?.enabled === true) {
    if (!hasValue(guard, 'path')) {
      add({
        id: 'train.bad_state_guard.path.missing',
        path: 'train.bad_state_guard.path',
        severity: 'error',
        section: 'Auxiliary Losses',
        target: 'aux',
        title: 'Bad state guard has no image folder',
        message:
          'bad_state_guard.path must point at a folder of bad-state images. ' +
          'Training fails when the guard first runs with no path.',
      });
    }
    const guardProbability = asNumber(guard.probability);
    if (guardProbability !== null && guardProbability <= 0) {
      add({
        id: 'train.bad_state_guard.probability.zero',
        path: 'train.bad_state_guard.probability',
        severity: 'warning',
        section: 'Auxiliary Losses',
        target: 'aux',
        title: 'Bad state guard never applies',
        message: 'probability is 0, so the guard is skipped on every step.',
      });
    }
    if ((guard.mode || 'standard') === 'adaptive_repel') {
      const warmup = asNumber(guard.warmup_steps) ?? 0;
      const steps = asNumber(train?.steps) ?? 0;
      if (steps > 0 && warmup >= steps) {
        add({
          id: 'train.bad_state_guard.warmup.too_long',
          path: 'train.bad_state_guard.warmup_steps',
          severity: 'warning',
          section: 'Auxiliary Losses',
          target: 'aux',
          title: 'Adaptive repel never activates',
          message: `warmup_steps (${warmup}) is not below steps (${steps}), so the repel term never starts.`,
        });
      }
    }
  }

  if (train?.reg_consistency_loss === true) {
    if (!datasets.some(dataset => dataset.is_reg === true)) {
      add({
        id: 'train.reg_consistency.no_reg_dataset',
        path: 'train.reg_consistency_loss',
        severity: 'warning',
        section: 'Auxiliary Losses',
        target: 'aux',
        title: 'Regularization consistency has no reg dataset',
        message:
          'This loss only runs on items from a dataset marked as regularization. Add one or turn the loss off.',
      });
    }
    const regLossType = String(train.reg_consistency_loss_type || 'mse').toLowerCase();
    if (!REG_CONSISTENCY_LOSS_TYPES.has(regLossType)) {
      add({
        id: 'train.reg_consistency.loss_type.invalid',
        path: 'train.reg_consistency_loss_type',
        severity: 'error',
        section: 'Auxiliary Losses',
        target: 'aux',
        title: 'Unknown reg consistency criterion',
        message: `"${regLossType}" is not a supported reg consistency loss type.`,
      });
    }
    const regTolerance = asNumber(train.reg_consistency_tolerance) ?? 0;
    if (regTolerance > 0 && !regLossType.endsWith('_deadzone')) {
      add({
        id: 'train.reg_consistency.tolerance.unused',
        path: 'train.reg_consistency_tolerance',
        severity: 'warning',
        section: 'Auxiliary Losses',
        target: 'aux',
        title: 'Reg consistency dead zone is unused',
        message: 'reg_consistency_tolerance only applies to the "_deadzone" criteria.',
      });
    }
  }

  const weightNoise = train?.weight_noise;
  if (weightNoise?.enabled === true) {
    const sigma = asNumber(weightNoise.sigma);
    if (sigma !== null && sigma <= 0) {
      add({
        id: 'train.weight_noise.sigma.zero',
        path: 'train.weight_noise.sigma',
        severity: 'warning',
        section: 'Auxiliary Losses',
        target: 'aux',
        title: 'LoRA weight noise has no effect',
        message: 'sigma is 0, so no noise is injected after the optimizer step.',
      });
    }
    const weightNoiseMode = String(weightNoise.mode || 'relative').toLowerCase();
    if (!['relative', 'absolute'].includes(weightNoiseMode)) {
      add({
        id: 'train.weight_noise.mode.invalid',
        path: 'train.weight_noise.mode',
        severity: 'error',
        section: 'Auxiliary Losses',
        target: 'aux',
        title: 'Unknown weight noise mode',
        message: `"${weightNoiseMode}" is not a supported weight noise mode. Use relative or absolute.`,
      });
    }
  }

  // ---------------------------------------------------------
  // General dataset / arch rules
  // ---------------------------------------------------------
  datasets.forEach((dataset, index) => {
    const label = datasetLabel(dataset, index);
    // The trainer expands a resolution list into one dataset per entry, so an
    // empty list silently drops the folder from the run.
    if (Array.isArray(dataset.resolution) && dataset.resolution.length === 0) {
      add({
        id: `dataset.${index}.resolution.empty`,
        path: `datasets[${index}].resolution`,
        severity: 'error',
        section: label,
        target: `dataset-${index}`,
        title: 'No resolutions selected',
        message:
          'This dataset has an empty resolution list, so the trainer would create no dataset from it. Select at least one resolution.',
      });
    }
    if (hasValue(dataset, 'num_repeats')) {
      const rawRepeats = (dataset as any).num_repeats;
      const rawResolution = (dataset as any).resolution;
      const resolutions = Array.isArray(rawResolution)
        ? rawResolution.filter((value): value is number => typeof value === 'number' && Number.isFinite(value))
        : typeof rawResolution === 'number' && Number.isFinite(rawResolution)
          ? [rawResolution]
          : [512];
      const invalidEntry = (value: unknown) =>
        typeof value !== 'number' || !Number.isFinite(value) || value <= 0;

      if (Array.isArray(rawRepeats)) {
        if (rawRepeats.length !== resolutions.length) {
          add({
            id: `dataset.${index}.num_repeats.mismatch`,
            path: `datasets[${index}].num_repeats`,
            severity: 'error',
            section: label,
            target: `dataset-${index}`,
            title: 'Num repeats list must match resolutions',
            message: `num_repeats has ${rawRepeats.length} value${rawRepeats.length === 1 ? '' : 's'} but resolution has ${resolutions.length}. Use one num_repeats value per resolution, in the same order.`,
          });
        } else if (rawRepeats.some(invalidEntry)) {
          add({
            id: `dataset.${index}.num_repeats.invalid`,
            path: `datasets[${index}].num_repeats`,
            severity: 'error',
            section: label,
            target: `dataset-${index}`,
            title: 'Num repeats must be greater than zero',
            message:
              'Every value in the num_repeats list must be a positive number. Fractional values such as 0.5 are allowed.',
          });
        }
      } else if (invalidEntry(rawRepeats)) {
        add({
          id: `dataset.${index}.num_repeats.invalid`,
          path: `datasets[${index}].num_repeats`,
          severity: 'error',
          section: label,
          target: `dataset-${index}`,
          title: 'Num repeats must be greater than zero',
          message: 'Use a whole number, or a fraction such as 0.5 or 1.5, to weight sampling.',
        });
      }
    }

    if (hasValue(dataset, 'batch_size') && dataset.buckets === false) {
      add({
        id: `dataset.${index}.batch_size.no_buckets`,
        path: `datasets[${index}].batch_size`,
        severity: 'error',
        section: label,
        target: `dataset-${index}`,
        title: 'Dataset batch size needs buckets',
        message: 'A per-dataset batch_size requires buckets to be enabled.',
      });
    }

    const hasAugmentations = Array.isArray(dataset.augmentations) && dataset.augmentations.length > 0;
    if (hasAugmentations && (dataset.cache_latents || dataset.cache_latents_to_disk)) {
      add({
        id: `dataset.${index}.augmentations.cache`,
        path: `datasets[${index}].cache_latents_to_disk`,
        severity: 'warning',
        section: label,
        target: `dataset-${index}`,
        title: 'Latent caching is disabled by augmentations',
        message:
          'The trainer turns caching off when augmentations are enabled, because augmented images cannot be cached.',
      });
    }

    if (arch && arch.group !== 'audio') {
      const audioFields = ['do_audio', 'audio_normalize', 'audio_preserve_pitch'] as const;
      if (audioFields.some(key => dataset[key] === true)) {
        add({
          id: `dataset.${index}.audio.unsupported`,
          path: `datasets[${index}].do_audio`,
          severity: 'warning',
          section: label,
          target: `dataset-${index}`,
          title: 'Audio options are unused',
          message: 'The selected model is not an audio model, so audio dataset options have no effect.',
        });
      }
    }

    if (arch && arch.group !== 'video') {
      if (dataset.do_i2v === true) {
        add({
          id: `dataset.${index}.i2v.unsupported`,
          path: `datasets[${index}].do_i2v`,
          severity: 'warning',
          section: label,
          target: `dataset-${index}`,
          title: 'I2V option is unused',
          message: 'The selected model is not a video model, so do_i2v has no effect.',
        });
      }
      if ((asNumber(dataset.num_frames) ?? 1) > 1) {
        add({
          id: `dataset.${index}.num_frames.unsupported`,
          path: `datasets[${index}].num_frames`,
          severity: 'warning',
          section: label,
          target: `dataset-${index}`,
          title: 'Video frame count is unused',
          message: 'The selected model is not a video model, so num_frames has no effect.',
        });
      }
    }

    if (
      dataset.auto_frame_count === true &&
      arch?.additionalSections &&
      !arch.additionalSections.includes('datasets.auto_frame_count')
    ) {
      add({
        id: `dataset.${index}.auto_frame_count.unsupported`,
        path: `datasets[${index}].auto_frame_count`,
        severity: 'warning',
        section: label,
        target: `dataset-${index}`,
        title: 'Auto frame count is unused',
        message: 'The selected model does not support auto_frame_count.',
      });
    }
  });

  if (train?.pool_datasets && datasets.length > 1) {
    const batchSizes = new Set(
      datasets.map(ds => (ds.batch_size !== undefined && ds.batch_size !== null ? ds.batch_size : train.batch_size)),
    );
    if (batchSizes.size > 1) {
      add({
        id: 'train.pool_datasets.batch_size',
        path: 'train.pool_datasets',
        severity: 'error',
        section: 'Datasets',
        target: 'datasets',
        title: 'Pooled datasets need the same batch size',
        message: `pool_datasets requires every dataset to resolve to the same batch size, got ${Array.from(batchSizes).join(', ')}.`,
      });
    }
  }

  if (train?.validation_config && train.validation_config.validation_items?.length === 0) {
    add({
      id: 'train.validation_config.empty',
      path: 'train.validation_config.validation_items',
      severity: 'warning',
      section: 'Training',
      target: 'training',
      title: 'Validation has no images',
      message: 'Validation is enabled but no validation images are configured, so it will do nothing.',
    });
  }

  // EMA window against the run length. This is the one part of the EMA hint in
  // the form that needs no dataset stats, so the audit can carry it too: a
  // window beyond ~2% of the run means the artifact trails the live weights by
  // enough to be visible. The form hint shows the same number in steps.
  if (train?.ema_config?.use_ema) {
    const decay = asNumber((train.ema_config as any).ema_decay);
    const steps = asNumber((train as any).steps);
    if (decay !== null && decay > 0 && decay < 1 && steps !== null && steps > 0) {
      const windowSteps = 1 / (1 - decay);
      const share = windowSteps / steps;
      if (share > 0.02) {
        const suggested = Math.round(Math.min(1 - 1 / (0.01 * steps), 0.9995) * 1000) / 1000;
        add({
          id: 'train.ema_config.window',
          path: 'train.ema_config',
          severity: 'warning',
          section: 'Training',
          target: 'training',
          title: 'EMA window is long for this run',
          message: `ema_decay ${decay} averages the last ~${Math.round(windowSteps).toLocaleString()} steps — about ${Math.round(
            share * 100,
          )}% of this ${steps}-step run — so the saved file trails the live weights by that much. Something near ${suggested} puts the window at ~1%.`,
        });
      }
    }
  }

  // Stable ordering: errors first, then warnings, then info.
  const order: Record<AuditSeverity, number> = { error: 0, warning: 1, info: 2 };
  return issues.sort((a, b) => order[a.severity] - order[b.severity] || a.section.localeCompare(b.section));
}

export function countIssues(issues: AuditIssue[]) {
  return issues.reduce(
    (acc, issue) => {
      acc[issue.severity] += 1;
      acc.total += 1;
      return acc;
    },
    { error: 0, warning: 0, info: 0, total: 0 },
  );
}
