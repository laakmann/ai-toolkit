'use client';

import { useState } from 'react';
import { ChevronDown } from 'lucide-react';
import classNames from 'classnames';
import { Checkbox, FormGroup, NumberInput, SelectInput } from '@/components/formInputs';
import TimestepWeightsInput from '@/components/TimestepWeightsInput';
import DatasetAugmentationsSection from '@/components/DatasetAugmentationsSection';
import CollapsibleSection from '@/components/CollapsibleSection';
import {
  DATASET_LOSS_TYPE_OPTIONS,
  FIXED_STEP_TIMESTEP_TYPES,
  RANGE_IGNORING_TIMESTEP_TYPES,
  TIMESTEP_BIAS_OPTIONS,
  TIMESTEP_TYPE_OPTIONS,
  type AuditIssue,
} from '@/app/jobs/new/audit';
import { InlineIssues } from '@/components/ConfigAuditPanel';
import type { DatasetConfig, ProcessConfig, TrainConfig } from '@/types';

interface AuxLossRule {
  key: string;
  label: string;
  weightKey: keyof DatasetConfig;
  minKey?: keyof DatasetConfig;
  maxKey?: keyof DatasetConfig;
  minCosKey?: keyof DatasetConfig;
  globalBlock: 'face_id' | 'depth_consistency' | 'train';
  globalWeightKey: string;
  /** Global min/max keys for train-block rules. */
  globalMinKey?: string;
  globalMaxKey?: string;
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
  },
];

// Timestep overrides: everything the trainer reads from the dataset instead of
// the train block. A fixed-step timestep type makes the range and bias unused,
// which is what the amber status is for.
const TIMESTEP_KEYS: Array<keyof DatasetConfig> = [
  'timestep_type',
  'min_denoising_steps',
  'max_denoising_steps',
  'content_or_style',
  'timestep_weights',
];

// The residual-loss overrides that are not per-loss weights.
const LOSS_KEYS: Array<keyof DatasetConfig> = ['loss_type', 'loss_highpass_bands', 'loss_split'];

const AUX_EXTRA_KEYS: Array<keyof DatasetConfig> = [
  'face_suppression_weight',
  'face_suppression_expand',
  'face_suppression_soft',
  'perceptual_restrict_to_body',
  'reg_consistency_multiplier',
];

const AUX_KEYS: Array<keyof DatasetConfig> = [
  ...AUX_LOSSES.flatMap(rule =>
    [rule.weightKey, rule.minKey, rule.maxKey, rule.minCosKey].filter(
      (key): key is keyof DatasetConfig => key !== undefined,
    ),
  ),
  ...AUX_EXTRA_KEYS,
];

const isDefined = (value: unknown) => value !== undefined && value !== null && value !== '';
// An empty timestep_weights array is "not set", not an override.
const isSet = (value: unknown) => (Array.isArray(value) ? value.length > 0 : isDefined(value));

const toNumber = (value: unknown): number | null => {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value === 'string' && value.trim() !== '' && Number.isFinite(Number(value))) return Number(value);
  return null;
};

function InheritAllButton({
  onClick,
  disabled,
  className,
}: {
  onClick: () => void;
  disabled?: boolean;
  className?: string;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      className={classNames(
        'rounded border border-gray-700 px-2 py-1 text-[10px] text-gray-400 hover:bg-gray-800 disabled:opacity-40',
        className,
      )}
    >
      Inherit all
    </button>
  );
}

function AuxLossRow({
  dataset,
  rule,
  globalValue,
  globalMin,
  globalMax,
  globalMinCos,
  setDataset,
  disabled,
}: {
  dataset: DatasetConfig;
  rule: AuxLossRule;
  globalValue: number | null;
  globalMin: number | null;
  globalMax: number | null;
  globalMinCos: number | null;
  setDataset: (key: keyof DatasetConfig, value: unknown) => void;
  disabled?: boolean;
}) {
  const weight = toNumber(dataset[rule.weightKey]);
  const min = rule.minKey ? toNumber(dataset[rule.minKey]) : null;
  const max = rule.maxKey ? toNumber(dataset[rule.maxKey]) : null;
  const minCos = rule.minCosKey ? toNumber(dataset[rule.minCosKey]) : null;
  const effective = weight ?? globalValue ?? 0;
  const hasRange = isDefined(min) || isDefined(max) || isDefined(minCos);
  const [open, setOpen] = useState(effective > 0 || hasRange);

  const clear = () => {
    setDataset(rule.weightKey, undefined);
    if (rule.minKey) setDataset(rule.minKey, undefined);
    if (rule.maxKey) setDataset(rule.maxKey, undefined);
    if (rule.minCosKey) setDataset(rule.minCosKey, undefined);
  };

  return (
    <div className="rounded border border-gray-800 bg-gray-950/40">
      <button
        type="button"
        onClick={() => setOpen(value => !value)}
        className="flex w-full items-center justify-between gap-2 px-2 py-1.5 text-left"
      >
        <span className="flex min-w-0 items-center gap-2">
          <ChevronDown
            className={classNames('h-3.5 w-3.5 text-gray-500 transition-transform', { '-rotate-90': !open })}
          />
          <span className="truncate text-xs text-gray-300">{rule.label}</span>
        </span>
        <span className={classNames('shrink-0 text-[10px]', effective > 0 ? 'text-emerald-400' : 'text-gray-600')}>
          {effective > 0 ? `active · ${effective}` : 'inherit / off'}
        </span>
      </button>
      {open && (
        <div className="grid grid-cols-2 gap-2 border-t border-gray-800 px-2 pb-2 pt-1 md:grid-cols-4">
          <NumberInput
            label="Weight"
            value={weight}
            allowEmpty
            disabled={disabled}
            placeholder={globalValue !== null ? `global ${globalValue}` : 'inherit'}
            onChange={value => setDataset(rule.weightKey, value === null ? undefined : value)}
          />
          {rule.minKey && (
            <NumberInput
              label="Min t"
              value={min}
              allowEmpty
              disabled={disabled || effective <= 0}
              placeholder={globalMin !== null ? `global ${globalMin}` : 'inherit'}
              onChange={value => setDataset(rule.minKey!, value === null ? undefined : value)}
            />
          )}
          {rule.maxKey && (
            <NumberInput
              label="Max t"
              value={max}
              allowEmpty
              disabled={disabled || effective <= 0}
              placeholder={globalMax !== null ? `global ${globalMax}` : 'inherit'}
              onChange={value => setDataset(rule.maxKey!, value === null ? undefined : value)}
            />
          )}
          {rule.minCosKey && (
            <NumberInput
              label="Min cos"
              value={minCos}
              allowEmpty
              disabled={disabled || effective <= 0}
              placeholder={globalMinCos !== null ? `global ${globalMinCos}` : 'inherit'}
              onChange={value => setDataset(rule.minCosKey!, value === null ? undefined : value)}
            />
          )}
          <InheritAllButton
            onClick={clear}
            disabled={disabled}
            className="col-span-2 self-end md:col-span-1"
          />
        </div>
      )}
    </div>
  );
}

export default function DatasetTrainingSection({
  dataset,
  index,
  train,
  processConfig,
  setJobConfig,
  issues,
  disabled,
  showAugmentations = true,
}: {
  dataset: DatasetConfig;
  index: number;
  train: TrainConfig;
  processConfig: ProcessConfig;
  setJobConfig: (value: any, key: string) => void;
  issues: AuditIssue[];
  disabled?: boolean;
  showAugmentations?: boolean;
}) {
  const setDataset = (key: keyof DatasetConfig, value: unknown) => {
    setJobConfig(value, `config.process[0].datasets[${index}].${String(key)}`);
  };
  const clearKeys = (keys: Array<keyof DatasetConfig>) => {
    for (const key of keys) setDataset(key, undefined);
  };

  // Open state is "the user's last choice, else what the config says". That
  // keeps a group closed for an untouched dataset while still opening one that
  // a template loaded with values, without pinning either forever.
  const [manualTimestep, setManualTimestep] = useState<boolean | null>(null);
  const [manualLoss, setManualLoss] = useState<boolean | null>(null);
  const [manualAux, setManualAux] = useState<boolean | null>(null);

  const globalType = train.timestep_type || 'linear';
  const effectiveType = String(dataset.timestep_type || globalType);
  const fixedStep = FIXED_STEP_TIMESTEP_TYPES.has(effectiveType);
  const ignoresRange = RANGE_IGNORING_TIMESTEP_TYPES.has(effectiveType);

  const globalDepth = processConfig.depth_consistency as any;
  const globalFace = processConfig.face_id as any;

  const globalValueFor = (rule: AuxLossRule): number | null => {
    if (rule.globalBlock === 'train') return toNumber((train as any)[rule.globalWeightKey]);
    if (rule.globalBlock === 'depth_consistency') return toNumber(globalDepth?.[rule.globalWeightKey]);
    return toNumber(globalFace?.[rule.globalWeightKey]);
  };
  const globalRangeFor = (rule: AuxLossRule, key: 'min' | 'max' | 'minCos'): number | null => {
    const datasetKey = key === 'min' ? rule.minKey : key === 'max' ? rule.maxKey : rule.minCosKey;
    if (!datasetKey) return null;
    if (rule.globalBlock === 'train') {
      const trainKey = key === 'min' ? rule.globalMinKey : key === 'max' ? rule.globalMaxKey : null;
      return trainKey ? toNumber((train as any)[trainKey]) : null;
    }
    if (rule.globalBlock === 'depth_consistency') {
      const globalKey = key === 'min' ? 'loss_min_t' : key === 'max' ? 'loss_max_t' : null;
      return globalKey ? toNumber(globalDepth?.[globalKey]) : null;
    }
    return toNumber(globalFace?.[String(datasetKey)]);
  };

  const timestepIssues = issues.filter(issue => issue.target === `dataset-${index}-timestep`);
  const lossIssues = issues.filter(issue => issue.target === `dataset-${index}-loss`);
  const auxIssues = issues.filter(issue => issue.target === `dataset-${index}-aux`);

  const timestepOverrides = TIMESTEP_KEYS.filter(key => isSet(dataset[key]));
  const hasTimestepOverride = timestepOverrides.length > 0;

  const lossOverrides = LOSS_KEYS.filter(key => isSet(dataset[key]));
  const hasLossOverride = lossOverrides.length > 0;
  const lossParts: string[] = [];
  if (isSet(dataset.loss_type)) lossParts.push(String(dataset.loss_type));
  if (isSet(dataset.loss_highpass_bands)) lossParts.push(`bands ${toNumber(dataset.loss_highpass_bands)}`);
  if (isSet(dataset.loss_split)) lossParts.push(`split ${String(dataset.loss_split)}`);

  const auxOverrides = AUX_KEYS.filter(key => isSet(dataset[key]));
  const hasAuxOverride = auxOverrides.length > 0;
  const activeAuxCount = AUX_LOSSES.filter(
    rule => (toNumber(dataset[rule.weightKey]) ?? globalValueFor(rule) ?? 0) > 0,
  ).length;

  // Audit issues force a group open so Jump never lands on a collapsed panel.
  const timestepOpen = manualTimestep ?? (hasTimestepOverride || timestepIssues.length > 0);
  const lossOpen = manualLoss ?? (hasLossOverride || lossIssues.length > 0);
  const auxOpen = manualAux ?? (hasAuxOverride || auxIssues.length > 0);

  const setTriState = (key: keyof DatasetConfig, value: string) => {
    setDataset(key, value === '' ? undefined : value === 'true');
  };

  return (
    <div className="space-y-2 border-t border-gray-800 pt-3">
      <CollapsibleSection
        title="Timestep Overrides"
        docKey="train.timestep_type"
        open={timestepOpen}
        onOpenChange={setManualTimestep}
        disabled={disabled}
        dataAuditTarget={`dataset-${index}-timestep`}
        status={
          hasTimestepOverride
            ? {
                text: fixedStep ? `custom · ${timestepOverrides.length} (unused)` : `custom · ${timestepOverrides.length}`,
                tone: fixedStep ? 'warn' : 'active',
              }
            : { text: `inherit · ${globalType}`, tone: 'off' }
        }
      >
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-4">
          <SelectInput
            label="Timestep Type"
            docKey="train.timestep_type"
            value={String(dataset.timestep_type || '')}
            disabled={disabled}
            options={[
              {
                value: '',
                label: `Inherit global (${globalType})`,
              },
              ...TIMESTEP_TYPE_OPTIONS,
            ]}
            onChange={value => setDataset('timestep_type', value === '' ? undefined : value)}
          />
          <SelectInput
            label="Timestep Bias"
            value={String(dataset.content_or_style || '')}
            disabled={disabled || ignoresRange}
            options={[
              {
                value: '',
                label: `Inherit global (${train.content_or_style || 'balanced'})`,
              },
              ...TIMESTEP_BIAS_OPTIONS,
            ]}
            onChange={value => setDataset('content_or_style', value === '' ? undefined : value)}
          />
          <NumberInput
            label="Min Denoising Steps"
            value={toNumber(dataset.min_denoising_steps)}
            allowEmpty
            disabled={disabled || ignoresRange}
            placeholder={String((train as any).min_denoising_steps ?? 0)}
            onChange={value => setDataset('min_denoising_steps', value === null ? undefined : value)}
          />
          <NumberInput
            label="Max Denoising Steps"
            value={toNumber(dataset.max_denoising_steps)}
            allowEmpty
            disabled={disabled || ignoresRange}
            placeholder={String((train as any).max_denoising_steps ?? 999)}
            onChange={value => setDataset('max_denoising_steps', value === null ? undefined : value)}
          />
          <div>
            <TimestepWeightsInput
              value={dataset.timestep_weights}
              disabled={disabled || fixedStep}
              onChange={value => setDataset('timestep_weights', value)}
            />
          </div>
        </div>

        {fixedStep ? (
          <div className="mt-2 text-xs text-amber-400">
            {effectiveType} selects a fixed step set, so min/max ranges, bias, and weights are not used.
          </div>
        ) : null}
        {effectiveType === 'next_sample' ? (
          <div className="mt-2 text-xs text-gray-500">next_sample uses the range as a start-point window.</div>
        ) : null}

        <InlineIssues issues={timestepIssues} className="mt-2" />
        {hasTimestepOverride && (
          <div className="mt-2 flex justify-end">
            <InheritAllButton onClick={() => clearKeys(TIMESTEP_KEYS)} disabled={disabled} />
          </div>
        )}
      </CollapsibleSection>

      <CollapsibleSection
        title="Loss Overrides"
        docKey="train.loss_type"
        open={lossOpen}
        onOpenChange={setManualLoss}
        disabled={disabled}
        dataAuditTarget={`dataset-${index}-loss`}
        status={
          hasLossOverride
            ? { text: lossParts.join(' · '), tone: 'active' }
            : { text: `inherit · ${String(train.loss_type || 'mse')}`, tone: 'off' }
        }
      >
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
          <SelectInput
            label="Loss Type"
            docKey="datasets.loss_type"
            value={String(dataset.loss_type || '')}
            disabled={disabled}
            options={[
              { value: '', label: `Inherit global (${String(train?.loss_type || 'mse')})` },
              ...DATASET_LOSS_TYPE_OPTIONS,
            ]}
            onChange={value => setDataset('loss_type', value === '' ? undefined : value)}
          />
          <NumberInput
            label="High-Pass Bands"
            docKey="datasets.loss_highpass_bands"
            value={toNumber(dataset.loss_highpass_bands)}
            allowEmpty
            min={0}
            max={4}
            disabled={disabled}
            placeholder={`global ${toNumber((train as any).loss_highpass_bands) ?? 0}`}
            onChange={value => setDataset('loss_highpass_bands', value === null ? undefined : value)}
          />
          <SelectInput
            label="Loss Split"
            value={dataset.loss_split || ''}
            disabled={disabled}
            options={[
              { value: '', label: 'Inherit global' },
              { value: 'sum', label: 'Sum diffusion + depth' },
              { value: 'diffusion_depth', label: 'Alternate diffusion / depth' },
            ]}
            onChange={value => setDataset('loss_split', value === '' ? undefined : value)}
          />
        </div>

        <InlineIssues issues={lossIssues} className="mt-2" />
        {hasLossOverride && (
          <div className="mt-2 flex justify-end">
            <InheritAllButton onClick={() => clearKeys(LOSS_KEYS)} disabled={disabled} />
          </div>
        )}
      </CollapsibleSection>

      <CollapsibleSection
        title="Auxiliary Loss Overrides"
        open={auxOpen}
        onOpenChange={setManualAux}
        disabled={disabled}
        dataAuditTarget={`dataset-${index}-aux`}
        status={
          hasAuxOverride
            ? { text: `${auxOverrides.length} override${auxOverrides.length === 1 ? '' : 's'}`, tone: 'active' }
            : { text: activeAuxCount > 0 ? `inherit · ${activeAuxCount} active` : 'off', tone: 'off' }
        }
      >
        <div className="text-[11px] text-gray-500">
          Leave a field empty to inherit the global value. A weight of 0 disables that loss for this dataset.
        </div>
        <div className="mt-2 grid grid-cols-1 gap-2 lg:grid-cols-2">
          {AUX_LOSSES.map(rule => (
            <AuxLossRow
              key={rule.key}
              dataset={dataset}
              rule={rule}
              disabled={disabled}
              globalValue={globalValueFor(rule)}
              globalMin={globalRangeFor(rule, 'min')}
              globalMax={globalRangeFor(rule, 'max')}
              globalMinCos={globalRangeFor(rule, 'minCos')}
              setDataset={setDataset}
            />
          ))}
        </div>

        <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
          <NumberInput
            label="Face Suppression Weight"
            value={toNumber(dataset.face_suppression_weight)}
            allowEmpty
            disabled={disabled}
            placeholder={
              globalFace?.face_suppression_weight != null ? `global ${globalFace.face_suppression_weight}` : 'inherit'
            }
            onChange={value => setDataset('face_suppression_weight', value === null ? undefined : value)}
          />
          <NumberInput
            label="Face Suppression Expand"
            value={toNumber(dataset.face_suppression_expand)}
            allowEmpty
            disabled={disabled}
            onChange={value => setDataset('face_suppression_expand', value === null ? undefined : value)}
          />
          <SelectInput
            label="Face Suppression Soft"
            value={
              dataset.face_suppression_soft === true ? 'true' : dataset.face_suppression_soft === false ? 'false' : ''
            }
            disabled={disabled}
            options={[
              { value: '', label: 'Inherit global' },
              { value: 'true', label: 'On' },
              { value: 'false', label: 'Off' },
            ]}
            onChange={value => setTriState('face_suppression_soft', value)}
          />
          <SelectInput
            label="Restrict Perceptual To Body"
            value={
              dataset.perceptual_restrict_to_body === true
                ? 'true'
                : dataset.perceptual_restrict_to_body === false
                  ? 'false'
                  : ''
            }
            disabled={disabled}
            options={[
              { value: '', label: 'Inherit global' },
              { value: 'true', label: 'On' },
              { value: 'false', label: 'Off' },
            ]}
            onChange={value => setTriState('perceptual_restrict_to_body', value)}
          />
          <NumberInput
            label="Reg Consistency Multiplier"
            value={toNumber(dataset.reg_consistency_multiplier)}
            allowEmpty
            disabled={disabled}
            placeholder="inherit (1.0)"
            min={0}
            onChange={value => setDataset('reg_consistency_multiplier', value === null ? undefined : value)}
          />
        </div>

        <InlineIssues issues={auxIssues} className="mt-2" />
        {hasAuxOverride && (
          <div className="mt-2 flex justify-end">
            <InheritAllButton onClick={() => clearKeys(AUX_KEYS)} disabled={disabled} />
          </div>
        )}
      </CollapsibleSection>

      {showAugmentations && (
        <div data-audit-target={`dataset-${index}-augmentations`}>
          <DatasetAugmentationsSection
            value={dataset.augmentations}
            onChange={value => setDataset('augmentations', value)}
            shuffle={dataset.shuffle_augmentations}
            onShuffleChange={value => setDataset('shuffle_augmentations', value ? true : undefined)}
            cachingEnabled={Boolean(dataset.cache_latents || dataset.cache_latents_to_disk)}
            disabled={disabled}
          />
        </div>
      )}
    </div>
  );
}
