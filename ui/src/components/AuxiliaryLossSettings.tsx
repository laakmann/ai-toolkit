'use client';

import { Checkbox, FormGroup, NumberInput, SelectInput, TextInput } from '@/components/formInputs';
import { InlineIssues } from '@/components/ConfigAuditPanel';
import type { AuditIssue } from '@/app/jobs/new/audit';
import type { ProcessConfig, TrainConfig } from '@/types';

const toNumber = (value: unknown): number | null => {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value === 'string' && value.trim() !== '' && Number.isFinite(Number(value))) return Number(value);
  return null;
};

export default function AuxiliaryLossSettings({
  train,
  processConfig,
  setJobConfig,
  disabled,
  issues = [],
}: {
  train: TrainConfig;
  processConfig: ProcessConfig;
  setJobConfig: (value: any, key: string) => void;
  disabled?: boolean;
  issues?: AuditIssue[];
}) {
  const depth = processConfig.depth_consistency as any;
  const face = processConfig.face_id as any;
  const subjectMask = processConfig.subject_mask as any;
  const regConsistency = train.reg_consistency_loss === true;
  const regLossType = train.reg_consistency_loss_type || 'mse';
  const guard = train.bad_state_guard;
  const weightNoise = train.weight_noise;
  const guardAdaptive = guard?.mode === 'adaptive_repel';

  const setDepth = (key: string, value: unknown) => setJobConfig(value, `config.process[0].depth_consistency.${key}`);
  const setFace = (key: string, value: unknown) => setJobConfig(value, `config.process[0].face_id.${key}`);
  const setMask = (key: string, value: unknown) => setJobConfig(value, `config.process[0].subject_mask.${key}`);
  const setTrain = (key: string, value: unknown) => setJobConfig(value, `config.process[0].train.${key}`);

  const lossSplitValue = train.loss_split || '';

  return (
    <div className="space-y-4">
      <p className="text-[11px] text-gray-500">
        These are the defaults every dataset inherits. Per-dataset overrides live in each dataset card. Leave a field
        empty to use the class default.
      </p>

      <FormGroup label="Depth Consistency">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          <NumberInput
            label="Weight"
            value={toNumber(depth?.loss_weight)}
            allowEmpty
            disabled={disabled}
            placeholder="0.1"
            onChange={value => setDepth('loss_weight', value === null ? undefined : value)}
          />
          <NumberInput
            label="Min t"
            value={toNumber(depth?.loss_min_t)}
            allowEmpty
            disabled={disabled}
            placeholder="0.0"
            onChange={value => setDepth('loss_min_t', value === null ? undefined : value)}
          />
          <NumberInput
            label="Max t"
            value={toNumber(depth?.loss_max_t)}
            allowEmpty
            disabled={disabled}
            placeholder="1.0"
            onChange={value => setDepth('loss_max_t', value === null ? undefined : value)}
          />
        </div>
      </FormGroup>

      <FormGroup label="Face / Body Perceptual">
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          <NumberInput
            label="Identity Weight"
            value={toNumber(face?.identity_loss_weight)}
            allowEmpty
            disabled={disabled}
            placeholder="0.0"
            onChange={value => setFace('identity_loss_weight', value === null ? undefined : value)}
          />
          <NumberInput
            label="Identity Min t"
            value={toNumber(face?.identity_loss_min_t)}
            allowEmpty
            disabled={disabled}
            placeholder="0.0"
            onChange={value => setFace('identity_loss_min_t', value === null ? undefined : value)}
          />
          <NumberInput
            label="Identity Max t"
            value={toNumber(face?.identity_loss_max_t)}
            allowEmpty
            disabled={disabled}
            placeholder="1.0"
            onChange={value => setFace('identity_loss_max_t', value === null ? undefined : value)}
          />
          <NumberInput
            label="Identity Min Cos"
            value={toNumber(face?.identity_loss_min_cos)}
            allowEmpty
            disabled={disabled}
            placeholder="0.2"
            onChange={value => setFace('identity_loss_min_cos', value === null ? undefined : value)}
          />

          <NumberInput
            label="Landmark Weight"
            value={toNumber(face?.landmark_loss_weight)}
            allowEmpty
            disabled={disabled}
            placeholder="0.0"
            onChange={value => setFace('landmark_loss_weight', value === null ? undefined : value)}
          />
          <NumberInput
            label="Body Proportion Weight"
            value={toNumber(face?.body_proportion_loss_weight)}
            allowEmpty
            disabled={disabled}
            placeholder="0.0"
            onChange={value => setFace('body_proportion_loss_weight', value === null ? undefined : value)}
          />
          <NumberInput
            label="Body Proportion Min t"
            value={toNumber(face?.body_proportion_loss_min_t)}
            allowEmpty
            disabled={disabled}
            placeholder="0.0"
            onChange={value => setFace('body_proportion_loss_min_t', value === null ? undefined : value)}
          />
          <NumberInput
            label="Body Proportion Max t"
            value={toNumber(face?.body_proportion_loss_max_t)}
            allowEmpty
            disabled={disabled}
            placeholder="1.0"
            onChange={value => setFace('body_proportion_loss_max_t', value === null ? undefined : value)}
          />

          <NumberInput
            label="Body Shape Weight"
            value={toNumber(face?.body_shape_loss_weight)}
            allowEmpty
            disabled={disabled}
            placeholder="0.0"
            onChange={value => setFace('body_shape_loss_weight', value === null ? undefined : value)}
          />
          <NumberInput
            label="Body Shape Min t"
            value={toNumber(face?.body_shape_loss_min_t)}
            allowEmpty
            disabled={disabled}
            placeholder="0.4"
            onChange={value => setFace('body_shape_loss_min_t', value === null ? undefined : value)}
          />
          <NumberInput
            label="Body Shape Max t"
            value={toNumber(face?.body_shape_loss_max_t)}
            allowEmpty
            disabled={disabled}
            placeholder="0.8"
            onChange={value => setFace('body_shape_loss_max_t', value === null ? undefined : value)}
          />
          <NumberInput
            label="Body Shape Min Cos"
            value={toNumber(face?.body_shape_loss_min_cos)}
            allowEmpty
            disabled={disabled}
            placeholder="0.2"
            onChange={value => setFace('body_shape_loss_min_cos', value === null ? undefined : value)}
          />

          <NumberInput
            label="Normal Weight"
            value={toNumber(face?.normal_loss_weight)}
            allowEmpty
            disabled={disabled}
            placeholder="0.0"
            onChange={value => setFace('normal_loss_weight', value === null ? undefined : value)}
          />
          <NumberInput
            label="Normal Min t"
            value={toNumber(face?.normal_loss_min_t)}
            allowEmpty
            disabled={disabled}
            placeholder="0.4"
            onChange={value => setFace('normal_loss_min_t', value === null ? undefined : value)}
          />
          <NumberInput
            label="Normal Max t"
            value={toNumber(face?.normal_loss_max_t)}
            allowEmpty
            disabled={disabled}
            placeholder="0.8"
            onChange={value => setFace('normal_loss_max_t', value === null ? undefined : value)}
          />
          <NumberInput
            label="VAE Anchor Weight"
            value={toNumber(face?.vae_anchor_loss_weight)}
            allowEmpty
            disabled={disabled}
            placeholder="0.0"
            onChange={value => setFace('vae_anchor_loss_weight', value === null ? undefined : value)}
          />
          <NumberInput
            label="VAE Anchor Min t"
            value={toNumber(face?.vae_anchor_loss_min_t)}
            allowEmpty
            disabled={disabled}
            placeholder="0.0"
            onChange={value => setFace('vae_anchor_loss_min_t', value === null ? undefined : value)}
          />
          <NumberInput
            label="VAE Anchor Max t"
            value={toNumber(face?.vae_anchor_loss_max_t)}
            allowEmpty
            disabled={disabled}
            placeholder="0.5"
            onChange={value => setFace('vae_anchor_loss_max_t', value === null ? undefined : value)}
          />
          <NumberInput
            label="Face Suppression Weight"
            value={toNumber(face?.face_suppression_weight)}
            allowEmpty
            disabled={disabled}
            placeholder="off"
            onChange={value => setFace('face_suppression_weight', value === null ? undefined : value)}
          />
          <NumberInput
            label="Face Suppression Expand"
            value={toNumber(face?.face_suppression_expand)}
            allowEmpty
            disabled={disabled}
            placeholder="2.0"
            onChange={value => setFace('face_suppression_expand', value === null ? undefined : value)}
          />
          <SelectInput
            label="Face Suppression Soft"
            value={face?.face_suppression_soft === true ? 'true' : face?.face_suppression_soft === false ? 'false' : ''}
            disabled={disabled}
            options={[
              { value: '', label: 'Default (off)' },
              { value: 'true', label: 'On' },
              { value: 'false', label: 'Off' },
            ]}
            onChange={value => setFace('face_suppression_soft', value === '' ? undefined : value === 'true')}
          />
        </div>
      </FormGroup>

      <FormGroup label="Latent Perceptual">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          <NumberInput
            label="Weight"
            value={toNumber(train.latent_perceptual_loss_weight)}
            allowEmpty
            disabled={disabled}
            placeholder="0.0"
            onChange={value => setTrain('latent_perceptual_loss_weight', value === null ? undefined : value)}
          />
          <NumberInput
            label="Min t"
            value={toNumber(train.latent_perceptual_loss_min_t)}
            allowEmpty
            disabled={disabled}
            placeholder="0.0"
            onChange={value => setTrain('latent_perceptual_loss_min_t', value === null ? undefined : value)}
          />
          <NumberInput
            label="Max t"
            value={toNumber(train.latent_perceptual_loss_max_t)}
            allowEmpty
            disabled={disabled}
            placeholder="0.5"
            onChange={value => setTrain('latent_perceptual_loss_max_t', value === null ? undefined : value)}
          />
        </div>
        <p className="mt-1 text-[11px] text-gray-500">
          The global weight must be above zero before per-dataset latent perceptual overrides can apply.
        </p>
      </FormGroup>

      <FormGroup label="Augmentation Restoration" docKey="train.augmentation_restoration_loss_weight">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          <NumberInput
            label="Weight"
            value={toNumber(train.augmentation_restoration_loss_weight)}
            allowEmpty
            disabled={disabled}
            placeholder="0.0 (off)"
            onChange={value => setTrain('augmentation_restoration_loss_weight', value === null ? undefined : value)}
          />
          <NumberInput
            label="Min t"
            value={toNumber(train.augmentation_restoration_loss_min_t)}
            allowEmpty
            disabled={disabled}
            placeholder="0.0"
            onChange={value => setTrain('augmentation_restoration_loss_min_t', value === null ? undefined : value)}
          />
          <NumberInput
            label="Max t"
            value={toNumber(train.augmentation_restoration_loss_max_t)}
            allowEmpty
            disabled={disabled}
            placeholder="0.5"
            onChange={value => setTrain('augmentation_restoration_loss_max_t', value === null ? undefined : value)}
          />
        </div>
        <div className="mt-2 flex flex-wrap items-center gap-3">
          <button
            type="button"
            disabled={disabled}
            onClick={() => {
              setTrain('augmentation_restoration_loss_weight', 0.2);
              setTrain('augmentation_restoration_loss_min_t', 0.0);
              setTrain('augmentation_restoration_loss_max_t', 0.5);
            }}
            className="rounded border border-gray-700 px-2 py-1 text-[11px] text-gray-300 hover:bg-gray-800 disabled:opacity-40"
          >
            Use recommended (0.2 / 0.0 / 0.5)
          </button>
          <Checkbox
            label="Cache clean targets"
            checked={train.cache_restoration_targets !== false}
            disabled={disabled}
            onChange={value => setTrain('cache_restoration_targets', value)}
          />
        </div>
        <p className="mt-1 text-[11px] text-gray-500">
          Adds a bounded MSE between the x0 prediction and the unaugmented image. The main loss still targets the
          augmented image, so this term teaches the model to see through noise, blur, and compression instead of
          reproducing it. Requires dataset augmentations and only runs for flow-matching / x0 models. A per-dataset
          weight overrides the global value; zero disables it. Start at 0.1–0.5 and leave geometric transforms out so
          the clean target stays aligned. Clean targets are encoded once and cached in memory; datasets using random crop
          or random scale fall back to encoding every step. Disable caching for very large datasets.
        </p>
      </FormGroup>

      <FormGroup label="Subject Masks">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          <Checkbox
            label="Enable subject masks"
            checked={subjectMask?.enabled === true}
            disabled={disabled}
            onChange={value => setMask('enabled', value)}
          />
          <Checkbox
            label="Restrict perceptual losses to body"
            checked={subjectMask?.perceptual_restrict_to_body === true}
            disabled={disabled}
            onChange={value => setMask('perceptual_restrict_to_body', value)}
          />
        </div>
      </FormGroup>

      <FormGroup label="Loss Split">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          <SelectInput
            label="Global Loss Split"
            value={lossSplitValue}
            disabled={disabled}
            options={[
              { value: '', label: 'Auto' },
              { value: 'sum', label: 'Sum diffusion + depth' },
              { value: 'diffusion_depth', label: 'Alternate diffusion / depth' },
            ]}
            onChange={value => setTrain('loss_split', value === '' ? undefined : value)}
          />
        </div>
      </FormGroup>

      <FormGroup label="Regularization Consistency" docKey="train.reg_consistency_loss">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-4">
          <Checkbox
            label="Enable"
            checked={regConsistency}
            disabled={disabled}
            onChange={value => setTrain('reg_consistency_loss', value ? true : undefined)}
          />
          <NumberInput
            label="Multiplier"
            value={toNumber(train.reg_consistency_multiplier)}
            allowEmpty
            disabled={disabled || !regConsistency}
            placeholder="0.25"
            min={0}
            onChange={value => setTrain('reg_consistency_multiplier', value === null ? undefined : value)}
          />
          <SelectInput
            label="Mode"
            value={train.reg_consistency_mode || 'replace'}
            disabled={disabled || !regConsistency}
            options={[
              { value: 'replace', label: 'Replace reg loss' },
              { value: 'add', label: 'Add to reg loss' },
            ]}
            onChange={value => setTrain('reg_consistency_mode', value)}
          />
          <SelectInput
            label="Criterion"
            value={regLossType}
            disabled={disabled || !regConsistency}
            options={[
              { value: 'mse', label: 'MSE' },
              { value: 'smooth_l1', label: 'Smooth L1' },
              { value: 'mse_deadzone', label: 'MSE + dead zone' },
              { value: 'smooth_l1_deadzone', label: 'Smooth L1 + dead zone' },
              { value: 'cosine', label: 'Cosine distance' },
            ]}
            onChange={value => setTrain('reg_consistency_loss_type', value)}
          />
          {regLossType.endsWith('_deadzone') ? (
            <NumberInput
              label="Dead Zone"
              value={toNumber(train.reg_consistency_tolerance)}
              allowEmpty
              disabled={disabled || !regConsistency}
              placeholder="0.0"
              min={0}
              onChange={value => setTrain('reg_consistency_tolerance', value === null ? undefined : value)}
            />
          ) : null}
          {regLossType.startsWith('smooth_l1') ? (
            <NumberInput
              label="Smooth L1 Beta"
              value={toNumber(train.reg_consistency_smooth_l1_beta)}
              allowEmpty
              disabled={disabled || !regConsistency}
              placeholder="0.01"
              min={0}
              onChange={value => setTrain('reg_consistency_smooth_l1_beta', value === null ? undefined : value)}
            />
          ) : null}
        </div>
        <p className="mt-1 text-[11px] text-gray-500">
          Only applies to regularization datasets. Leave a field empty to use the class default (multiplier 0.25,
          replace, MSE).
        </p>
      </FormGroup>

      <FormGroup label="Bad State Guard" docKey="train.bad_state_guard">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-4">
          <Checkbox
            label="Enable"
            checked={guard?.enabled === true}
            disabled={disabled}
            onChange={value => setTrain('bad_state_guard.enabled', value ? true : undefined)}
          />
          <div className="md:col-span-2">
            <TextInput
              label="Bad State Images"
              value={guard?.path ?? ''}
              disabled={disabled}
              placeholder="/path/to/bad/state/images"
              onChange={value => setTrain('bad_state_guard.path', value === '' ? undefined : value)}
            />
          </div>
          <NumberInput
            label="Multiplier"
            value={toNumber(guard?.multiplier)}
            allowEmpty
            disabled={disabled || guard?.enabled !== true}
            placeholder="0.002"
            min={0}
            onChange={value => setTrain('bad_state_guard.multiplier', value === null ? undefined : value)}
          />
          <NumberInput
            label="Probability"
            value={toNumber(guard?.probability)}
            allowEmpty
            disabled={disabled || guard?.enabled !== true}
            placeholder="0.2"
            min={0}
            max={1}
            onChange={value => setTrain('bad_state_guard.probability', value === null ? undefined : value)}
          />
          <SelectInput
            label="Mode"
            value={guard?.mode || 'standard'}
            disabled={disabled || guard?.enabled !== true}
            options={[
              { value: 'standard', label: 'Standard' },
              { value: 'adaptive_repel', label: 'Adaptive repel' },
            ]}
            onChange={value => setTrain('bad_state_guard.mode', value)}
          />
          <NumberInput
            label="Base Weight"
            value={toNumber(guard?.base_weight)}
            allowEmpty
            disabled={disabled || guard?.enabled !== true}
            placeholder="1.0"
            min={0}
            onChange={value => setTrain('bad_state_guard.base_weight', value === null ? undefined : value)}
          />
          <SelectInput
            label="Match Strategy"
            value={guard?.match_strategy || 'nearest_aspect'}
            disabled={disabled || guard?.enabled !== true}
            options={[
              { value: 'nearest_aspect', label: 'Nearest aspect' },
              { value: 'random', label: 'Random' },
            ]}
            onChange={value => setTrain('bad_state_guard.match_strategy', value)}
          />
          <SelectInput
            label="Resize Mode"
            value={guard?.resize_mode || 'contain'}
            disabled={disabled || guard?.enabled !== true}
            options={[
              { value: 'contain', label: 'Contain (letterbox)' },
              { value: 'cover', label: 'Cover (crop)' },
              { value: 'stretch', label: 'Stretch' },
            ]}
            onChange={value => setTrain('bad_state_guard.resize_mode', value)}
          />
          <Checkbox
            label="Apply to reg"
            checked={guard?.apply_to_reg === true}
            disabled={disabled || guard?.enabled !== true}
            onChange={value => setTrain('bad_state_guard.apply_to_reg', value ? true : undefined)}
          />
          <Checkbox
            label="Cache latents"
            checked={guard?.cache_latents !== false}
            disabled={disabled || guard?.enabled !== true}
            onChange={value => setTrain('bad_state_guard.cache_latents', value)}
          />
        </div>

        {guardAdaptive ? (
          <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-4">
            <NumberInput
              label="Trigger Threshold"
              value={toNumber(guard?.trigger_threshold)}
              allowEmpty
              disabled={disabled}
              placeholder="0.0"
              onChange={value => setTrain('bad_state_guard.trigger_threshold', value === null ? undefined : value)}
            />
            <NumberInput
              label="Repel Weight"
              value={toNumber(guard?.repel_weight)}
              allowEmpty
              disabled={disabled}
              placeholder="1.0"
              min={0}
              onChange={value => setTrain('bad_state_guard.repel_weight', value === null ? undefined : value)}
            />
            <NumberInput
              label="Repel Margin"
              value={toNumber(guard?.repel_margin)}
              allowEmpty
              disabled={disabled}
              placeholder="0.0"
              min={0}
              onChange={value => setTrain('bad_state_guard.repel_margin', value === null ? undefined : value)}
            />
            <NumberInput
              label="Max Repel Scale"
              value={toNumber(guard?.max_repel_scale)}
              allowEmpty
              disabled={disabled}
              placeholder="3.0"
              min={1}
              onChange={value => setTrain('bad_state_guard.max_repel_scale', value === null ? undefined : value)}
            />
            <NumberInput
              label="Triggered Boost"
              value={toNumber(guard?.triggered_repel_boost)}
              allowEmpty
              disabled={disabled}
              placeholder="1.0"
              min={0}
              onChange={value => setTrain('bad_state_guard.triggered_repel_boost', value === null ? undefined : value)}
            />
            <SelectInput
              label="On Trigger"
              value={guard?.on_trigger_action || 'add'}
              disabled={disabled}
              options={[
                { value: 'add', label: 'Add repel to base' },
                { value: 'replace_base', label: 'Replace base loss' },
              ]}
              onChange={value => setTrain('bad_state_guard.on_trigger_action', value)}
            />
            <NumberInput
              label="Warmup Steps"
              value={toNumber(guard?.warmup_steps)}
              allowEmpty
              disabled={disabled}
              placeholder="0"
              min={0}
              onChange={value => setTrain('bad_state_guard.warmup_steps', value === null ? undefined : value)}
            />
          </div>
        ) : null}
        <p className="mt-1 text-[11px] text-gray-500">
          Requires a flow-matching model. The guard samples an image from this folder and penalizes predictions that
          drift toward it; adaptive repel only adds pressure once the prediction is closer to the bad state than the
          target.
        </p>
      </FormGroup>

      <FormGroup label="LoRA Weight Noise" docKey="train.weight_noise">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-5">
          <Checkbox
            label="Enable"
            checked={weightNoise?.enabled === true}
            disabled={disabled}
            onChange={value => setTrain('weight_noise.enabled', value ? true : undefined)}
          />
          <SelectInput
            label="Mode"
            value={weightNoise?.mode || 'relative'}
            disabled={disabled || weightNoise?.enabled !== true}
            options={[
              { value: 'relative', label: 'Relative to RMS' },
              { value: 'absolute', label: 'Absolute sigma' },
            ]}
            onChange={value => setTrain('weight_noise.mode', value)}
          />
          <NumberInput
            label="Sigma"
            value={toNumber(weightNoise?.sigma)}
            allowEmpty
            disabled={disabled || weightNoise?.enabled !== true}
            placeholder="0.0125"
            min={0}
            onChange={value => setTrain('weight_noise.sigma', value === null ? undefined : value)}
          />
          <NumberInput
            label="Log Every"
            value={toNumber(weightNoise?.log_every)}
            allowEmpty
            disabled={disabled || weightNoise?.enabled !== true}
            placeholder="50"
            min={0}
            onChange={value => setTrain('weight_noise.log_every', value === null ? undefined : value)}
          />
          <div className="flex items-start pt-1">
            <Checkbox
              label="Bound norm"
              checked={weightNoise?.bound_norm === true}
              disabled={disabled || weightNoise?.enabled !== true}
              onChange={value => setTrain('weight_noise.bound_norm', value ? true : undefined)}
            />
          </div>
        </div>
        <p className="mt-1 text-[11px] text-gray-500">
          Adds Gaussian noise to LoRA weights after every optimizer step, which keeps the update from collapsing onto a
          narrow direction. Leave disabled if you are not sure you want it.
        </p>
      </FormGroup>

      <InlineIssues issues={issues.filter(issue => issue.target === 'aux')} />
    </div>
  );
}
