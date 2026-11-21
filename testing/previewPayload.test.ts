import test from 'node:test';
import assert from 'node:assert/strict';
import {
  applyTriggerMode,
  buildPreviewPayload,
  injectTrigger,
  parseCheckpoint,
  previewSupport,
  selectCheckpoints,
} from '../ui/src/helpers/previewJob.ts';

const jobConfig = (overrides: any = {}) => {
  const processConfig = {
    model: {
      arch: 'zimage',
      name_or_path: 'some/base-model',
      quantize: true,
      qtype: 'convrot8',
      assistant_lora_path: '/models/assistant.safetensors',
      unconditional_lora_path: '/models/uncond.safetensors',
      inference_lora_path: '/models/inference.safetensors',
      lora_path: '/models/base-lora.safetensors',
      low_vram: true,
    },
    network: {
      type: 'lora',
      pretrained_lora_path: '/models/start.safetensors',
    },
    train: { trigger_word: 'ohwx' },
    sample: {
      sampler: 'flowmatch',
      width: 1024,
      height: 768,
      neg: 'blurry',
      seed: 42,
      walk_seed: true,
      guidance_scale: 4,
      sample_steps: 30,
      num_frames: 1,
      fps: 16,
    },
    ...overrides,
  };
  return { config: { process: [processConfig] } };
};

test('preview payload copies the model and drops training-only LoRAs', () => {
  const payload = buildPreviewPayload({
    jobConfig: jobConfig(),
    sample: { prompt: 'a cat' },
    prompt: 'a cat',
    sampleIndex: 2,
    checkpointPath: '/outputs/job/job_000000500.safetensors',
  });

  assert.equal(payload.model.arch, 'zimage');
  assert.equal(payload.model.assistant_lora_path, undefined);
  assert.equal(payload.model.inference_lora_path, undefined);
  assert.equal(payload.model.lora_path, undefined);
  // Ideogram 4 keeps this LoRA on for the negative CFG pass while sampling, so
  // the preview must load it too or its guidance baseline differs.
  assert.equal(payload.model.unconditional_lora_path, '/models/uncond.safetensors');
  assert.equal(payload.model.low_vram, true);
  assert.deepEqual(payload.model.loras, [
    { path: '/outputs/job/job_000000500.safetensors', strength: 1 },
  ]);
});

test('the checkpoint strength comes from network_multiplier', () => {
  const payload = buildPreviewPayload({
    jobConfig: jobConfig(),
    sample: { prompt: 'a cat', network_multiplier: 0.65 },
    prompt: 'a cat',
    sampleIndex: 0,
    checkpointPath: '/outputs/job/job_000000500.safetensors',
  });
  assert.equal(payload.model.loras[0].strength, 0.65);
});

test('arch tags and the flex1 alias are normalized for the engine', () => {
  const tagged = buildPreviewPayload({
    jobConfig: jobConfig({ model: { arch: 'zimage:blue', name_or_path: 'x' } }),
    sample: { prompt: 'a cat' },
    prompt: 'a cat',
    sampleIndex: 0,
  });
  assert.equal(tagged.model.arch, 'zimage');

  const alias = buildPreviewPayload({
    jobConfig: jobConfig({ model: { arch: 'flex1', name_or_path: 'x' } }),
    sample: { prompt: 'a cat' },
    prompt: 'a cat',
    sampleIndex: 0,
  });
  assert.equal(alias.model.arch, 'flux');
});

test('base-model preview includes the pretrained LoRA once', () => {
  const withBase = buildPreviewPayload({
    jobConfig: jobConfig(),
    sample: { prompt: 'a cat' },
    prompt: 'a cat',
    sampleIndex: 0,
    checkpointPath: null,
    includeBaseLora: true,
  });
  assert.deepEqual(withBase.model.loras, [{ path: '/models/start.safetensors', strength: 1 }]);

  const deduped = buildPreviewPayload({
    jobConfig: jobConfig(),
    sample: { prompt: 'a cat' },
    prompt: 'a cat',
    sampleIndex: 0,
    checkpointPath: '/models/start.safetensors',
    includeBaseLora: true,
  });
  assert.deepEqual(deduped.model.loras, [{ path: '/models/start.safetensors', strength: 1 }]);
});

test('sample settings fall back to the job sample config', () => {
  const payload = buildPreviewPayload({
    jobConfig: jobConfig(),
    sample: { prompt: 'a cat' },
    prompt: 'a cat',
    sampleIndex: 3,
    checkpointPath: null,
  });
  assert.equal(payload.sample.width, 1024);
  assert.equal(payload.sample.height, 768);
  assert.equal(payload.sample.negative_prompt, 'blurry');
  assert.equal(payload.sample.guidance_scale, 4);
  assert.equal(payload.sample.num_inference_steps, 30);
  assert.equal(payload.sample.sampler, 'flowmatch');
  // walk_seed is on: base seed + prompt position
  assert.equal(payload.sample.seed, 45);
});

test('per-sample settings win, including explicit seed and sigmas', () => {
  const payload = buildPreviewPayload({
    jobConfig: jobConfig(),
    sample: {
      prompt: 'a cat',
      width: 512,
      height: 512,
      seed: 7,
      neg: 'low quality',
      guidance_scale: 1,
      sample_steps: 8,
      sigmas: [1.0, 0.5],
      num_frames: 5,
      fps: 8,
      duration: 3,
      ctrl_img: '/data/control.png',
      ctrl_idx: 1,
    },
    prompt: 'a cat',
    sampleIndex: 9,
    checkpointPath: null,
  });
  assert.equal(payload.sample.width, 512);
  assert.equal(payload.sample.seed, 7);
  assert.equal(payload.sample.negative_prompt, 'low quality');
  assert.equal(payload.sample.guidance_scale, 1);
  assert.equal(payload.sample.num_inference_steps, 8);
  assert.deepEqual(payload.sample.sigmas, [1.0, 0.5]);
  assert.equal(payload.sample.num_frames, 5);
  assert.equal(payload.sample.fps, 8);
  assert.equal(payload.sample.duration, 3);
  assert.equal(payload.sample.ctrl_img, '/data/control.png');
  assert.equal(payload.sample.ctrl_idx, 1);
});

test('trigger words replace [name]/[trigger] and can be prepended AITK-style', () => {
  assert.equal(injectTrigger('a photo of [name]', 'ohwx'), 'a photo of ohwx');
  assert.equal(injectTrigger('[trigger] in [name] style', 'ohwx'), 'ohwx in ohwx style');
  assert.equal(injectTrigger('a cat', 'ohwx'), 'a cat');
  assert.equal(injectTrigger('a [name] cat', null), 'a  cat');

  assert.equal(injectTrigger('a cat', 'ohwx', { addIfNotPresent: true }), 'ohwx a cat');
  assert.equal(injectTrigger('a cat with ohwx', 'ohwx', { addIfNotPresent: true }), 'a cat with ohwx');
  assert.equal(injectTrigger('[trigger] a cat', 'ohwx', { addIfNotPresent: true }), 'ohwx a cat');
  assert.equal(applyTriggerMode('a cat', 'ohwx', 'aitk'), 'ohwx a cat');
  assert.equal(applyTriggerMode('a cat', 'ohwx', 'tokens'), 'a cat');
  assert.equal(applyTriggerMode('a cat', 'ohwx', 'off'), 'a cat');
  assert.equal(applyTriggerMode('[trigger] a cat', 'ohwx', 'off'), '[trigger] a cat');

  const payload = buildPreviewPayload({
    jobConfig: jobConfig(),
    sample: { prompt: 'a photo of [trigger]' },
    prompt: 'a photo of [trigger]',
    sampleIndex: 0,
    checkpointPath: null,
  });
  assert.equal(payload.sample.prompt, 'a photo of ohwx');

  const aitk = buildPreviewPayload({
    jobConfig: jobConfig(),
    sample: { prompt: 'a photo of a cat' },
    prompt: 'a photo of a cat',
    sampleIndex: 0,
    checkpointPath: null,
    triggerMode: 'aitk',
  });
  assert.equal(aitk.sample.prompt, 'ohwx a photo of a cat');

  const datasetTrigger = buildPreviewPayload({
    jobConfig: jobConfig(),
    sample: { prompt: 'a photo of a cat' },
    prompt: 'a photo of a cat',
    sampleIndex: 0,
    checkpointPath: null,
    triggerWord: 'dataset-token',
    triggerMode: 'aitk',
  });
  assert.equal(datasetTrigger.sample.prompt, 'dataset-token a photo of a cat');
});

test('unsupported jobs are explained instead of guessed', () => {
  const fullFineTune = jobConfig({ network: null });
  const noArch = jobConfig({ model: { name_or_path: 'x' } });
  assert.equal(previewSupport(jobConfig()).supported, true);
  assert.equal(previewSupport(fullFineTune).supported, false);
  assert.match(previewSupport(fullFineTune).reason || '', /does not train a LoRA/i);
  assert.equal(previewSupport(noArch).supported, false);
  assert.equal(previewSupport(null).supported, false);

  assert.throws(
    () =>
      buildPreviewPayload({
        jobConfig: fullFineTune,
        sample: { prompt: 'a cat' },
        prompt: 'a cat',
        sampleIndex: 0,
      }),
    /does not train a LoRA/i,
  );
});

test('adapter and embedding training add warnings without disabling preview', () => {
  const support = previewSupport(jobConfig({ adapter: { adapter_type: 't2i' }, embedding: {} }));
  assert.equal(support.supported, true);
  assert.equal(support.warnings.length, 2);
});

test('checkpoint parsing accepts step-suffixed LoRA files only', () => {
  assert.equal(parseCheckpoint('/out/job_000000500.safetensors', 'job')?.step, 500);
  assert.equal(parseCheckpoint('/out/job_LoRA_000001000.safetensors', 'job')?.step, 1000);
  assert.equal(parseCheckpoint('/out/job_000000500.safetensors', 'other'), null);
  assert.equal(parseCheckpoint('/out/optimizer.pt', 'job'), null);
  assert.equal(parseCheckpoint('/out/job_500.safetensors', 'job'), null);
  assert.equal(parseCheckpoint('/out/job_000000500.pt', 'job'), null);
  assert.match(parseCheckpoint('/out/job_LoRA_000001000.safetensors', 'job')?.label || '', /named LoRA/);
});

test('checkpoints are offered newest first', () => {
  const choices = selectCheckpoints(
    [
      '/out/job_000000250.safetensors',
      '/out/job_000001000.safetensors',
      '/out/job_000000500.safetensors',
      '/out/job_LoRA_000000500.safetensors',
      '/out/optimizer.pt',
      '/out/other_000000900.safetensors',
    ],
    'job',
  );
  assert.deepEqual(
    choices.map(choice => choice.filename),
    [
      'job_000001000.safetensors',
      'job_000000500.safetensors',
      'job_LoRA_000000500.safetensors',
      'job_000000250.safetensors',
    ],
  );
});
