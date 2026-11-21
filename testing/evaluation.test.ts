import test from 'node:test';
import assert from 'node:assert/strict';
import {
  aspectDrift,
  aspectLabel,
  canonicalPrompt,
  exactSizeForTarget,
  expandBatch,
  fitWithin,
  loraDisplayLabel,
  promptsMatch,
  sizeForAspect,
  sizeMultipleForArch,
} from '../ui/src/helpers/evaluation.ts';
import { captionPreview, flattenCaptionText } from '../ui/src/helpers/captionText.ts';

test('aspect labels reduce common ratios and fall back to a decimal', () => {
  assert.equal(aspectLabel(1536, 1024), '3:2');
  assert.equal(aspectLabel(1520, 1008), '3:2');
  assert.equal(aspectLabel(1920, 1080), '16:9');
  assert.equal(aspectLabel(1024, 1024), '1:1');
  assert.equal(aspectLabel(1000, 333), '3:1');
  assert.equal(aspectLabel(1000, 707), '1.41:1');
  assert.equal(aspectLabel(null, 1024), '—');
  assert.ok(aspectDrift(1536, 1024, 1520, 1008) < 0.01);
});

test('fitWithin keeps the aspect ratio inside the available pane', () => {
  // Landscape into a landscape pane: width-bound.
  assert.deepEqual(fitWithin(800, 600, 3 / 2), { width: 800, height: 533 });
  // Landscape into a tall pane: height-bound.
  assert.deepEqual(fitWithin(400, 600, 3 / 2), { width: 400, height: 266 });
  // Portrait into a landscape pane: height-bound and never overflows.
  assert.deepEqual(fitWithin(800, 600, 2 / 3), { width: 400, height: 600 });
  // Exact fit.
  assert.deepEqual(fitWithin(900, 600, 3 / 2), { width: 900, height: 600 });
  // Missing or invalid values collapse to zero so callers can hold the frame.
  assert.deepEqual(fitWithin(0, 600, 3 / 2), { width: 0, height: 0 });
  assert.deepEqual(fitWithin(800, 600, null), { width: 600, height: 600 });
  assert.ok(fitWithin(300.7, 200.9, 1.5).width <= 300.7);
});

test('sizeForAspect keeps the ratio near one megapixel and the model multiple', () => {
  const wide = sizeForAspect(1536, 1024);
  assert.equal(wide.width % 16, 0);
  assert.equal(wide.height % 16, 0);
  assert.ok(Math.abs(wide.width / wide.height - 1.5) < 0.02);
  assert.ok(Math.abs(wide.width * wide.height - 1024 * 1024) < 120_000);

  const tall = sizeForAspect(1024, 1536);
  assert.ok(tall.height > tall.width);
  assert.equal(tall.width % 16, 0);
  assert.equal(tall.height % 16, 0);

  assert.deepEqual(sizeForAspect(0, 0), { width: 1024, height: 1024 });
});

test('sizeForAspect honours the requested megapixels and model multiple', () => {
  const twoMp = sizeForAspect(1536, 1024, { area: 2_000_000 });
  assert.equal(twoMp.width % 16, 0);
  assert.equal(twoMp.height % 16, 0);
  assert.ok(Math.abs(twoMp.width / twoMp.height - 1.5) < 0.01);
  assert.ok(Math.abs(twoMp.width * twoMp.height - 2_000_000) < 180_000);

  const multiple32 = sizeForAspect(1536, 1024, { area: 1_000_000, multiple: 32 });
  assert.equal(multiple32.width % 32, 0);
  assert.equal(multiple32.height % 32, 0);
  assert.ok(aspectDrift(1536, 1024, multiple32.width, multiple32.height) < 0.01);

  assert.equal(sizeMultipleForArch('ideogram4'), 16);
  assert.equal(sizeMultipleForArch('chroma'), 32);
  assert.equal(sizeMultipleForArch('chroma:radiance'), 32);
  assert.equal(sizeMultipleForArch('unknown-model'), 16);
});

test('exact size rounds down to the model divisibility', () => {
  assert.deepEqual(exactSizeForTarget(1535, 1023, 16), { width: 1520, height: 1008 });
  assert.deepEqual(exactSizeForTarget(7, 3, 16), { width: 16, height: 16 });
});

test('canonical prompts ignore JSON key order and pretty printing', () => {
  const compact = '{"b":2,"a":{"d":4,"c":3}}';
  const pretty = `{
    "a": {
      "c": 3,
      "d": 4
    },
    "b": 2
  }`;
  assert.equal(canonicalPrompt(compact), canonicalPrompt(pretty));
  assert.equal(promptsMatch(compact, pretty), true);
  assert.equal(promptsMatch('a cat', 'a   cat'), true);
  assert.equal(promptsMatch('a cat', 'a dog'), false);
});

test('batch expansion is image-major', () => {
  const images = [
    { path: '/a.png', prompt: 'a' },
    { path: '/b.png', prompt: 'b' },
  ];
  const checkpoints = [
    { path: '/s500.safetensors', step: 500, label: 'Step 500' },
    { path: '/s1000.safetensors', step: 1000, label: 'Step 1,000' },
  ];
  const items = expandBatch(images, checkpoints);
  assert.equal(items.length, 4);
  assert.equal(items[0].image.path, '/a.png');
  assert.equal(items[0].checkpoint.step, 500);
  assert.equal(items[1].checkpoint.step, 1000);
  assert.equal(items[2].image.path, '/b.png');
});

test('checkpoint labels drop the filename and keep the step', () => {
  assert.equal(
    loraDisplayLabel('/output/lora-development/lora-development_000004000.safetensors'),
    'lora-development · Step 4,000',
  );
  assert.equal(
    loraDisplayLabel('/output/lora-development/lora-development_000001000_LoRA.safetensors'),
    'lora-development · Step 1,000 (named LoRA)',
  );
  assert.equal(loraDisplayLabel('/models/loras/style.safetensors', 'style'), 'style');
});

test('caption flattening exposes structured descriptions without bbox numbers', () => {
  const caption = JSON.stringify({
    high_level_description: 'A woman at a cafe',
    style_description: { medium: 'photograph', lighting: 'soft window light' },
    compositional_deconstruction: {
      elements: [
        { type: 'obj', bbox: [10, 20, 300, 400], desc: 'woman in a grey sweater' },
        { type: 'text', bbox: [700, 100, 760, 900], text: 'OPEN' },
      ],
    },
  });
  const flat = flattenCaptionText(caption);
  assert.match(flat, /A woman at a cafe/);
  assert.match(flat, /soft window light/);
  assert.match(flat, /woman in a grey sweater/);
  assert.match(flat, /OPEN/);
  assert.doesNotMatch(flat, /\b300\b/);
  assert.ok(captionPreview(caption).length <= 220);
});
