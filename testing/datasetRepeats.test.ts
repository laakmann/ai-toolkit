import test from 'node:test';
import assert from 'node:assert/strict';
import {
  effectiveSampleCount,
  formatRepeats,
  repeatValues,
  resolutionList,
} from '../ui/src/utils/datasetRepeats.ts';

test('resolutionList normalizes the forms the trainer accepts', () => {
  assert.deepEqual(resolutionList([512, 768, 1024]), [512, 768, 1024]);
  assert.deepEqual(resolutionList(1024), [1024]);
  assert.deepEqual(resolutionList(undefined), [512]);
  assert.deepEqual(resolutionList([512, '768', null]), [512]);
});

test('repeatValues expands a scalar across every resolution', () => {
  assert.deepEqual(repeatValues(2, 3), [2, 2, 2]);
  assert.deepEqual(repeatValues(0.5, 2), [0.5, 0.5]);
});

test('repeatValues keeps list entries positional and pads invalid ones', () => {
  assert.deepEqual(repeatValues([4, 2, 1], 3), [4, 2, 1]);
  assert.deepEqual(repeatValues([4], 3), [4, 1, 1]);
  assert.deepEqual(repeatValues([4, 0, -1], 3), [4, 1, 1]);
});

test('effectiveSampleCount adds each resolution dataset contribution', () => {
  // 160 images, one dataset per resolution: 160*4 + 160*2 + 160*1
  assert.equal(effectiveSampleCount(160, [512, 768, 1024], [4, 2, 1]), 1120);
  assert.equal(effectiveSampleCount(160, [512, 768, 1024], 2), 960);
  assert.equal(effectiveSampleCount(160, 1024, 2), 320);
  assert.equal(effectiveSampleCount(160, [512, 768], [1]), 320);
  assert.equal(effectiveSampleCount(Number.NaN, [512], 1), null);
});

test('formatRepeats pairs lists with resolutions', () => {
  assert.equal(formatRepeats([512, 768, 1024], [4, 2, 1]), '512×4 / 768×2 / 1024×1');
  assert.equal(formatRepeats([512, 768], [1, 2, 3]), '1/2/3 reps');
  assert.equal(formatRepeats([512, 768], 2), '2 reps');
  assert.equal(formatRepeats([512], undefined), null);
});
