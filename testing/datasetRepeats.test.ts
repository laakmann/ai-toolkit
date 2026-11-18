import test from 'node:test';
import assert from 'node:assert/strict';
import {
  datasetMix,
  effectiveRepeats,
  effectiveSampleCount,
  formatRepeats,
  repeatValues,
  resolutionList,
  sortedResolutionRepeats,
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

test('sortedResolutionRepeats pairs by resolution, not by click order', () => {
  // resolutions are appended as boxes are ticked, so a stored list can be in
  // any order; the display must not be
  assert.deepEqual(sortedResolutionRepeats([1024, 512], [1, 4]), [
    { resolution: 512, repeats: 4 },
    { resolution: 1024, repeats: 1 },
  ]);
  assert.deepEqual(sortedResolutionRepeats(1024, 2), [{ resolution: 1024, repeats: 2 }]);
  // a scalar applies to every resolution, whatever the order
  assert.deepEqual(sortedResolutionRepeats([768, 512], 2), [
    { resolution: 512, repeats: 2 },
    { resolution: 768, repeats: 2 },
  ]);
  // formatRepeats follows the same order
  assert.equal(formatRepeats([1024, 512], [1, 4]), '512×4 / 1024×1');
});

test('effectiveRepeats counts the per-resolution copies', () => {
  assert.equal(effectiveRepeats(1024, 1), 1);
  assert.equal(effectiveRepeats([512, 768, 1024], 1), 3);
  assert.equal(effectiveRepeats([512, 768, 1024], [4, 2, 1]), 7);
  assert.equal(effectiveRepeats([512, 768], 0.5), 1);
});

const mixOf = (rows: Parameters<typeof datasetMix>[0]) => datasetMix(rows);
const share = (rows: Parameters<typeof datasetMix>[0], index: number) => mixOf(rows)[index]?.share;
const over = (rows: Parameters<typeof datasetMix>[0], index: number) =>
  mixOf(rows)[index]?.overRepresentation;

test('datasetMix normalizes equal repeats to 1.00x', () => {
  // the point of over-representation: "everything has 4 repeats" is not 4x,
  // it is the baseline, even though the raw counts quadruple
  const rows = [
    { items: 100, resolution: 1024, numRepeats: 4 },
    { items: 300, resolution: 1024, numRepeats: 4 },
  ];
  assert.equal(over(rows, 0), 1);
  assert.equal(over(rows, 1), 1);
  assert.equal(share(rows, 0), 0.25);
  assert.equal(share(rows, 1), 0.75);
});

test('datasetMix includes resolution duplication in over-representation', () => {
  // 100 items at 3 resolutions contributes 3x its raw image count; the single
  // resolution dataset contributes 1x. Relative to the job average of 5/3
  // repeats that is 1.8x over- and 0.6x under-represented.
  const rows = [
    { items: 100, resolution: [512, 768, 1024], numRepeats: 1 },
    { items: 200, resolution: 1024, numRepeats: 1 },
  ];
  assert.equal(over(rows, 0), 3 / (500 / 300));
  assert.equal(over(rows, 1), 1 / (500 / 300));
  // 300 effective for the first, 200 for the second
  assert.equal(share(rows, 0), 300 / 500);
  assert.equal(share(rows, 1), 200 / 500);
  assert.deepEqual(mixOf(rows)[0], {
    items: 100,
    effective: 300,
    effectiveRepeats: 3,
    share: 300 / 500,
    overRepresentation: 3 / (500 / 300),
  });
});

test('datasetMix shares sum to one per resolution count', () => {
  const rows = [
    { items: 160, resolution: [512, 768, 1024], numRepeats: [4, 2, 1] },
    { items: 40, resolution: 1024, numRepeats: 0.25 },
    { items: 900, resolution: 512, numRepeats: 1 },
  ];
  const total = mixOf(rows).reduce((sum, entry) => sum + (entry?.share ?? 0), 0);
  assert.ok(Math.abs(total - 1) < 1e-12);
});

test('datasetMix keeps the regularization stream separate', () => {
  // reg batches come from their own loader on alternating steps, so a reg
  // dataset's share is within that loader, not against the main datasets
  const rows = [
    { items: 100, resolution: 1024, numRepeats: 1 },
    { items: 100, resolution: 1024, numRepeats: 3 },
    { items: 10, resolution: 1024, numRepeats: 1, isReg: true },
    { items: 30, resolution: 1024, numRepeats: 1, isReg: true },
  ];
  assert.equal(share(rows, 0), 100 / 400);
  assert.equal(share(rows, 1), 300 / 400);
  assert.equal(share(rows, 2), 0.25);
  assert.equal(share(rows, 3), 0.75);
  // over-representation is also normalized within the stream
  assert.equal(over(rows, 2), 1);
  assert.equal(over(rows, 3), 1);
});

test('datasetMix returns null without a usable item count', () => {
  const rows = [
    { items: null, resolution: 1024, numRepeats: 1 },
    { items: 0, resolution: 1024, numRepeats: 1 },
    { items: 50, resolution: 1024, numRepeats: 1 },
    { items: Number.NaN, resolution: [1024], numRepeats: [1] },
  ];
  const mix = mixOf(rows);
  assert.equal(mix[0], null);
  assert.equal(mix[1], null);
  assert.ok(mix[2]);
  assert.equal(mix[3], null);
  // the known dataset still owns the whole stream
  assert.equal(mix[2]?.share, 1);
});

test('datasetMix matches effectiveSampleCount', () => {
  const resolution = [512, 768, 1024];
  const numRepeats = [4, 2, 1];
  const mix = mixOf([{ items: 160, resolution, numRepeats }]);
  assert.equal(mix[0]?.effective, effectiveSampleCount(160, resolution, numRepeats));
});

