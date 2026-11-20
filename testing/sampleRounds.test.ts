import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildSampleColumns,
  buildSampleRounds,
  hasSampleMedia,
  isSampleMediaFile,
  parseSampleFilename,
  sortSamplePaths,
} from '../ui/src/utils/sampleRounds.ts';

const file = (name: string) => `C:\\output\\job\\samples\\${name}`;

test('parseSampleFilename handles the double-underscore trainer format', () => {
  const parsed = parseSampleFilename(file('1763563000704__000004000_0.jpg'));
  assert.deepEqual(parsed && {
    time: parsed.time,
    step: parsed.step,
    index: parsed.index,
    ext: parsed.ext,
  }, {
    time: 1763563000704,
    step: 4000,
    index: 0,
    ext: 'jpg',
  });
});

test('parseSampleFilename handles single-underscore names and other media', () => {
  const parsed = parseSampleFilename(file('1763563000704_4000_12.webp'));
  assert.equal(parsed?.index, 12);
  const text = parseSampleFilename(file('1763563000704__000004000_2.txt'));
  assert.equal(text?.index, 2);
});

test('parseSampleFilename rejects unrecognized names instead of guessing', () => {
  assert.equal(parseSampleFilename(file('preview.jpg')), null);
  assert.equal(parseSampleFilename(file('1763563000704__000004000_0.thumb')), null);
  assert.equal(parseSampleFilename(file('1763563000704__abc_0.jpg')), null);
  assert.equal(parseSampleFilename(file('.hidden.jpg')), null);
});

test('media detection identifies samples and ignores the prompt sidecar confusion', () => {
  assert.equal(isSampleMediaFile('a_1_0.jpg'), true);
  assert.equal(isSampleMediaFile('a_1_0.txt'), true);
  assert.equal(isSampleMediaFile('.thumbs'), false);
  assert.equal(hasSampleMedia(['.rounds', '.thumbs']), false);
  assert.equal(hasSampleMedia(['.rounds', 'a_1_0.png']), true);
});

test('rounds sort numerically, so _10 comes after _2', () => {
  const files = ['1700__000000100_10.jpg', '1700__000000100_2.jpg', '1700__000000100_1.jpg'].map(file);
  const rounds = buildSampleRounds({ files, currentSamples: Array.from({ length: 11 }, (_, i) => ({ prompt: `p${i}` })) });
  assert.equal(rounds.length, 1);
  assert.deepEqual(rounds[0].slots.map(slot => slot.index), [1, 2, 10]);
});

test('sortSamplePaths orders numerically and keeps unknown names last', () => {
  const paths = [file('1700__000000200_0.jpg'), file('1700__000000100_10.jpg'), file('1700__000000100_2.jpg'), file('zzz.jpg')];
  assert.deepEqual(sortSamplePaths(paths), [
    file('1700__000000100_2.jpg'),
    file('1700__000000100_10.jpg'),
    file('1700__000000200_0.jpg'),
    file('zzz.jpg'),
  ]);
});

test('a step change starts a new round', () => {
  const files = ['1700__000000100_0.jpg', '1700__000000100_1.jpg', '1800__000000200_0.jpg', '1800__000000200_1.jpg'].map(file);
  const rounds = buildSampleRounds({ files });
  assert.equal(rounds.length, 2);
  assert.deepEqual(rounds.map(round => round.step), [100, 200]);
  assert.equal(rounds[0].id, '1700_100');
});

test('an index reset at the same step starts a new round', () => {
  const files = ['1700__000000100_0.jpg', '1700__000000100_1.jpg', '1800__000000100_0.jpg', '1800__000000100_1.jpg'].map(file);
  const rounds = buildSampleRounds({ files });
  assert.equal(rounds.length, 2);
  assert.deepEqual(rounds.map(round => round.slots.length), [2, 2]);
});

test('alignment follows legacy_order, not the current column position', () => {
  const files = [file('1700__000000100_0.jpg'), file('1700__000000100_1.jpg')];
  const currentSamples = [
    { id: 'smp_aaaaaaaa', prompt: 'current first' },
    { id: 'smp_bbbbbbbb', prompt: 'current second' },
  ];
  // the images at index 0/1 were made before the user reordered the prompts
  const rounds = buildSampleRounds({
    files,
    currentSamples,
    legacyOrder: ['smp_bbbbbbbb', 'smp_aaaaaaaa'],
  });
  assert.deepEqual(rounds[0].slots.map(slot => slot.key), ['smp_bbbbbbbb', 'smp_aaaaaaaa']);
  assert.equal(rounds[0].slots[0].sample?.prompt, 'current second');
  assert.equal(rounds[0].slots[1].sample?.prompt, 'current first');
});

test('a removed prompt keeps its historical slot as an orphan column', () => {
  const files = [file('1700__000000100_0.jpg'), file('1700__000000100_1.jpg')];
  const currentSamples = [{ id: 'smp_aaaaaaaa', prompt: 'still here' }];
  const rounds = buildSampleRounds({
    files,
    currentSamples,
    legacyOrder: ['smp_aaaaaaaa', 'smp_deadbeef'],
  });
  const columns = buildSampleColumns(rounds, currentSamples);
  assert.deepEqual(columns.map(column => column.key), ['smp_aaaaaaaa', 'smp_deadbeef']);
  assert.equal(rounds[0].slots[1].sample, null);
});

test('a resolver (manifest/archive) overrides prompt and ID', () => {
  const files = [file('1700__000000100_0.jpg')];
  const rounds = buildSampleRounds({
    files,
    currentSamples: [{ id: 'smp_new', prompt: 'edited after the fact' }],
    resolve: () => ({
      id: 'smp_old',
      sample: { id: 'smp_old', prompt: 'what was actually used' },
    }),
  });
  assert.equal(rounds[0].slots[0].key, 'smp_old');
  assert.equal(rounds[0].slots[0].sample?.prompt, 'what was actually used');
});

test('no IDs at all still aligns by position and does not crash', () => {
  const files = [file('1700__000000100_0.jpg'), file('1700__000000100_1.jpg')];
  const rounds = buildSampleRounds({
    files,
    currentSamples: [{ prompt: 'a' }, { prompt: 'b' }],
  });
  assert.deepEqual(rounds[0].slots.map(slot => slot.key), ['legacy:0', 'legacy:1']);
  assert.deepEqual(rounds[0].slots.map(slot => slot.sample?.prompt), ['a', 'b']);
});

test('unrecognized files become single-slot rounds instead of breaking the grid', () => {
  const files = [file('weird-name.jpg'), file('1700__000000100_0.jpg')];
  const rounds = buildSampleRounds({ files, currentSamples: [{ prompt: 'a' }] });
  assert.equal(rounds.length, 2);
  assert.equal(rounds[0].step, 100);
  assert.equal(rounds[1].step, null);
  assert.equal(rounds[1].slots[0].filename, 'weird-name.jpg');
});

test('columns list current prompts first, then orphans in first-seen order', () => {
  const rounds = buildSampleRounds({
    files: [file('1700__000000100_0.jpg'), file('1700__000000100_1.jpg'), file('1700__000000100_2.jpg')],
    currentSamples: [{ id: 'smp_bbbbbbbb', prompt: 'b' }],
    legacyOrder: ['smp_aaaaaaaa', 'smp_bbbbbbbb', 'smp_cccccccc'],
  });
  const columns = buildSampleColumns(rounds, [{ id: 'smp_bbbbbbbb', prompt: 'b' }]);
  assert.deepEqual(columns.map(column => column.key), ['smp_bbbbbbbb', 'smp_aaaaaaaa', 'smp_cccccccc']);
});

test('adding a prompt creates a column that older rounds leave blank', () => {
  const files = [
    file('1700__000000100_0.jpg'),
    file('1800__000000200_0.jpg'),
    file('1800__000000200_1.jpg'),
  ];
  const currentSamples = [
    { id: 'smp_aaaaaaaa', prompt: 'first' },
    { id: 'smp_bbbbbbbb', prompt: 'added later' },
  ];
  const rounds = buildSampleRounds({ files, currentSamples });
  assert.deepEqual(rounds.map(round => round.slots.map(slot => slot.key)), [
    ['smp_aaaaaaaa'],
    ['smp_aaaaaaaa', 'smp_bbbbbbbb'],
  ]);
  // the grid paints the missing first-round cell from the column list
  assert.deepEqual(buildSampleColumns(rounds, currentSamples).map(column => column.key), [
    'smp_aaaaaaaa',
    'smp_bbbbbbbb',
  ]);
});

test('hidden folders and manifest JSON are never treated as samples', () => {
  assert.equal(isSampleMediaFile('.rounds'), false);
  assert.equal(isSampleMediaFile('1763563000704_4000.json'), false);
  assert.equal(isSampleMediaFile('.tmp'), false);
  assert.equal(hasSampleMedia(['.rounds', '.thumbs', '.tmp']), false);
});
