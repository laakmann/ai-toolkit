import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildManifestIndex,
  manifestEntryToSample,
  pickArchive,
  resolveHistoricalSample,
  sortArchives,
} from '../ui/src/utils/sampleHistory.ts';

test('manifest entries become sample descriptors', () => {
  const sample = manifestEntryToSample({
    id: 'smp_aaaaaaaa',
    prompt: 'a cat',
    width: 1024,
    height: 768,
    seed: 7,
    negative_prompt: 'blurry',
    guidance_scale: 4,
    num_inference_steps: 30,
    network_multiplier: 0.8,
  });
  assert.equal(sample.id, 'smp_aaaaaaaa');
  assert.equal(sample.prompt, 'a cat');
  assert.equal(sample.neg, 'blurry');
  assert.equal(sample.sample_steps, 30);
  assert.equal(sample.width, 1024);
  assert.equal(sample.seed, 7);
  assert.equal(sample.network_multiplier, 0.8);
});

test('the manifest index keys by basename and lets the newest manifest win', () => {
  const index = buildManifestIndex([
    {
      created_at: '2026-01-01T00:00:00Z',
      step: 100,
      samples: [{ file: 'C:\\out\\job\\samples\\1700__000000100_0.jpg', id: 'smp_old', prompt: 'old' }],
    },
    {
      created_at: '2026-01-02T00:00:00Z',
      step: 200,
      samples: [{ file: '1700__000000100_0.jpg', id: 'smp_new', prompt: 'new' }],
    },
    // a manifest with no file must not create an entry
    { created_at: '2026-01-03T00:00:00Z', samples: [{ prompt: 'orphan' }] },
  ]);
  const resolved = index.get('1700__000000100_0.jpg');
  assert.equal(resolved?.id, 'smp_new');
  assert.equal(resolved?.sample.prompt, 'new');
  assert.equal(index.size, 1);
});

test('archives are sorted by start step and picked by the image step', () => {
  const archives = sortArchives([
    { startStep: 2000, samples: [{ prompt: 'third' }] },
    { startStep: 0, samples: [{ prompt: 'first' }] },
    { startStep: 1000, samples: [{ prompt: 'second' }] },
  ]);
  assert.deepEqual(
    archives.map(archive => archive.samples[0].prompt),
    ['first', 'second', 'third'],
  );
  assert.equal(pickArchive(archives, 0)?.samples[0].prompt, 'first');
  assert.equal(pickArchive(archives, 1500)?.samples[0].prompt, 'second');
  assert.equal(pickArchive(archives, 9999)?.samples[0].prompt, 'third');
});

test('an image older than every archive falls back to the earliest archive', () => {
  const archives = sortArchives([{ startStep: 2000, samples: [{ prompt: 'resumed' }] }]);
  assert.equal(pickArchive(archives, 500)?.samples[0].prompt, 'resumed');
  assert.equal(pickArchive([], 500), null);
});

test('resolution order is manifest, then archive, then nothing', () => {
  const manifestByFile = new Map([
    ['1700__000000100_0.jpg', { id: 'smp_manifest', sample: { prompt: 'manifest prompt' } }],
  ]);
  const archives = [
    { startStep: 0, samples: [{ prompt: 'archive 0' }, { id: 'smp_archive', prompt: 'archive 1' }] },
  ];
  const index = { manifestByFile, archives };

  assert.equal(resolveHistoricalSample(index, '1700__000000100_0.jpg', 100, 0)?.sample.prompt, 'manifest prompt');

  const fromArchive = resolveHistoricalSample(index, '1700__000000100_1.jpg', 100, 1);
  assert.equal(fromArchive?.id, 'smp_archive');
  assert.equal(fromArchive?.sample.prompt, 'archive 1');

  // past the end of the archive's prompt list: let the caller use legacy/current
  assert.equal(resolveHistoricalSample(index, '1700__000000100_5.jpg', 100, 5), null);
  assert.equal(resolveHistoricalSample({ manifestByFile: new Map(), archives: [] }, 'a_b_c.jpg', 0, 0), null);
});
