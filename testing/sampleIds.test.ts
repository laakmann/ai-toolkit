import test from 'node:test';
import assert from 'node:assert/strict';
import {
  ensureLegacyOrder,
  ensureSampleIds,
  findDuplicateSampleIds,
  hasSampleId,
  newSampleId,
  repairDuplicateSampleIds,
} from '../ui/src/utils/sampleIds.ts';

test('newSampleId has the documented shape', () => {
  const id = newSampleId();
  assert.match(id, /^smp_[0-9a-f]{8}$/);
});

test('newSampleId avoids IDs already in use', () => {
  const taken = new Set<string>();
  for (let i = 0; i < 200; i++) {
    const id = newSampleId(taken);
    assert.equal(taken.has(id), false);
    taken.add(id);
  }
});

test('hasSampleId accepts any non-empty string and rejects blanks', () => {
  assert.equal(hasSampleId('smp_0123abcd'), true);
  assert.equal(hasSampleId('legacy-id'), true);
  assert.equal(hasSampleId(''), false);
  assert.equal(hasSampleId('   '), false);
  assert.equal(hasSampleId(null), false);
  assert.equal(hasSampleId(7), false);
});

test('ensureSampleIds assigns only missing IDs and keeps existing ones', () => {
  const samples = [{ id: 'smp_aaaaaaaa', prompt: 'a' }, { prompt: 'b' }, { id: '', prompt: 'c' }];
  assert.equal(ensureSampleIds(samples), true);
  assert.equal(samples[0].id, 'smp_aaaaaaaa');
  assert.match(samples[1].id, /^smp_[0-9a-f]{8}$/);
  assert.match(samples[2].id, /^smp_[0-9a-f]{8}$/);

  const before = samples.map(sample => sample.id);
  assert.equal(ensureSampleIds(samples), false);
  assert.deepEqual(
    samples.map(sample => sample.id),
    before,
  );
});

test('ensureSampleIds never assigns the same ID twice', () => {
  const samples = Array.from({ length: 50 }, (_, i) => ({ prompt: `p${i}` }));
  ensureSampleIds(samples);
  assert.equal(new Set(samples.map(sample => sample.id)).size, samples.length);
});

test('findDuplicateSampleIds reports duplicates once, in first-seen order', () => {
  const samples = [{ id: 'a' }, { id: 'b' }, { id: 'a' }, { id: 'b' }, { id: 'a' }];
  assert.deepEqual(findDuplicateSampleIds(samples), ['a', 'b']);
  assert.deepEqual(findDuplicateSampleIds([{ id: 'a' }, { id: 'b' }]), []);
});

test('repairDuplicateSampleIds keeps the first and re-IDs the rest', () => {
  const samples = [{ id: 'a' }, { id: 'a' }, { id: 'b' }];
  assert.equal(repairDuplicateSampleIds(samples), true);
  assert.equal(samples[0].id, 'a');
  assert.notEqual(samples[1].id, 'a');
  assert.equal(samples[2].id, 'b');
  assert.deepEqual(findDuplicateSampleIds(samples), []);
});

test('ensureLegacyOrder is written once, only when files already exist', () => {
  const withoutFiles = { samples: [{ id: 'a' }, { id: 'b' }] } as Record<string, unknown>;
  assert.equal(ensureLegacyOrder(withoutFiles, false), false);
  assert.equal('legacy_order' in withoutFiles, false);

  assert.equal(ensureLegacyOrder(withoutFiles, true), true);
  assert.deepEqual(withoutFiles.legacy_order, ['a', 'b']);

  // a later reorder must not rewrite the historical map
  withoutFiles.samples = [{ id: 'b' }, { id: 'a' }];
  assert.equal(ensureLegacyOrder(withoutFiles, true), false);
  assert.deepEqual(withoutFiles.legacy_order, ['a', 'b']);
});

test('ensureLegacyOrder requires IDs on the samples', () => {
  const config = { samples: [{ prompt: 'no id' }] } as Record<string, unknown>;
  assert.equal(ensureLegacyOrder(config, true), false);
  assert.equal('legacy_order' in config, false);
});
