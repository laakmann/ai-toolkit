import test from 'node:test';
import assert from 'node:assert/strict';
import { emaWindow, recommendedDecay } from '../ui/src/utils/emaWindow.ts';

const close = (actual: number | null, expected: number, tolerance = 1e-9) => {
  assert.ok(actual !== null, 'expected a number');
  assert.ok(Math.abs(actual - expected) < tolerance, `${actual} != ${expected}`);
};

test('window, lag and noise follow the closed forms', () => {
  const info = emaWindow({ decay: 0.99, steps: 10000, batchSize: 1, gradientAccumulation: 1 });
  close(info.windowSteps, 100);
  close(info.lagSteps, 99);
  close(info.noiseVarianceFactor, 0.01 / 1.99);
  close(info.runShare, 0.01);
  assert.deepEqual(info.warnings, []);
});

test('images in a window scale with batch and accumulation', () => {
  const info = emaWindow({ decay: 0.99, batchSize: 2, gradientAccumulation: 6 });
  close(info.imagesInWindow, 100 * 2 * 6);
});

test('epochs use draws per epoch, and reg alternation doubles the steps', () => {
  const withoutReg = emaWindow({
    decay: 0.99,
    batchSize: 2,
    gradientAccumulation: 6,
    drawsPerEpoch: 40000,
  });
  close(withoutReg.stepsPerEpoch, 40000 / 12);
  close(withoutReg.epochShare, 100 / (40000 / 12));

  const withReg = emaWindow({
    decay: 0.99,
    batchSize: 2,
    gradientAccumulation: 6,
    drawsPerEpoch: 40000,
    hasReg: true,
  });
  close(withReg.stepsPerEpoch, (40000 / 12) * 2);
  close(withReg.epochShare, 100 / ((40000 / 12) * 2));
});

test('a window past 2% of the run is flagged', () => {
  const info = emaWindow({ decay: 0.99, steps: 1000 });
  close(info.runShare, 0.1);
  assert.ok(info.warnings.includes('too-long'));
});

test('a window under ten steps is flagged as too short', () => {
  const info = emaWindow({ decay: 0.8, steps: 10000 });
  close(info.windowSteps, 5);
  assert.ok(info.warnings.includes('too-short'));
  // ten steps is the boundary and is allowed
  const boundary = emaWindow({ decay: 0.9, steps: 10000 });
  assert.ok(!boundary.warnings.includes('too-short'));
});

test('decay outside (0, 1) yields no window and one warning', () => {
  for (const decay of [0, 1, -0.5, 1.5, Number.NaN]) {
    const info = emaWindow({ decay, steps: 10000 });
    assert.equal(info.windowSteps, null, String(decay));
    assert.deepEqual(info.warnings, ['invalid-decay'], String(decay));
  }
});

test('unknown totals leave the run and epoch shares null', () => {
  const info = emaWindow({ decay: 0.99, batchSize: 1, gradientAccumulation: 1 });
  assert.equal(info.runShare, null);
  assert.equal(info.stepsPerEpoch, null);
  assert.equal(info.epochShare, null);
  assert.equal(info.recommendedDecay, null);
  assert.deepEqual(info.warnings, []);
});

test('an unscanned dataset leaves the epoch figures off but the rest intact', () => {
  const info = emaWindow({ decay: 0.99, steps: 10000, batchSize: 2, gradientAccumulation: 6 });
  close(info.runShare, 0.01);
  close(info.imagesInWindow, 1200);
  assert.equal(info.epochShare, null);
  close(info.recommendedDecay, 0.99);
});

test('recommended decay targets 1% of the run at three decimals', () => {
  assert.equal(recommendedDecay(10000), 0.99);
  assert.equal(recommendedDecay(5000), 0.98);
  assert.equal(recommendedDecay(1000), 0.9);
  assert.equal(recommendedDecay(100000), 0.999);
  assert.equal(recommendedDecay(40000), 0.998);
  // too short to contain a 1% window
  assert.equal(recommendedDecay(50), null);
  assert.equal(recommendedDecay(0), null);
});

test('the recommended decay round-trips through the window', () => {
  for (const steps of [2000, 10000, 25000, 60000]) {
    const decay = recommendedDecay(steps);
    assert.ok(decay !== null);
    const info = emaWindow({ decay, steps });
    assert.ok(info.warnings.length === 0, `${steps}: ${info.warnings.join(',')}`);
    // rounded to a friendly value, so allow one rounding step of drift
    close(info.runShare, 0.01, 0.002);
  }
});
