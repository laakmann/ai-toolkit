import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_MA_WINDOW,
  MA_WINDOW_MAX,
  MA_WINDOW_MIN,
  axisGroupForKey,
  clampMaWindow,
  effectiveMaWindow,
  followTailRange,
  formatLossKeyLabel,
  formatLossSeriesLabel,
  groupLossKeys,
  isAuxiliarySeriesKey,
  maWindowToSlider,
  metricDash,
  observationKnots,
  parseLossKey,
  parseSliderKey,
  selectionEndsAtTail,
  seriesColor,
  seriesIdentityKey,
  shouldShowObservationKnots,
  sliderToMaWindow,
  trailingMovingStatsWithNulls,
  trendDash,
  withAlpha,
} from '../ui/src/utils/lossGraph.ts';

test('dataset keys show the dataset name and number, not the path or loss suffix', () => {
  assert.equal(formatLossKeyLabel('loss_by_dataset/d1/my-data/root/effective'), '#1 my-data');
  assert.equal(formatLossKeyLabel('loss_by_dataset/d1/my-data/root/raw'), '#1 my-data (raw)');
  assert.equal(formatLossKeyLabel('loss_by_dataset/d2/my-data/train/effective'), '#2 my-data / train');
  assert.equal(
    formatLossKeyLabel('loss_by_dataset/d3/my-data/reg_consistency_effective'),
    '#3 my-data (reg consistency)',
  );
  assert.equal(formatLossKeyLabel('loss/loss'), 'loss');
  assert.equal(formatLossKeyLabel('val/loss'), 'val loss');
});

test('parseLossKey exposes dataset identity', () => {
  const info = parseLossKey('loss_by_dataset/d4/my-data/train/raw');
  assert.equal(info.kind, 'dataset');
  assert.equal(info.datasetSeq, 4);
  assert.equal(info.datasetLabel, 'my-data');
  assert.equal(info.subdir, 'train');
  assert.equal(info.metric, 'raw');
});

test('series labels distinguish metric and rendered variant', () => {
  assert.equal(formatLossSeriesLabel('loss_by_dataset/d1/my-data/root/effective', 'ema'), '#1 my-data');
  assert.equal(formatLossSeriesLabel('loss_by_dataset/d1/my-data/root/effective', 'ma'), '#1 my-data (MA)');
  assert.equal(formatLossSeriesLabel('loss_by_dataset/d1/my-data/root/effective', 'trend'), '#1 my-data (trend)');
  assert.equal(
    formatLossSeriesLabel('loss_by_dataset/d1/my-data/root/raw', 'points'),
    '#1 my-data (raw, points)',
  );
  assert.equal(formatLossSeriesLabel('loss/loss', 'trend'), 'loss (trend)');
  // Non-dataset keys need the variant too, or the trend overlay in EMA mode
  // shows up under the same legend label as the smoothed line.
  assert.equal(formatLossSeriesLabel('learning_rate', 'trend'), 'lr (trend)');
  assert.equal(
    formatLossSeriesLabel('slider/corr_left/eyebrows', 'ma'),
    'eyebrows (corr_left) (MA)',
  );
});

test('dataset variants share one colour identity', () => {
  const effective = 'loss_by_dataset/d1/my-data/root/effective';
  const raw = 'loss_by_dataset/d1/my-data/root/raw';
  assert.equal(seriesIdentityKey(effective), seriesIdentityKey(raw));
  assert.notEqual(seriesIdentityKey(effective), seriesIdentityKey('loss_by_dataset/d2/my-data/root/effective'));
});

test('ma window clamping and slider mapping', () => {
  assert.equal(clampMaWindow(0), MA_WINDOW_MIN);
  assert.equal(clampMaWindow(-10), MA_WINDOW_MIN);
  assert.equal(clampMaWindow(99999), MA_WINDOW_MAX);
  assert.equal(clampMaWindow(Number.NaN), DEFAULT_MA_WINDOW);

  for (const value of [2, 5, 25, 200, 1000, 2000]) {
    const roundTrip = sliderToMaWindow(maWindowToSlider(value));
    assert.ok(
      Math.abs(roundTrip - value) <= Math.max(2, value * 0.01),
      `expected ${value}, got ${roundTrip}`,
    );
  }
});

test('moving average waits for a full window before plotting', () => {
  const stats = trailingMovingStatsWithNulls([1, 2, 3, 4, 5], 3);
  assert.deepEqual(stats.mean, [null, null, 2, 3, 4]);
  assert.equal(stats.lower[0], null);
  assert.equal(stats.lower[1], null);
  for (let i = 2; i < stats.mean.length; i++) {
    assert.ok((stats.lower[i] as number) <= (stats.mean[i] as number));
    assert.ok((stats.upper[i] as number) >= (stats.mean[i] as number));
  }
});

test('a window wider than the run shrinks to half the run', () => {
  assert.equal(effectiveMaWindow(2000, 3), 2);
  assert.equal(effectiveMaWindow(2000, 10), 5);
  assert.equal(effectiveMaWindow(25, 100), 25);

  const stats = trailingMovingStatsWithNulls([2, 4, 6], 2000);
  assert.deepEqual(stats.mean, [null, 3, 5]);
  assert.ok(stats.lower[2] !== null);
  assert.ok(stats.upper[2] !== null);
});

test('gaps stay gaps and do not consume window capacity', () => {
  const stats = trailingMovingStatsWithNulls([1, null, 3], 2);
  assert.deepEqual(stats.mean, [null, null, 2]);
  assert.equal(stats.lower[1], null);
  assert.ok(Math.abs((stats.lower[2] as number) - 0.04) < 1e-9);
  assert.ok(Math.abs((stats.upper[2] as number) - 3.96) < 1e-9);
});

test('constant series has a zero-width confidence interval', () => {
  const stats = trailingMovingStatsWithNulls([5, 5, 5], 3);
  assert.deepEqual(stats.mean, [null, null, 5]);
  assert.equal(stats.lower[1], null);
  assert.deepEqual(stats.lower.slice(2), [5]);
  assert.deepEqual(stats.upper.slice(2), [5]);
});

test('observation knots sit on the MA value and skip unlogged steps', () => {
  const mean = [null, 1.5, 2, 3, 3.5] as (number | null)[];
  const raw = [1, 2, null, null, 5] as (number | null)[];
  assert.deepEqual(observationKnots(mean, raw), [null, 1.5, null, null, 3.5]);
});

test('observation dots are limited to sparse series while raw points are visible', () => {
  assert.equal(shouldShowObservationKnots(10, 10, true), false);
  assert.equal(shouldShowObservationKnots(5, 10, true), true);
  assert.equal(shouldShowObservationKnots(10, 10, false), true);
  assert.equal(shouldShowObservationKnots(0, 10, false), false);
  assert.equal(shouldShowObservationKnots(3, 0, false), false);
});

test('a selected range ending at the newest point is tail-locked', () => {
  assert.equal(selectionEndsAtTail(1000, 0, 1000, 800), true);
  // One pixel of slack at the right edge, for pointer rounding.
  assert.equal(selectionEndsAtTail(1000 - 1000 / 800, 0, 1000, 800), true);
  assert.equal(selectionEndsAtTail(900, 0, 1000, 800), false);
  assert.equal(selectionEndsAtTail(null, 0, 1000, 800), false);
  // A single-step series has no span to scale the tolerance by.
  assert.equal(selectionEndsAtTail(5, 5, 5, 800), true);
  assert.equal(selectionEndsAtTail(4, 5, 5, 800), false);
});

test('following the tail keeps the left edge and exposes new points', () => {
  assert.deepEqual(followTailRange(400, 1000, 1200), { min: 400, max: 1200 });
  assert.equal(followTailRange(400, 1000, 1000), null);
  assert.equal(followTailRange(400, 1000, 900), null);
  assert.equal(followTailRange(null, 1000, 1200), null);
  assert.equal(followTailRange(1300, 1000, 1200), null);
});

test('palette colours and trend patterns stay distinct', () => {
  const colours = new Set(Array.from({ length: 12 }, (_, i) => seriesColor(i)));
  assert.equal(colours.size, 12);
  assert.notDeepEqual(trendDash(0), trendDash(1));
  assert.equal(withAlpha('#4E79A7', 0.5), 'rgba(78,121,167,0.5)');
  assert.equal(withAlpha('rgba(10,20,30,1)', 0.25), 'rgba(10,20,30,0.25)');
});

test('slider keys parse into metric and trait name', () => {
  assert.deepEqual(parseSliderKey('slider/corr_left/eyebrows'), {
    metric: 'corr_left',
    name: 'eyebrows',
  });
  assert.equal(parseSliderKey('slider/corr'), null);
  assert.equal(parseSliderKey('learning_rate'), null);
});

test('short labels drop the metric once a section carries it', () => {
  assert.equal(formatLossKeyLabel('slider/corr_left/eyebrows'), 'eyebrows (corr_left)');
  assert.equal(formatLossKeyLabel('learning_rate'), 'lr');
  assert.equal(formatLossKeyLabel('weight_noise_norm'), 'noise norm');
  assert.equal(formatLossKeyLabel('loss/bad_state_guard/base_raw'), 'guard base raw');
  assert.equal(formatLossKeyLabel('loss/reg_consistency/raw'), 'reg consistency raw');
});

test('one slider trait keeps one colour identity across metrics', () => {
  assert.equal(
    seriesIdentityKey('slider/corr/eyebrows'),
    seriesIdentityKey('slider/corr_left/eyebrows'),
  );
  assert.notEqual(
    seriesIdentityKey('slider/corr/eyebrows'),
    seriesIdentityKey('slider/corr/freckles'),
  );
  // The metric is still visible in the dash.
  assert.notDeepEqual(metricDash('corr_left'), metricDash('corr'));
  assert.notDeepEqual(metricDash('strength'), metricDash('corr'));
});

test('series keys are grouped into metric-family sections', () => {
  const sections = groupLossKeys([
    'learning_rate',
    'loss/loss',
    'loss/anchor',
    'loss/slider',
    'loss_by_dataset/d10/ten/root/effective',
    'loss_by_dataset/d2/two/root/effective',
    'loss_by_dataset/d2/two/root/raw',
    'slider/corr/eyebrows',
    'slider/corr_left/eyebrows',
    'slider/strength/eyebrows',
    'val/loss',
    'weight_norm',
  ]);

  assert.deepEqual(
    sections.map(section => section.label),
    [
      'Global loss',
      'Loss terms',
      'Dataset loss',
      'Dataset loss (raw)',
      'Slider correlation',
      'Slider residual',
      'Slider strength',
      'Training',
    ],
  );

  const global = sections[0];
  assert.deepEqual(
    global.entries.map(entry => entry.shortLabel),
    ['loss', 'val loss'],
  );

  // Dataset entries sort by sequence number, not lexicographically, and the
  // chip only carries the dataset identity because the section says "loss".
  const dataset = sections.find(section => section.id === 'dataset-effective');
  assert.deepEqual(
    dataset?.entries.map(entry => entry.shortLabel),
    ['#2 two', '#10 ten'],
  );

  // Slider chips are just the trait name; the section carries the metric.
  const corr = sections.find(section => section.id === 'slider-corr');
  assert.deepEqual(
    corr?.entries.map(entry => entry.shortLabel),
    ['eyebrows'],
  );

  const training = sections.find(section => section.id === 'training');
  assert.deepEqual(
    training?.entries.map(entry => entry.shortLabel),
    ['lr', 'weight norm'],
  );
});

test('ambiguous short labels fall back to the full label', () => {
  // Two unknown keys both shorten to the same thing in Other.
  const sections = groupLossKeys(['foo/bar', 'foo/bar']);
  assert.equal(sections[0].id, 'other');
  assert.deepEqual(
    sections[0].entries.map(entry => entry.shortLabel),
    ['foo/bar', 'foo/bar'],
  );
});

test('aux keys are recognised and grouped away from loss terms', () => {
  assert.equal(isAuxiliarySeriesKey('loss/reg_consistency/raw'), true);
  assert.equal(isAuxiliarySeriesKey('bad_state_guard/applied'), true);
  assert.equal(isAuxiliarySeriesKey('loss/slider'), false);

  const sections = groupLossKeys(['loss/reg_consistency/raw', 'loss/slider']);
  assert.deepEqual(
    sections.map(section => section.label),
    ['Loss terms', 'Guards & regularisation'],
  );
});

test('axis groups share one scale per metric family', () => {
  const lossGroup = axisGroupForKey('loss/loss');
  assert.equal(lossGroup.id, 'loss');
  for (const key of [
    'val/loss',
    'loss/anchor',
    'loss_by_dataset/d1/my-data/root/effective',
    'additional_model_loss',
  ]) {
    assert.equal(axisGroupForKey(key).id, 'loss', key);
  }

  assert.equal(axisGroupForKey('slider/corr/eyebrows').id, 'corr');
  assert.equal(axisGroupForKey('slider/corr_left/eyebrows').id, 'corr_left');
  assert.equal(axisGroupForKey('slider/strength/eyebrows').id, 'strength');
  assert.equal(axisGroupForKey('learning_rate').id, 'lr');
  assert.equal(axisGroupForKey('weight_norm').id, 'norm');
  assert.equal(axisGroupForKey('weight_noise_norm').id, 'norm');
  assert.equal(axisGroupForKey('bad_state_guard/applied').id, 'guard');
  assert.equal(axisGroupForKey('loss/reg_consistency/raw').id, 'reg_consistency');
  assert.equal(axisGroupForKey('something_unknown').id, 'other');
});

test('slider summary keys parse without a trait name', () => {
  assert.deepEqual(parseSliderKey('slider/decorr_residual'), {
    metric: 'decorr_residual',
    name: '',
  });
  assert.deepEqual(parseSliderKey('slider/trait_overlap_max'), {
    metric: 'trait_overlap_max',
    name: '',
  });
  assert.equal(parseSliderKey('slider/not_a_summary'), null);
  assert.deepEqual(parseSliderKey('slider/corr_raw/eyebrows'), {
    metric: 'corr_raw',
    name: 'eyebrows',
  });
});

test('raw and final coupling get readable labels', () => {
  assert.equal(formatLossKeyLabel('slider/corr_raw/eyebrows'), 'eyebrows (raw)');
  assert.equal(formatLossKeyLabel('slider/corr_final/eyebrows'), 'eyebrows (final)');
  assert.equal(formatLossKeyLabel('slider/decorr_residual'), 'residual');
  assert.equal(formatLossKeyLabel('slider/decorr_max_corr'), 'max corr');
  assert.equal(formatLossKeyLabel('slider/trait_overlap_max'), 'overlap');
  assert.equal(formatLossKeyLabel('slider/decorr_passes'), 'passes');
  assert.equal(formatLossKeyLabel('slider/decorr_converged'), 'converged');
});

test('raw and final coupling join the correlation and residual sections', () => {
  const sections = groupLossKeys([
    'slider/corr/eyebrows',
    'slider/corr_raw/eyebrows',
    'slider/corr_left/eyebrows',
    'slider/corr_final/eyebrows',
    'slider/decorr_residual',
    'slider/decorr_max_corr',
    'slider/trait_overlap_max',
  ]);
  const byId = new Map(sections.map(section => [section.id, section]));
  assert.deepEqual(
    byId.get('slider-corr')?.entries.map(entry => entry.key),
    ['slider/corr/eyebrows', 'slider/corr_raw/eyebrows'],
  );
  assert.deepEqual(
    byId.get('slider-corr-left')?.entries.map(entry => entry.key),
    ['slider/corr_left/eyebrows', 'slider/corr_final/eyebrows'],
  );
  assert.deepEqual(
    byId.get('slider-summary')?.entries.map(entry => entry.shortLabel),
    ['residual', 'max corr', 'overlap'],
  );
  assert.equal(byId.get('slider-summary')?.defaultOpen, true);
});

test('slider summary keys get their own axis family', () => {
  assert.equal(axisGroupForKey('slider/corr_raw/eyebrows').id, 'corr');
  assert.equal(axisGroupForKey('slider/corr_final/eyebrows').id, 'corr_left');
  assert.equal(axisGroupForKey('slider/decorr_residual').id, 'decorr');
  assert.equal(axisGroupForKey('slider/trait_overlap_max').id, 'decorr');
});

test('slider summary keys do not collide on a trait colour identity', () => {
  assert.equal(seriesIdentityKey('slider/decorr_residual'), 'key:slider/decorr_residual');
  assert.equal(
    seriesIdentityKey('slider/corr/eyebrows'),
    seriesIdentityKey('slider/corr_final/eyebrows'),
  );
  assert.notDeepEqual(metricDash('corr_raw'), metricDash('corr'));
  assert.notDeepEqual(metricDash('corr_final'), metricDash('corr_left'));
});

test('shift and projection keys parse and group', () => {
  assert.deepEqual(parseSliderKey('slider/shift_norm'), {
    metric: 'shift_norm',
    name: '',
  });
  assert.equal(formatLossKeyLabel('slider/shift_norm'), 'shift');
  assert.equal(formatLossKeyLabel('slider/shift_ratio_final'), 'shift ratio final');
  assert.equal(formatLossKeyLabel('slider/learned_shift_ratio'), 'delivery');
  assert.equal(formatLossKeyLabel('slider/proj_raw/eyebrows'), 'eyebrows raw proj');
  assert.equal(formatLossKeyLabel('slider/proj_final/eyebrows'), 'eyebrows final proj');

  const sections = groupLossKeys([
    'slider/shift_norm',
    'slider/shift_norm_final',
    'slider/shift_ratio',
    'slider/learned_shift_ratio',
    'slider/proj_raw/eyebrows',
    'slider/proj_final/eyebrows',
  ]);
  const byId = new Map(sections.map(section => [section.id, section]));
  assert.deepEqual(
    byId.get('slider-summary')?.entries.map(entry => entry.shortLabel),
    ['shift', 'shift final', 'shift ratio', 'delivery'],
  );
  assert.deepEqual(
    byId.get('slider-projection')?.entries.map(entry => entry.shortLabel),
    ['eyebrows raw', 'eyebrows final'],
  );

  assert.equal(axisGroupForKey('slider/shift_norm').id, 'shift');
  assert.equal(axisGroupForKey('slider/shift_norm_final').id, 'shift');
  assert.equal(axisGroupForKey('slider/shift_ratio').id, 'decorr');
  assert.equal(axisGroupForKey('slider/learned_shift_ratio').id, 'decorr');
  assert.equal(axisGroupForKey('slider/proj_raw/eyebrows').id, 'proj');
  assert.equal(axisGroupForKey('slider/proj_final/eyebrows').id, 'proj');
});
