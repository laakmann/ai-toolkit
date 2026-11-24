// Pure helpers for the loss graph: metric-key labels, moving statistics, and
// series colours. Kept out of the React component so they can be unit tested.

export const MA_WINDOW_MIN = 2;
export const MA_WINDOW_MAX = 2000;
export const DEFAULT_MA_WINDOW = 25;
export const DEFAULT_CONFIDENCE_Z = 1.96;

export interface LossKeyInfo {
  raw: string;
  kind: 'dataset' | 'global' | 'other';
  /** Numeric part of the `dN` prefix, or null when the key is not a dataset key. */
  datasetSeq: number | null;
  /** Dataset name from the key. Sanitized by the trainer, never a full path. */
  datasetLabel: string | null;
  /** Subdirectory inside the dataset, or null for the dataset root. */
  subdir: string | null;
  /** Last path token, e.g. `effective`, `raw`, `reg_consistency_effective`. */
  metric: string | null;
}

function datasetMetricLabel(metric: string | null): string | null {
  if (metric === null || metric === 'effective') return null;
  if (metric === 'raw') return 'raw';
  if (metric === 'reg_consistency_effective') return 'reg consistency';
  return metric;
}

/** `slider/<metric>/<trait>` keys, e.g. `slider/corr_left/eyebrows`. */
export interface SliderKeyInfo {
  metric: string;
  name: string;
}

/** Summary keys that carry no trait name, e.g. `slider/decorr_residual`. */
export const SLIDER_SUMMARY_METRICS = new Set([
  'decorr_residual',
  'decorr_max_corr',
  'trait_overlap_max',
  'decorr_passes',
  'decorr_converged',
  'shift_norm',
  'shift_norm_final',
  'shift_ratio',
  'shift_ratio_final',
  'learned_shift_ratio',
]);

export function parseSliderKey(key: string): SliderKeyInfo | null {
  if (!key.startsWith('slider/')) return null;
  const parts = key.slice('slider/'.length).split('/').filter(Boolean);
  if (parts.length === 0) return null;
  const metric = parts[0];
  if (parts.length === 1) {
    // Metric-only summary keys have no trait name.
    return SLIDER_SUMMARY_METRICS.has(metric) ? { metric, name: '' } : null;
  }
  const name = parts.slice(1).join('/');
  return { metric, name };
}

/** Short, human label for a slider summary metric. */
export function sliderSummaryLabel(metric: string): string {
  if (metric === 'decorr_residual') return 'residual';
  if (metric === 'decorr_max_corr') return 'max corr';
  if (metric === 'trait_overlap_max') return 'overlap';
  if (metric === 'decorr_passes') return 'passes';
  if (metric === 'decorr_converged') return 'converged';
  if (metric === 'shift_norm') return 'shift';
  if (metric === 'shift_norm_final') return 'shift final';
  if (metric === 'shift_ratio') return 'shift ratio';
  if (metric === 'shift_ratio_final') return 'shift ratio final';
  if (metric === 'learned_shift_ratio') return 'delivery';
  return metric;
}

/** Humanize a metric path token: `base_raw` -> `base raw`. */
function humanizeToken(token: string): string {
  return token.replace(/_/g, ' ');
}

function datasetBaseLabel(info: LossKeyInfo): string {
  const bits: string[] = [];
  if (info.datasetSeq !== null) bits.push(`#${info.datasetSeq}`);
  if (info.datasetLabel) bits.push(info.datasetLabel);
  let base = bits.join(' ') || 'dataset';
  if (info.subdir && info.subdir !== 'root') base += ` / ${info.subdir}`;
  return base;
}

export function parseLossKey(key: string): LossKeyInfo {
  if (key === 'loss/loss' || key === 'val/loss') {
    return {
      raw: key,
      kind: 'global',
      datasetSeq: null,
      datasetLabel: null,
      subdir: null,
      metric: key.slice(key.lastIndexOf('/') + 1),
    };
  }

  if (key.startsWith('loss_by_dataset/')) {
    const rest = key.slice('loss_by_dataset/'.length);
    const parts = rest.split('/').filter(Boolean);
    if (parts.length < 2) {
      return {
        raw: key,
        kind: 'other',
        datasetSeq: null,
        datasetLabel: rest || null,
        subdir: null,
        metric: null,
      };
    }

    const seqMatch = /^d(\d+)$/.exec(parts[0]);
    const datasetSeq = seqMatch ? Number(seqMatch[1]) : null;
    const metric = parts[parts.length - 1];
    const middle = parts.slice(1, -1);

    // Current keys are dN/<dataset label>[/<subdir>]/<metric>. Treat a lone
    // `root` token as the old no-label shape rather than a dataset named root.
    let datasetLabel: string | null = middle[0] ?? null;
    let subdir: string | null = middle.length > 1 ? middle.slice(1).join('/') : null;
    if (middle.length === 1 && middle[0] === 'root') {
      datasetLabel = null;
      subdir = 'root';
    }

    return { raw: key, kind: 'dataset', datasetSeq, datasetLabel, subdir, metric };
  }

  return {
    raw: key,
    kind: 'other',
    datasetSeq: null,
    datasetLabel: null,
    subdir: null,
    metric: null,
  };
}

/** Compact label used by series chips and axes. */
export function formatLossKeyLabel(key: string): string {
  const info = parseLossKey(key);

  if (info.kind === 'global') return key === 'val/loss' ? 'val loss' : 'loss';

  if (info.kind === 'dataset') {
    let label = datasetBaseLabel(info);
    const metricLabel = datasetMetricLabel(info.metric);
    if (metricLabel) label += ` (${metricLabel})`;
    return label;
  }

  if (key === 'learning_rate') return 'lr';
  if (key === 'weight_norm') return 'weight norm';
  if (key === 'weight_noise_norm') return 'noise norm';
  if (key === 'additional_model_loss') return 'additional model loss';

  const slider = parseSliderKey(key);
  if (slider) {
    if (!slider.name) return sliderSummaryLabel(slider.metric);
    if (slider.metric === 'proj_raw') return `${slider.name} raw proj`;
    if (slider.metric === 'proj_final') return `${slider.name} final proj`;
    const metricLabel =
      slider.metric === 'corr_raw'
        ? 'raw'
        : slider.metric === 'corr_final'
          ? 'final'
          : slider.metric;
    return `${slider.name} (${metricLabel})`;
  }

  if (key.startsWith('loss/bad_state_guard/')) {
    return `guard ${humanizeToken(key.slice('loss/bad_state_guard/'.length))}`;
  }
  if (key.startsWith('bad_state_guard/')) {
    return `guard ${humanizeToken(key.slice('bad_state_guard/'.length))}`;
  }
  if (key.startsWith('loss/reg_consistency/')) {
    return `reg consistency ${humanizeToken(key.slice('loss/reg_consistency/'.length))}`;
  }

  if (key.startsWith('loss/')) {
    const rest = key.slice('loss/'.length);
    if (rest.endsWith('/effective')) return `${rest.slice(0, -'/effective'.length)}/loss`;
    if (rest.endsWith('/raw')) return `${rest.slice(0, -'/raw'.length)}/loss_raw`;
    return rest;
  }

  return key;
}

export type LossSeriesVariant = 'ema' | 'ma' | 'points' | 'trend';

/** Label for a rendered line/points series, including metric + variant. */
export function formatLossSeriesLabel(key: string, variant: LossSeriesVariant): string {
  const info = parseLossKey(key);

  if (info.kind === 'global') {
    const base = key === 'val/loss' ? 'val loss' : 'loss';
    const suffix = variant === 'trend' ? 'trend' : variant === 'points' ? 'points' : variant === 'ma' ? 'MA' : '';
    return suffix ? `${base} (${suffix})` : base;
  }

  if (info.kind === 'dataset') {
    const parts: string[] = [];
    const metricLabel = datasetMetricLabel(info.metric);
    if (metricLabel) parts.push(metricLabel);
    if (variant === 'trend') parts.push('trend');
    else if (variant === 'points') parts.push('points');
    else if (variant === 'ma') parts.push('MA');
    const base = datasetBaseLabel(info);
    return parts.length ? `${base} (${parts.join(', ')})` : base;
  }

  const base = formatLossKeyLabel(key);
  const suffix = variant === 'trend' ? 'trend' : variant === 'points' ? 'points' : variant === 'ma' ? 'MA' : '';
  return suffix ? `${base} (${suffix})` : base;
}

/**
 * Keys hidden unless the user opts into auxiliary series. Guards and
 * regularisation terms are useful while debugging but flood the series list
 * during a normal run.
 */
export function isAuxiliarySeriesKey(key: string): boolean {
  return (
    key === 'bad_state_guard/applied' ||
    key.includes('/reg_consistency_effective') ||
    key.startsWith('loss/reg_consistency/') ||
    key.startsWith('loss/bad_state_guard/') ||
    key.startsWith('bad_state_guard/')
  );
}

// ---------------------------------------------------------------------------
// Series list sections
// ---------------------------------------------------------------------------

export interface LossSeriesEntry {
  key: string;
  /** Compact but unambiguous label, e.g. `#1 my-data (raw)`. */
  label: string;
  /** The part that distinguishes this entry inside its section. */
  shortLabel: string;
}

export interface LossSeriesSection {
  id: string;
  label: string;
  defaultOpen: boolean;
  entries: LossSeriesEntry[];
}

export const LOSS_SECTION_ORDER = [
  'global',
  'loss-terms',
  'dataset-effective',
  'dataset-raw',
  'dataset-reg',
  'slider-corr',
  'slider-corr-left',
  'slider-strength',
  'slider-summary',
  'slider-projection',
  'slider-other',
  'training',
  'guards',
  'other',
] as const;

const TRAINING_KEYS = new Set([
  'learning_rate',
  'weight_norm',
  'weight_noise_norm',
  'additional_model_loss',
]);

function trainingShortLabel(key: string): string {
  if (key === 'learning_rate') return 'lr';
  if (key === 'weight_norm') return 'weight norm';
  if (key === 'weight_noise_norm') return 'noise norm';
  return 'extra model loss';
}

interface SectionPlacement {
  id: string;
  label: string;
  defaultOpen: boolean;
  shortLabel: string;
}

function sectionForKey(key: string): SectionPlacement {
  if (key === 'loss/loss') {
    return { id: 'global', label: 'Global loss', defaultOpen: true, shortLabel: 'loss' };
  }
  if (key === 'val/loss') {
    return { id: 'global', label: 'Global loss', defaultOpen: true, shortLabel: 'val loss' };
  }

  const info = parseLossKey(key);
  if (info.kind === 'dataset') {
    // The dataset section is named by metric, so the chip only needs to say
    // which dataset it belongs to.
    const shortLabel = datasetBaseLabel(info);
    if (info.metric === 'raw') {
      return { id: 'dataset-raw', label: 'Dataset loss (raw)', defaultOpen: false, shortLabel };
    }
    if (info.metric === 'reg_consistency_effective') {
      return {
        id: 'dataset-reg',
        label: 'Dataset reg consistency',
        defaultOpen: false,
        shortLabel,
      };
    }
    return { id: 'dataset-effective', label: 'Dataset loss', defaultOpen: true, shortLabel };
  }

  const slider = parseSliderKey(key);
  if (slider) {
    if (slider.metric === 'corr' || slider.metric === 'corr_raw') {
      return { id: 'slider-corr', label: 'Slider correlation', defaultOpen: true, shortLabel: slider.name };
    }
    if (slider.metric === 'corr_left' || slider.metric === 'corr_final') {
      return { id: 'slider-corr-left', label: 'Slider residual', defaultOpen: true, shortLabel: slider.name };
    }
    if (slider.metric === 'strength') {
      return { id: 'slider-strength', label: 'Slider strength', defaultOpen: false, shortLabel: slider.name };
    }
    if (slider.metric === 'proj_raw' || slider.metric === 'proj_final') {
      return {
        id: 'slider-projection',
        label: 'Slider projection',
        defaultOpen: true,
        shortLabel: `${slider.name} ${slider.metric === 'proj_raw' ? 'raw' : 'final'}`,
      };
    }
    if (!slider.name) {
      return {
        id: 'slider-summary',
        label: 'Slider summary',
        defaultOpen: true,
        shortLabel: sliderSummaryLabel(slider.metric),
      };
    }
    return { id: 'slider-other', label: 'Slider', defaultOpen: false, shortLabel: slider.name };
  }

  if (TRAINING_KEYS.has(key)) {
    return {
      id: 'training',
      label: 'Training',
      defaultOpen: false,
      shortLabel: trainingShortLabel(key),
    };
  }

  if (isAuxiliarySeriesKey(key)) {
    let short = key;
    if (short.startsWith('loss/')) short = short.slice('loss/'.length);
    if (short.startsWith('bad_state_guard/')) short = short.slice('bad_state_guard/'.length);
    return {
      id: 'guards',
      label: 'Guards & regularisation',
      defaultOpen: false,
      shortLabel: humanizeToken(short.replace(/\//g, ' ')),
    };
  }

  if (key.startsWith('loss/')) {
    return {
      id: 'loss-terms',
      label: 'Loss terms',
      defaultOpen: true,
      shortLabel: humanizeToken(key.slice('loss/'.length).replace(/\//g, ' ')),
    };
  }

  return {
    id: 'other',
    label: 'Other',
    defaultOpen: false,
    shortLabel: formatLossKeyLabel(key),
  };
}

/**
 * Group the visible loss keys into sections the series panel can collapse.
 *
 * Section order is fixed so the list does not reshuffle as keys arrive. Inside
 * a section, entries keep the caller's order except dataset sections, which
 * sort numerically by dataset sequence. When two entries would show the same
 * short label, both fall back to their full label so a chip is never ambiguous.
 */
export function groupLossKeys(keys: string[]): LossSeriesSection[] {
  const byId = new Map<string, LossSeriesSection>();

  for (const key of keys) {
    const placement = sectionForKey(key);
    let section = byId.get(placement.id);
    if (!section) {
      section = {
        id: placement.id,
        label: placement.label,
        defaultOpen: placement.defaultOpen,
        entries: [],
      };
      byId.set(placement.id, section);
    }
    section.entries.push({
      key,
      label: formatLossKeyLabel(key),
      shortLabel: placement.shortLabel,
    });
  }

  for (const section of byId.values()) {
    if (section.id.startsWith('dataset-')) {
      section.entries.sort((a, b) => {
        const aSeq = parseLossKey(a.key).datasetSeq ?? Number.MAX_SAFE_INTEGER;
        const bSeq = parseLossKey(b.key).datasetSeq ?? Number.MAX_SAFE_INTEGER;
        return aSeq === bSeq ? a.label.localeCompare(b.label) : aSeq - bSeq;
      });
    }

    const counts = new Map<string, number>();
    for (const entry of section.entries) {
      counts.set(entry.shortLabel, (counts.get(entry.shortLabel) ?? 0) + 1);
    }
    for (const entry of section.entries) {
      if ((counts.get(entry.shortLabel) ?? 0) > 1) entry.shortLabel = entry.label;
    }
  }

  return LOSS_SECTION_ORDER.map(id => byId.get(id)).filter(
    (section): section is LossSeriesSection => section !== undefined,
  );
}

// ---------------------------------------------------------------------------
// Y-axis grouping
// ---------------------------------------------------------------------------

export type AxisMode = 'series' | 'shared' | 'metric';

export interface AxisGroup {
  id: string;
  label: string;
}

const AXIS_GROUPS = {
  loss: { id: 'loss', label: 'loss' },
  corr: { id: 'corr', label: 'corr' },
  corr_left: { id: 'corr_left', label: 'corr_left' },
  strength: { id: 'strength', label: 'strength' },
  slider: { id: 'slider', label: 'slider' },
  decorr: { id: 'decorr', label: 'decorrelation' },
  shift: { id: 'shift', label: 'shift' },
  proj: { id: 'proj', label: 'projection' },
  lr: { id: 'lr', label: 'lr' },
  norm: { id: 'norm', label: 'norm' },
  guard: { id: 'guard', label: 'guard' },
  reg: { id: 'reg_consistency', label: 'reg consistency' },
  other: { id: 'other', label: 'other' },
} as const satisfies Record<string, AxisGroup>;

/**
 * Metric family used by the `By metric` axis mode. Everything that is a loss
 * shares one axis (global, per-dataset, and extra-model losses); every other
 * counter shares with its own kind only.
 */
export function axisGroupForKey(key: string): AxisGroup {
  if (key === 'loss/loss' || key === 'val/loss' || key === 'additional_model_loss') {
    return AXIS_GROUPS.loss;
  }
  if (key.startsWith('loss/reg_consistency/')) return AXIS_GROUPS.reg;
  if (key.startsWith('loss/bad_state_guard/') || key.startsWith('bad_state_guard/')) {
    return AXIS_GROUPS.guard;
  }
  if (key.startsWith('loss_by_dataset/')) return AXIS_GROUPS.loss;
  if (key.startsWith('loss/')) return AXIS_GROUPS.loss;

  const slider = parseSliderKey(key);
  if (slider) {
    if (slider.metric === 'corr' || slider.metric === 'corr_raw') return AXIS_GROUPS.corr;
    if (slider.metric === 'corr_left' || slider.metric === 'corr_final') return AXIS_GROUPS.corr_left;
    if (slider.metric === 'strength') return AXIS_GROUPS.strength;
    if (slider.metric === 'proj_raw' || slider.metric === 'proj_final') return AXIS_GROUPS.proj;
    if (slider.metric === 'shift_norm' || slider.metric === 'shift_norm_final') {
      return AXIS_GROUPS.shift;
    }
    if (!slider.name) return AXIS_GROUPS.decorr;
    return AXIS_GROUPS.slider;
  }

  if (key === 'learning_rate') return AXIS_GROUPS.lr;
  if (key === 'weight_norm' || key === 'weight_noise_norm') return AXIS_GROUPS.norm;
  return AXIS_GROUPS.other;
}

export function clampMaWindow(value: number): number {
  if (!Number.isFinite(value)) return DEFAULT_MA_WINDOW;
  return Math.min(MA_WINDOW_MAX, Math.max(MA_WINDOW_MIN, Math.round(value)));
}

// 0..1000 logarithmic slider position. Low windows stay easy to pick while the
// upper end still reaches 2,000.
export function maWindowToSlider(value: number): number {
  const clamped = clampMaWindow(value);
  return Math.round(
    (Math.log(clamped / MA_WINDOW_MIN) / Math.log(MA_WINDOW_MAX / MA_WINDOW_MIN)) * 1000,
  );
}

export function sliderToMaWindow(position: number): number {
  const p = Math.min(1000, Math.max(0, Number.isFinite(position) ? position : 0));
  return clampMaWindow(
    Math.round(MA_WINDOW_MIN * Math.pow(MA_WINDOW_MAX / MA_WINDOW_MIN, p / 1000)),
  );
}

export interface MovingStats {
  mean: (number | null)[];
  lower: (number | null)[];
  upper: (number | null)[];
}

/**
 * Window actually used for a series. A window wider than the run shrinks to
 * half the available observations (minimum 2) so the line still has a
 * meaningful stretch to draw after warmup, instead of falling back to a noisy
 * expanding mean or drawing nothing at all.
 */
export function effectiveMaWindow(requested: number, validCount: number): number {
  const w = clampMaWindow(requested);
  if (validCount >= w) return w;
  return Math.max(MA_WINDOW_MIN, Math.floor(validCount / 2));
}

/**
 * Trailing mean and approximate 95% confidence interval for that mean.
 *
 * Strict warmup: nothing is emitted until `window` valid points have been
 * seen, so the volatile start of a run cannot leak into the line. When the run
 * is shorter than the selected window, `effectiveMaWindow` shrinks the window
 * instead. Invalid/gap points remain null and do not consume window capacity.
 * The interval is mean +/- z * sampleStdDev / sqrt(n); it is not a prediction
 * band.
 */
export function trailingMovingStatsWithNulls(
  ys: (number | null)[],
  window: number,
  z: number = DEFAULT_CONFIDENCE_Z,
): MovingStats {
  const mean: (number | null)[] = new Array(ys.length).fill(null);
  const lower: (number | null)[] = new Array(ys.length).fill(null);
  const upper: (number | null)[] = new Array(ys.length).fill(null);

  let validCount = 0;
  for (let i = 0; i < ys.length; i++) {
    const v = ys[i];
    if (v !== null && Number.isFinite(v)) validCount += 1;
  }

  const w = effectiveMaWindow(window, validCount);
  const ring = new Float64Array(w);
  let count = 0;
  let index = 0;
  let sum = 0;
  let sumSq = 0;

  for (let i = 0; i < ys.length; i++) {
    const v = ys[i];
    if (v === null || !Number.isFinite(v)) continue;

    if (count === w) {
      const old = ring[index];
      sum -= old;
      sumSq -= old * old;
    } else {
      count += 1;
    }

    ring[index] = v;
    sum += v;
    sumSq += v * v;
    index = (index + 1) % w;

    if (count < w) continue;

    const avg = sum / count;
    mean[i] = avg;

    // Clamp tiny negative values caused by floating-point cancellation.
    const variance = Math.max(0, (sumSq - count * avg * avg) / (count - 1));
    const margin = z * Math.sqrt(variance / count);
    lower[i] = avg - margin;
    upper[i] = avg + margin;
  }

  return { mean, lower, upper };
}

/**
 * Values for the observation-knot series: the MA value at the exact steps that
 * have a real logged observation. Drawing these as points makes it obvious
 * where (and how sparsely) a series was actually sampled without relying on the
 * raw-points layer.
 */
export function observationKnots(
  mean: (number | null)[],
  raw: (number | null)[],
): (number | null)[] {
  const out: (number | null)[] = new Array(mean.length).fill(null);
  for (let i = 0; i < mean.length; i++) {
    const r = raw[i];
    if (r === null || !Number.isFinite(r)) continue;
    const m = mean[i];
    out[i] = m === undefined ? null : m;
  }
  return out;
}

/**
 * Dots are redundant on a dense series while its raw points are already drawn,
 * but they are the whole point on sparse series (and when raw points are
 * hidden).
 */
export function shouldShowObservationKnots(
  observedCount: number,
  plottedCount: number,
  rawPointsVisible: boolean,
): boolean {
  if (observedCount <= 0 || plottedCount <= 0) return false;
  if (!rawPointsVisible) return true;
  return observedCount < plottedCount * 0.9;
}

/**
 * True when a selected x-range reaches the newest observation. One pixel of
 * slack (converted to data units) keeps a drag to the right edge counting as
 * "at the tail" despite pointer rounding.
 */
export function selectionEndsAtTail(
  selectionMax: number | null,
  firstStep: number | null,
  lastStep: number | null,
  plotWidthPx: number,
): boolean {
  if (selectionMax == null || lastStep == null) return false;
  if (firstStep == null || lastStep <= firstStep) return selectionMax >= lastStep;
  const tolerance = (lastStep - firstStep) / Math.max(1, plotWidthPx);
  return selectionMax >= lastStep - tolerance;
}

/**
 * New x-range for a tail-locked selection: the left edge stays put and the
 * right edge grows to the newest step. Returns null when there is nothing new
 * to reveal, so callers can leave the current scale alone.
 */
export function followTailRange(
  selectionMin: number | null,
  previousLast: number | null,
  nextLast: number | null,
): { min: number; max: number } | null {
  if (selectionMin == null || nextLast == null) return null;
  if (previousLast != null && nextLast <= previousLast) return null;
  if (selectionMin >= nextLast) return null;
  return { min: selectionMin, max: nextLast };
}

// Tableau-style categorical palette, ordered so the first few series are
// maximally separated on the dark chart background.
export const SERIES_PALETTE = [
  '#4E79A7', // blue
  '#F28E2B', // orange
  '#59A14F', // green
  '#E15759', // red
  '#B07AA1', // purple
  '#76B7B2', // teal
  '#EDC948', // yellow
  '#FF9DA7', // pink
  '#9C755F', // brown
  '#BAB0AC', // grey
  '#A0CBE8', // light blue
  '#FFBE7D', // light orange
  '#8CD17D', // light green
  '#D4A6C8', // light purple
  '#86BCB6', // light teal
  '#F1CE63', // light yellow
];

function hslToHex(h: number, s: number, l: number): string {
  const saturation = s / 100;
  const lightness = l / 100;
  const chroma = (1 - Math.abs(2 * lightness - 1)) * saturation;
  const hPrime = (((h % 360) + 360) % 360) / 60;
  const x = chroma * (1 - Math.abs((hPrime % 2) - 1));
  const m = lightness - chroma / 2;
  let r = 0;
  let g = 0;
  let b = 0;
  if (hPrime < 1) [r, g, b] = [chroma, x, 0];
  else if (hPrime < 2) [r, g, b] = [x, chroma, 0];
  else if (hPrime < 3) [r, g, b] = [0, chroma, x];
  else if (hPrime < 4) [r, g, b] = [0, x, chroma];
  else if (hPrime < 5) [r, g, b] = [x, 0, chroma];
  else [r, g, b] = [chroma, 0, x];
  const toByte = (v: number) => Math.round((v + m) * 255).toString(16).padStart(2, '0');
  return `#${toByte(r)}${toByte(g)}${toByte(b)}`;
}

/** Stable categorical colour for a palette slot; extends beyond the base list. */
export function seriesColor(index: number): string {
  const i = Math.max(0, Math.floor(Number.isFinite(index) ? index : 0));
  if (i < SERIES_PALETTE.length) return SERIES_PALETTE[i];
  // Golden-angle hue rotation gives well-separated extra hues without cycling
  // straight back to the first colours.
  const hue = (i * 137.508 + 23) % 360;
  const lightness = i % 2 === 0 ? 62 : 48;
  return hslToHex(hue, 68, lightness);
}

export function seriesIdentityKey(key: string): string {
  const info = parseLossKey(key);
  if (info.kind === 'dataset') {
    if (info.datasetSeq !== null) return `dataset:${info.datasetSeq}`;
    if (info.datasetLabel) return `dataset-label:${info.datasetLabel}`;
  }
  // One trait keeps one colour across correlation, residual, and strength; the
  // metric is told apart by the line dash instead.
  const slider = parseSliderKey(key);
  if (slider && slider.name) return `slider-trait:${slider.name}`;
  return `key:${key}`;
}

/** Add alpha to a hex/rgb colour; falls back to the original on parse failure. */
export function withAlpha(color: string, alpha: number): string {
  const a = Math.min(1, Math.max(0, alpha));
  let r: number;
  let g: number;
  let b: number;

  if (color.startsWith('#')) {
    const hex = color.slice(1);
    if (hex.length === 3) {
      r = parseInt(hex[0] + hex[0], 16);
      g = parseInt(hex[1] + hex[1], 16);
      b = parseInt(hex[2] + hex[2], 16);
    } else if (hex.length === 6) {
      r = parseInt(hex.slice(0, 2), 16);
      g = parseInt(hex.slice(2, 4), 16);
      b = parseInt(hex.slice(4, 6), 16);
    } else {
      return color;
    }
  } else {
    const m = color.match(/rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/);
    if (!m) return color;
    r = Number(m[1]);
    g = Number(m[2]);
    b = Number(m[3]);
  }

  if (![r, g, b].every(Number.isFinite)) return color;
  return `rgba(${r},${g},${b},${a})`;
}

const TREND_DASHES: number[][] = [
  [6, 4],
  [2, 3],
  [10, 3, 2, 3],
  [4, 2],
  [1, 4],
  [8, 3, 2, 3],
  [3, 3],
  [12, 4, 2, 4],
];

export function trendDash(index: number): number[] {
  const i = Math.abs(Math.floor(Number.isFinite(index) ? index : 0)) % TREND_DASHES.length;
  return TREND_DASHES[i];
}

/** Extra dash used to distinguish metric variants that share a dataset colour. */
export function metricDash(metric: string | null): number[] | undefined {
  if (metric === 'raw') return [7, 4];
  if (metric === 'reg_consistency_effective') return [2, 2];
  // Slider traits share one colour across metrics, so the metric needs a dash.
  if (metric === 'corr_left') return [6, 3];
  if (metric === 'corr_raw') return [4, 2];
  if (metric === 'corr_final') return [2, 2];
  if (metric === 'proj_raw') return [4, 2];
  if (metric === 'proj_final') return [2, 2];
  if (metric === 'strength') return [2, 3];
  return undefined;
}
