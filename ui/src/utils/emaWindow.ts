// Arithmetic for the EMA hint in the job form.
//
// Dependency-free so the form, the audit, and `node --test` can share it. The
// only inputs are the job's own numbers: decay, total steps, batch composition,
// and how many samples an epoch draws.

/** A window of ~1% of the run is the guideline: it is the fraction of progress
 * the artifact gives up in exchange for averaging. */
export const EMA_TARGET_RUN_SHARE = 0.01;

/** Past ~2% of the run the lag starts to be visible in the artifact. */
export const EMA_MAX_RUN_SHARE = 0.02;

/** Below ~10 optimizer steps the "average" is barely smoother than the last
 * step, whatever the percentage says. */
export const EMA_MIN_WINDOW_STEPS = 10;

export type EmaWindowWarning = 'invalid-decay' | 'too-long' | 'too-short';

export type EmaWindowInput = {
  decay: number;
  /** `train.steps`. */
  steps?: number | null;
  /** `train.batch_size`. */
  batchSize?: number | null;
  /** `train.gradient_accumulation` (microbatches per optimizer step). */
  gradientAccumulation?: number | null;
  /**
   * Samples the training loader draws per epoch: the sum of items x repeats
   * over the non-reg datasets. Missing when the folders have not been scanned.
   */
  drawsPerEpoch?: number | null;
  /** A reg dataset is configured, so only every other step draws from training. */
  hasReg?: boolean | null;
};

export type EmaWindowInfo = {
  decay: number;
  /** Optimizer steps the shadow averages over: 1 / (1 - decay). */
  windowSteps: number | null;
  /** Steps the artifact trails the live weights: decay / (1 - decay). */
  lagSteps: number | null;
  /** Variance left in the average, relative to the live weights. */
  noiseVarianceFactor: number | null;
  /** Samples one window covers: window x batch x accumulation. */
  imagesInWindow: number | null;
  /** Window as a fraction of the whole run. */
  runShare: number | null;
  /** Optimizer steps per training epoch, when dataset counts are known. */
  stepsPerEpoch: number | null;
  /** Window as a fraction of one epoch. */
  epochShare: number | null;
  /** A decay that would put the window at ~1% of the run. */
  recommendedDecay: number | null;
  warnings: EmaWindowWarning[];
};

function positive(value: unknown): number | null {
  const number = typeof value === 'number' ? value : Number(value);
  return Number.isFinite(number) && number > 0 ? number : null;
}

/**
 * Decay whose window is `share` of a `steps`-long run.
 *
 * Rounded to three decimals: a recommendation nobody would type is noise.
 * Returns null when the run is too short to contain such a window, or when the
 * resulting decay would be close enough to 1 to be meaningless.
 */
export function recommendedDecay(steps: number, share = EMA_TARGET_RUN_SHARE): number | null {
  const total = positive(steps);
  const fraction = positive(share);
  if (total === null || fraction === null) return null;
  const exact = 1 - 1 / (fraction * total);
  if (!Number.isFinite(exact) || exact <= 0) return null;
  return Math.round(Math.min(exact, 0.9995) * 1000) / 1000;
}

export function emaWindow(input: EmaWindowInput): EmaWindowInfo {
  const decay = typeof input.decay === 'number' ? input.decay : Number(input.decay);
  const warnings: EmaWindowWarning[] = [];

  const valid = Number.isFinite(decay) && decay > 0 && decay < 1;
  if (!valid) warnings.push('invalid-decay');

  const windowSteps = valid ? 1 / (1 - decay) : null;
  const lagSteps = valid ? decay / (1 - decay) : null;
  const noiseVarianceFactor = valid ? (1 - decay) / (1 + decay) : null;

  const batch = positive(input.batchSize);
  const accumulation = positive(input.gradientAccumulation);
  const samplesPerStep = batch !== null && accumulation !== null ? batch * accumulation : null;
  const imagesInWindow =
    windowSteps !== null && samplesPerStep !== null ? windowSteps * samplesPerStep : null;

  const steps = positive(input.steps);
  const runShare = windowSteps !== null && steps !== null ? windowSteps / steps : null;

  const draws = positive(input.drawsPerEpoch);
  const stepsPerEpoch =
    draws !== null && samplesPerStep !== null ? (draws / samplesPerStep) * (input.hasReg ? 2 : 1) : null;
  const epochShare =
    windowSteps !== null && stepsPerEpoch !== null && stepsPerEpoch > 0 ? windowSteps / stepsPerEpoch : null;

  if (runShare !== null && runShare > EMA_MAX_RUN_SHARE) warnings.push('too-long');
  if (windowSteps !== null && windowSteps < EMA_MIN_WINDOW_STEPS) warnings.push('too-short');

  return {
    decay,
    windowSteps,
    lagSteps,
    noiseVarianceFactor,
    imagesInWindow,
    runShare,
    stepsPerEpoch,
    epochShare,
    recommendedDecay: steps === null ? null : recommendedDecay(steps),
    warnings,
  };
}
