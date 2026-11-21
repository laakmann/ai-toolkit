// Pure helpers for the evaluation workspace: target sizing, prompt identity,
// and compact run summaries. Kept free of `@/` imports so node --test can load
// it directly (see testing/evaluation.test.ts).

export interface Size {
  width: number;
  height: number;
}

export const MEGAPIXEL = 1_000_000;
export const DEFAULT_EVAL_MEGAPIXELS = 1;
export const DEFAULT_EVAL_AREA = DEFAULT_EVAL_MEGAPIXELS * MEGAPIXEL;
export const DEFAULT_EVAL_MULTIPLE = 16;

/**
 * Pixel multiples used by each model's spatial buckets. Values mirror
 * `get_bucket_divisibility()` in the model packages. Most architectures are
 * happy with 16; these need 32 for their VAE downsample times patch size.
 * Unknown or tagged architectures fall back to 16.
 */
const ARCH_SIZE_MULTIPLES: Record<string, number> = {
  anima: 32,
  chroma: 32,
  chroma_radiance: 32,
  ernie_image: 32,
  hidream_o1: 32,
  ltx2: 32,
  'ltx2.3': 32,
  'ltx2.5': 32,
  minimax_h3: 32,
  nucleus_image: 32,
  qwen_image: 32,
  qwen_image_2: 32,
  qwen38: 32,
  wan22_5b: 32,
  zeta_chroma: 32,
};

export const sizeMultipleForArch = (arch?: string | null): number => {
  if (!arch) return DEFAULT_EVAL_MULTIPLE;
  const base = arch.split(':')[0].trim().toLowerCase();
  return ARCH_SIZE_MULTIPLES[base] ?? DEFAULT_EVAL_MULTIPLE;
};

const isPositive = (value: unknown): value is number =>
  typeof value === 'number' && Number.isFinite(value) && value > 0;

const gcd = (a: number, b: number): number => {
  let x = Math.abs(Math.round(a));
  let y = Math.abs(Math.round(b));
  while (y) {
    const next = x % y;
    x = y;
    y = next;
  }
  return x || 1;
};

const simpleAspect = (ratio: number): string | null => {
  // Prefer a recognisable ratio when it is within 0.75% of the real one. This
  // keeps 1520x1008 (1.508) labelled "3:2" instead of "1.51:1", so a target
  // and its near-identical generated result do not look like different shapes.
  for (let h = 1; h <= 10; h += 1) {
    const w = Math.round(ratio * h);
    if (w < 1 || w > 40) continue;
    if (Math.abs(w / h - ratio) <= ratio * 0.0075) return `${w}:${h}`;
  }
  return null;
};

/** Human aspect ratio, e.g. 1536x1024 -> "3:2". */
export const aspectLabel = (width?: number | null, height?: number | null): string => {
  if (!isPositive(width) || !isPositive(height)) return '—';
  const divisor = gcd(width, height);
  const w = Math.round(width / divisor);
  const h = Math.round(height / divisor);
  if (w <= 40 && h <= 40) return `${w}:${h}`;
  return simpleAspect(width / height) ?? `${(width / height).toFixed(2)}:1`;
};

/** Relative aspect drift between a target and the generated size, as a fraction. */
export const aspectDrift = (
  targetWidth?: number | null,
  targetHeight?: number | null,
  generatedWidth?: number | null,
  generatedHeight?: number | null,
): number => {
  if (!isPositive(targetWidth) || !isPositive(targetHeight) || !isPositive(generatedWidth) || !isPositive(generatedHeight)) {
    return 0;
  }
  const target = targetWidth / targetHeight;
  const generated = generatedWidth / generatedHeight;
  return Math.abs(generated - target) / target;
};

/**
 * Largest box with `aspectRatio` that fits inside the available area. The
 * comparison stage uses this to give the target and result one explicit frame;
 * percentage max-height inside an auto-sized wrapper cannot constrain an image
 * without also letting it overflow onto the controls below.
 */
export const fitWithin = (
  availableWidth?: number | null,
  availableHeight?: number | null,
  aspectRatio?: number | null,
): Size => {
  if (!isPositive(availableWidth) || !isPositive(availableHeight)) return { width: 0, height: 0 };
  const ratio = isPositive(aspectRatio) ? aspectRatio : 1;
  let width = availableWidth;
  let height = width / ratio;
  if (height > availableHeight) {
    height = availableHeight;
    width = height * ratio;
  }
  return { width: Math.max(1, Math.floor(width)), height: Math.max(1, Math.floor(height)) };
};

/** Round a dimension to the model's bucket divisibility, never below one step. */
export const floorToMultiple = (value: number, multiple = DEFAULT_EVAL_MULTIPLE): number => {
  const step = Math.max(1, Math.round(multiple));
  if (!Number.isFinite(value) || value <= 0) return step;
  return Math.max(step, Math.floor(value / step) * step);
};

/**
 * Preserve the target's aspect ratio while keeping the generated image near a
 * chosen pixel area. The defaults target one megapixel, which keeps evaluation
 * fast while retaining the aspect cue that changes how prompts are read.
 */
export const sizeForAspect = (
  width: number,
  height: number,
  { area = DEFAULT_EVAL_AREA, multiple = DEFAULT_EVAL_MULTIPLE }: { area?: number; multiple?: number } = {},
): Size => {
  if (!isPositive(width) || !isPositive(height) || !isPositive(area)) {
    return { width: 1024, height: 1024 };
  }
  const step = Math.max(1, Math.round(multiple));
  const ratio = width / height;
  const scale = Math.sqrt(area / (width * height));
  const idealW = width * scale;
  const idealH = height * scale;

  // Rounding both axes independently moves the ratio for narrow or extreme
  // targets. Try the two buckets nearest each ideal dimension and keep the
  // candidate closest to the target ratio, using area only as a tie-breaker.
  const candidates = new Set<string>();
  for (const wx of [Math.floor(idealW / step) * step, Math.ceil(idealW / step) * step]) {
    for (const hy of [Math.floor(idealH / step) * step, Math.ceil(idealH / step) * step]) {
      const cw = Math.max(step, Math.min(4096, wx));
      const ch = Math.max(step, Math.min(4096, hy));
      candidates.add(`${cw}x${ch}`);
    }
  }

  let best: Size = {
    width: Math.max(step, Math.min(4096, Math.round(idealW / step) * step)),
    height: Math.max(step, Math.min(4096, Math.round(idealH / step) * step)),
  };
  let bestScore = Number.POSITIVE_INFINITY;
  for (const candidate of candidates) {
    const [cw, ch] = candidate.split('x').map(Number);
    const ratioError = Math.abs(cw / ch - ratio) / ratio;
    const areaError = Math.abs(cw * ch - area) / area;
    const score = ratioError * 10 + areaError;
    if (score < bestScore) {
      bestScore = score;
      best = { width: cw, height: ch };
    }
  }
  return best;
};

/** The target's own size, reduced to the model's required multiple. */
export const exactSizeForTarget = (
  width: number,
  height: number,
  multiple = DEFAULT_EVAL_MULTIPLE,
): Size => ({
  width: floorToMultiple(width, multiple),
  height: floorToMultiple(height, multiple),
});

/** Stable text used to decide whether a prompt still matches its caption. */
export const canonicalPrompt = (text: string | null | undefined): string => {
  const raw = (text ?? '').trim();
  if (!raw) return '';
  if (raw.startsWith('{') || raw.startsWith('[')) {
    try {
      const parsed = JSON.parse(raw);
      return `json:${stableStringify(parsed)}`;
    } catch {
      // Not valid JSON after all: fall through to whitespace normalization.
    }
  }
  return `text:${raw.replace(/\s+/g, ' ').trim()}`;
};

const stableStringify = (value: any): string => {
  if (value === null || typeof value !== 'object') return JSON.stringify(value) ?? 'null';
  if (Array.isArray(value)) return `[${value.map(stableStringify).join(',')}]`;
  const keys = Object.keys(value).sort();
  return `{${keys.map(key => `${JSON.stringify(key)}:${stableStringify(value[key])}`).join(',')}}`;
};

export const promptsMatch = (source: string | null | undefined, used: string | null | undefined): boolean =>
  canonicalPrompt(source) === canonicalPrompt(used);

export interface EvalPromptPair {
  sourcePrompt: string;
  prompt: string;
  modified: boolean;
}

/** Bundle the source caption and the prompt actually used with a run. */
export const promptPair = (sourcePrompt: string, prompt: string): EvalPromptPair => ({
  sourcePrompt,
  prompt,
  modified: !promptsMatch(sourcePrompt, prompt),
});

export interface EvalBatchImage {
  path: string;
  prompt: string;
}

export interface EvalBatchCheckpoint {
  path: string;
  step: number | null;
  label: string;
}

export interface EvalBatchItem {
  image: EvalBatchImage;
  checkpoint: EvalBatchCheckpoint;
}

/**
 * Expand selected images x checkpoints into the flat queue the runner walks.
 * Image-major order groups all checkpoints for one target together.
 */
export const expandBatch = (
  images: readonly EvalBatchImage[],
  checkpoints: readonly EvalBatchCheckpoint[],
): EvalBatchItem[] => {
  const items: EvalBatchItem[] = [];
  for (const image of images) {
    for (const checkpoint of checkpoints) items.push({ image, checkpoint });
  }
  return items;
};

/** Strip a checkpoint to "Step 4,000" without the filename noise. */
export const checkpointLabel = (step: number | null | undefined, namedLora = false): string => {
  if (typeof step !== 'number' || !Number.isFinite(step)) return 'Base model';
  return `Step ${step.toLocaleString()}${namedLora ? ' (named LoRA)' : ''}`;
};

/**
 * A compact label for a LoRA picker. Training checkpoints become
 * "<job> · Step 4,000"; other files keep their basename.
 */
export const loraDisplayLabel = (filePath: string, fallbackName?: string | null): string => {
  const filename = (filePath.split(/[\\/]/).pop() || fallbackName || filePath).replace(/\.safetensors$/i, '');
  const match = /^(.*)_(\d{9})(?:_LoRA)?$/i.exec(filename);
  if (!match) return (fallbackName || filename).replace(/\.safetensors$/i, '');
  const job = match[1];
  const step = Number(match[2]);
  const named = /_\d{9}_LoRA$/i.test(filename);
  return `${job} · ${checkpointLabel(step, named)}`;
};
