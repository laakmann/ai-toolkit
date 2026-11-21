// Pure helpers for the evaluation workspace: target sizing, prompt identity,
// and compact run summaries. Kept free of `@/` imports so node --test can load
// it directly (see testing/evaluation.test.ts).

export interface Size {
  width: number;
  height: number;
}

export const DEFAULT_EVAL_AREA = 1024 * 1024;
export const DEFAULT_EVAL_MULTIPLE = 16;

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

/** Human aspect ratio, e.g. 1536x1024 -> "3:2". */
export const aspectLabel = (width?: number | null, height?: number | null): string => {
  if (!isPositive(width) || !isPositive(height)) return '—';
  const divisor = gcd(width, height);
  const w = Math.round(width / divisor);
  const h = Math.round(height / divisor);
  if (w <= 40 && h <= 40) return `${w}:${h}`;
  return `${(width / height).toFixed(2)}:1`;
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
  const scale = Math.sqrt(area / (width * height));
  const scaledW = Math.max(step, Math.round((width * scale) / step) * step);
  const scaledH = Math.max(step, Math.round((height * scale) / step) * step);
  return { width: scaledW, height: scaledH };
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
