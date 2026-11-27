/**
 * LoRA strength fields must survive intermediate states while the user types:
 * "-" and "-0." are not numbers yet, but replacing them with 0 would erase the
 * negative sign. These helpers keep the input layer separate from the numeric
 * value stored in the model.
 */

/** Step used by the arrow keys. */
export const LORA_STRENGTH_STEP = 0.05;

const DRAFT_RE = /^-?(?:\d+\.?\d*|\.\d*)?$/;

/** True for strings that are safe to show while editing, including partials. */
export const isStrengthDraft = (draft: string): boolean => DRAFT_RE.test(draft);

/** Parse a complete draft, or return null for partial/invalid input. */
export const parseStrengthDraft = (draft: string): number | null => {
  const trimmed = draft.trim();
  if (!trimmed || trimmed === '-' || trimmed === '.' || trimmed === '-.') return null;
  const value = Number(trimmed);
  return Number.isFinite(value) ? value : null;
};

/** Canonical text for a committed strength, without floating-point drift. */
export const formatStrength = (value: number): string => {
  if (!Number.isFinite(value)) return '0';
  return String(Number(value.toPrecision(12)));
};

/** Resolve a draft on blur/Enter, falling back to the last committed value. */
export const normalizeStrength = (draft: string, fallback: number): number => {
  const parsed = parseStrengthDraft(draft);
  return parsed === null ? fallback : parsed;
};
