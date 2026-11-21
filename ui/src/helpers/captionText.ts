// Caption utilities shared by the evaluation search index and the client.
// Pure (no `@/` imports) so node --test can load this file directly.

const MAX_FLATTEN_CHARS = 20000;

const isBbox = (key: string) => key === 'bbox';

const collect = (value: any, key: string, out: string[], depth: number): void => {
  if (out.join(' ').length > MAX_FLATTEN_CHARS || depth > 12) return;
  if (value == null || typeof value === 'boolean') return;
  if (isBbox(key)) return;
  if (typeof value === 'string') {
    const trimmed = value.trim();
    if (trimmed) out.push(trimmed);
    return;
  }
  if (typeof value === 'number') {
    // Numeric bbox coords are not searchable; plain numbers (e.g. an age or a
    // year in a description) are rare enough to include only outside arrays.
    if (!Array.isArray(value)) out.push(`${value}`);
    return;
  }
  if (Array.isArray(value)) {
    for (const item of value) collect(item, key, out, depth + 1);
    return;
  }
  if (typeof value === 'object') {
    for (const [childKey, childValue] of Object.entries(value)) collect(childValue, childKey, out, depth + 1);
  }
};

/**
 * Turn any caption into searchable text. Ideogram's structured JSON becomes its
 * human-readable descriptions rather than a wall of keys and bbox coordinates;
 * plain captions pass through unchanged.
 */
export const flattenCaptionText = (text: string | null | undefined): string => {
  const raw = (text ?? '').trim();
  if (!raw) return '';
  if (!raw.startsWith('{') && !raw.startsWith('[')) return raw;
  let parsed: any;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return raw;
  }
  const parts: string[] = [];
  collect(parsed, '', parts, 0);
  return parts.join(' ').replace(/\s+/g, ' ').trim();
};

/** Short caption text for grid cards and history rows. */
export const captionPreview = (text: string | null | undefined, max = 220): string => {
  const flat = flattenCaptionText(text);
  if (flat.length <= max) return flat;
  return `${flat.slice(0, Math.max(0, max - 1)).trimEnd()}…`;
};
