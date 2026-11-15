// Structural diff for job configs. This is deliberately dependency-free: the
// config-history view has to keep building in containers with a stale
// node_modules, so it cannot rely on a diff package being installed.

export type ConfigPath = (string | number)[];

export type ConfigChangeKind = 'added' | 'removed' | 'changed';

export interface ConfigChange {
  kind: ConfigChangeKind;
  path: ConfigPath;
  before?: unknown;
  after?: unknown;
  /** Key of an added/removed item in an array of objects (e.g. a dataset path). */
  itemKey?: string;
  /** Value of an added/removed item in an array of primitives. */
  label?: string;
}

type JsonObject = Record<string, unknown>;

const isPlainObject = (value: unknown): value is JsonObject =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

const isPrimitive = (value: unknown): boolean =>
  value === null || ['string', 'number', 'boolean'].includes(typeof value);

/** Deterministic JSON stringification, so equal configs compare equal even
 *  when their object keys were inserted in a different order. */
export function stableStringify(value: unknown): string {
  if (value === undefined) return 'undefined';
  if (value === null || typeof value !== 'object') return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(stableStringify).join(',')}]`;
  const obj = value as JsonObject;
  const keys = Object.keys(obj).sort();
  return `{${keys.map(key => `${JSON.stringify(key)}:${stableStringify(obj[key])}`).join(',')}}`;
}

export function configsEqual(a: unknown, b: unknown): boolean {
  return stableStringify(a) === stableStringify(b);
}

function buildKeyedArray(items: unknown[], path: ConfigPath): Map<string, { item: unknown; index: number }> | null {
  if (items.length === 0) return null;
  const last = path[path.length - 1];
  const keyFor = (item: unknown): string | null => {
    if (!isPlainObject(item)) return null;
    if (last === 'datasets') {
      return typeof item.folder_path === 'string' && item.folder_path ? item.folder_path : null;
    }
    for (const candidate of ['name', 'type', 'id', 'path', 'trigger']) {
      const value = item[candidate];
      if (typeof value === 'string' && value) return value;
    }
    return null;
  };

  const map = new Map<string, { item: unknown; index: number }>();
  for (let index = 0; index < items.length; index += 1) {
    const key = keyFor(items[index]);
    if (key === null || map.has(key)) return null;
    map.set(key, { item: items[index], index });
  }
  return map;
}

function diffPrimitiveArray(a: unknown[], b: unknown[], path: ConfigPath, out: ConfigChange[]) {
  const count = (items: unknown[]) => {
    const counts = new Map<string, { value: unknown; count: number }>();
    for (const item of items) {
      const key = stableStringify(item);
      const existing = counts.get(key);
      if (existing) existing.count += 1;
      else counts.set(key, { value: item, count: 1 });
    }
    return counts;
  };

  const before = count(a);
  const after = count(b);

  for (const [key, entry] of before) {
    const afterEntry = after.get(key);
    const extra = entry.count - (afterEntry?.count ?? 0);
    for (let i = 0; i < extra; i += 1) {
      out.push({ kind: 'removed', path, before: entry.value, label: String(entry.value) });
    }
  }
  for (const [key, entry] of after) {
    const beforeEntry = before.get(key);
    const extra = entry.count - (beforeEntry?.count ?? 0);
    for (let i = 0; i < extra; i += 1) {
      out.push({ kind: 'added', path, after: entry.value, label: String(entry.value) });
    }
  }
}

function diffArray(a: unknown[], b: unknown[], path: ConfigPath, out: ConfigChange[]) {
  if (a.every(isPrimitive) && b.every(isPrimitive)) {
    diffPrimitiveArray(a, b, path, out);
    return;
  }

  const keyedBefore = buildKeyedArray(a, path);
  const keyedAfter = buildKeyedArray(b, path);

  if (keyedBefore && keyedAfter) {
    for (const [key, entry] of keyedBefore) {
      if (!keyedAfter.has(key)) {
        out.push({ kind: 'removed', path, before: entry.item, itemKey: key });
      }
    }
    for (const [key, entry] of keyedAfter) {
      if (!keyedBefore.has(key)) {
        out.push({ kind: 'added', path, after: entry.item, itemKey: key });
      }
    }
    for (const [key, entry] of keyedAfter) {
      const previous = keyedBefore.get(key);
      if (previous) walk(previous.item, entry.item, [...path, entry.index], out);
    }
    return;
  }

  const length = Math.max(a.length, b.length);
  for (let index = 0; index < length; index += 1) {
    if (index >= a.length) {
      out.push({ kind: 'added', path: [...path, index], after: b[index] });
    } else if (index >= b.length) {
      out.push({ kind: 'removed', path: [...path, index], before: a[index] });
    } else {
      walk(a[index], b[index], [...path, index], out);
    }
  }
}

function walk(before: unknown, after: unknown, path: ConfigPath, out: ConfigChange[]) {
  if (Object.is(before, after)) return;

  if (Array.isArray(before) && Array.isArray(after)) {
    diffArray(before, after, path, out);
    return;
  }

  if (isPlainObject(before) && isPlainObject(after)) {
    for (const key of Object.keys(before)) {
      if (!(key in after)) {
        out.push({ kind: 'removed', path: [...path, key], before: before[key] });
      }
    }
    for (const key of Object.keys(after)) {
      if (!(key in before)) {
        out.push({ kind: 'added', path: [...path, key], after: after[key] });
      }
    }
    for (const key of Object.keys(after)) {
      if (key in before) walk(before[key], after[key], [...path, key], out);
    }
    return;
  }

  out.push({ kind: 'changed', path, before, after });
}

export function diffConfigs(before: unknown, after: unknown): ConfigChange[] {
  const changes: ConfigChange[] = [];
  walk(before, after, [], changes);
  return changes;
}

export function getAtPath(root: unknown, path: ConfigPath): unknown {
  let current = root;
  for (const segment of path) {
    if (current === null || typeof current !== 'object') return undefined;
    current = (current as Record<string | number, unknown>)[segment];
  }
  return current;
}

export function formatConfigPath(path: ConfigPath): string {
  let out = '';
  for (const segment of path) {
    if (typeof segment === 'number') {
      out += `[${segment}]`;
    } else {
      out += out ? `.${segment}` : segment;
    }
  }
  return out;
}

export function formatConfigValue(value: unknown, maxLength = 90): string {
  if (value === undefined) return 'undefined';
  if (value === null) return 'null';
  if (typeof value === 'string') {
    const text = value.length > maxLength ? `${value.slice(0, maxLength - 1)}…` : value;
    return `"${text}"`;
  }
  if (typeof value === 'number' || typeof value === 'boolean') return String(value);
  let serialized: string;
  try {
    serialized = JSON.stringify(value);
  } catch {
    serialized = String(value);
  }
  return serialized.length > maxLength ? `${serialized.slice(0, maxLength - 1)}…` : serialized;
}
