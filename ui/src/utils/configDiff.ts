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
  /** Index of an added/removed item in its array. */
  itemIndex?: number;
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

interface DatasetEntry {
  item: unknown;
  index: number;
  key: string | null;
}

interface DatasetMatch {
  before: DatasetEntry;
  after: DatasetEntry;
}

/** Datasets can be written with either key, and older configs often keep a
 *  relative path where the saved config has an absolute one. Normalizing the
 *  separators lets those compare as the same dataset instead of a remove/add. */
function normalizeDatasetPath(value: unknown): string | null {
  const normalize = (part: string) => part.trim().replace(/\\/g, '/').replace(/\/+$/, '');
  if (typeof value === 'string') {
    const normalized = normalize(value);
    return normalized || null;
  }
  if (Array.isArray(value)) {
    const parts = value
      .filter((part): part is string => typeof part === 'string')
      .map(normalize)
      .filter(Boolean);
    return parts.length > 0 ? parts.join('|') : null;
  }
  return null;
}

function datasetIdentity(item: unknown): string | null {
  if (!isPlainObject(item)) return null;
  for (const candidate of ['folder_path', 'dataset_path']) {
    const identity = normalizeDatasetPath(item[candidate]);
    if (identity) return identity;
  }
  return null;
}

function datasetBasename(key: string): string {
  const parts = key.split('|')[0].split('/').filter(Boolean);
  return parts[parts.length - 1] ?? key;
}

function datasetSimilarity(before: unknown, after: unknown): number {
  if (!isPlainObject(before) || !isPlainObject(after)) return 0;
  const keys = new Set([...Object.keys(before), ...Object.keys(after)]);
  if (keys.size === 0) return 0;

  let equal = 0;
  let compared = 0;
  for (const key of keys) {
    // The path is what may have changed; comparing it would make a rename look
    // less like the same dataset and hide the settings that did not change.
    if (key === 'folder_path' || key === 'dataset_path') continue;
    compared += 1;
    if (stableStringify(before[key]) === stableStringify(after[key])) equal += 1;
  }
  return compared === 0 ? 1 : equal / compared;
}

function pairDatasetEntries(
  beforeGroup: DatasetEntry[],
  afterGroup: DatasetEntry[],
  matches: DatasetMatch[],
  usedBefore: Set<number>,
  usedAfter: Set<number>,
) {
  const remainingBefore = beforeGroup.filter(entry => !usedBefore.has(entry.index));
  const remainingAfter = afterGroup.filter(entry => !usedAfter.has(entry.index));

  while (remainingBefore.length > 0 && remainingAfter.length > 0) {
    let bestBefore = 0;
    let bestAfter = 0;
    let bestScore = -1;

    for (let i = 0; i < remainingBefore.length; i += 1) {
      for (let j = 0; j < remainingAfter.length; j += 1) {
        const score = datasetSimilarity(remainingBefore[i].item, remainingAfter[j].item);
        if (score > bestScore) {
          bestScore = score;
          bestBefore = i;
          bestAfter = j;
        }
      }
    }

    const before = remainingBefore.splice(bestBefore, 1)[0];
    const after = remainingAfter.splice(bestAfter, 1)[0];
    usedBefore.add(before.index);
    usedAfter.add(after.index);
    matches.push({ before, after });
  }
}

function diffDatasetArray(a: unknown[], b: unknown[], path: ConfigPath, out: ConfigChange[]) {
  const beforeEntries: DatasetEntry[] = a.map((item, index) => ({ item, index, key: datasetIdentity(item) }));
  const afterEntries: DatasetEntry[] = b.map((item, index) => ({ item, index, key: datasetIdentity(item) }));
  const usedBefore = new Set<number>();
  const usedAfter = new Set<number>();
  const matches: DatasetMatch[] = [];

  const beforeByKey = new Map<string, DatasetEntry[]>();
  const afterByKey = new Map<string, DatasetEntry[]>();
  for (const entry of beforeEntries) {
    if (!entry.key) continue;
    const group = beforeByKey.get(entry.key) ?? [];
    group.push(entry);
    beforeByKey.set(entry.key, group);
  }
  for (const entry of afterEntries) {
    if (!entry.key) continue;
    const group = afterByKey.get(entry.key) ?? [];
    group.push(entry);
    afterByKey.set(entry.key, group);
  }

  // Exact paths first. When a folder appears more than once, pair the closest
  // settings rather than blindly pairing by position.
  for (const [key, beforeGroup] of beforeByKey) {
    const afterGroup = afterByKey.get(key);
    if (!afterGroup) continue;
    if (beforeGroup.length === 1 && afterGroup.length === 1) {
      usedBefore.add(beforeGroup[0].index);
      usedAfter.add(afterGroup[0].index);
      matches.push({ before: beforeGroup[0], after: afterGroup[0] });
    } else {
      pairDatasetEntries(beforeGroup, afterGroup, matches, usedBefore, usedAfter);
    }
  }

  // The same dataset may be stored under a different root (host/container,
  // moved training folder). A unique basename is a strong enough signal.
  const beforeByBase = new Map<string, DatasetEntry[]>();
  const afterByBase = new Map<string, DatasetEntry[]>();
  for (const entry of beforeEntries) {
    if (usedBefore.has(entry.index) || !entry.key) continue;
    const base = datasetBasename(entry.key);
    const group = beforeByBase.get(base) ?? [];
    group.push(entry);
    beforeByBase.set(base, group);
  }
  for (const entry of afterEntries) {
    if (usedAfter.has(entry.index) || !entry.key) continue;
    const base = datasetBasename(entry.key);
    const group = afterByBase.get(base) ?? [];
    group.push(entry);
    afterByBase.set(base, group);
  }
  for (const [base, beforeGroup] of beforeByBase) {
    const afterGroup = afterByBase.get(base);
    if (!afterGroup || beforeGroup.length !== 1 || afterGroup.length !== 1) continue;
    usedBefore.add(beforeGroup[0].index);
    usedAfter.add(afterGroup[0].index);
    matches.push({ before: beforeGroup[0], after: afterGroup[0] });
  }

  // Finally, treat the remaining entries in the same slot as the same dataset.
  // This turns a changed Target Dataset into an edit that still compares its
  // settings, instead of a delete followed by an insert.
  const afterByIndex = new Map<number, DatasetEntry>();
  for (const entry of afterEntries) {
    if (!usedAfter.has(entry.index)) afterByIndex.set(entry.index, entry);
  }
  for (const before of beforeEntries) {
    if (usedBefore.has(before.index)) continue;
    const after = afterByIndex.get(before.index);
    if (!after || usedAfter.has(after.index)) continue;
    usedBefore.add(before.index);
    usedAfter.add(after.index);
    matches.push({ before, after });
  }

  for (const entry of beforeEntries) {
    if (usedBefore.has(entry.index)) continue;
    out.push({
      kind: 'removed',
      path,
      before: entry.item,
      itemKey: entry.key ?? undefined,
      itemIndex: entry.index,
    });
  }
  for (const entry of afterEntries) {
    if (usedAfter.has(entry.index)) continue;
    out.push({
      kind: 'added',
      path,
      after: entry.item,
      itemKey: entry.key ?? undefined,
      itemIndex: entry.index,
    });
  }

  matches.sort((a, b) => a.after.index - b.after.index || a.before.index - b.before.index);
  for (const match of matches) {
    walk(match.before.item, match.after.item, [...path, match.after.index], out);
  }
}

function diffArray(a: unknown[], b: unknown[], path: ConfigPath, out: ConfigChange[]) {
  if (a.every(isPrimitive) && b.every(isPrimitive)) {
    diffPrimitiveArray(a, b, path, out);
    return;
  }

  if (path[path.length - 1] === 'datasets') {
    diffDatasetArray(a, b, path, out);
    return;
  }

  const keyedBefore = buildKeyedArray(a, path);
  const keyedAfter = buildKeyedArray(b, path);

  if (keyedBefore && keyedAfter) {
    for (const [key, entry] of keyedBefore) {
      if (!keyedAfter.has(key)) {
        out.push({ kind: 'removed', path, before: entry.item, itemKey: key, itemIndex: entry.index });
      }
    }
    for (const [key, entry] of keyedAfter) {
      if (!keyedBefore.has(key)) {
        out.push({ kind: 'added', path, after: entry.item, itemKey: key, itemIndex: entry.index });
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
      out.push({ kind: 'added', path: [...path, index], after: b[index], itemIndex: index });
    } else if (index >= b.length) {
      out.push({ kind: 'removed', path: [...path, index], before: a[index], itemIndex: index });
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
