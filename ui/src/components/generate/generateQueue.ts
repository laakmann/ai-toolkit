/**
 * The Generate page queue is client-side and browser-persisted: a queued item
 * is an immutable snapshot of the request as it was when the user clicked
 * Generate. Editing the form afterwards must never change work already queued.
 *
 * Keeping the pure parts here makes the status transitions testable without a
 * DOM or an inference engine.
 */

export type GenerateQueueStatus = 'pending' | 'running' | 'error' | 'interrupted';

export interface GenerateQueueItem {
  id: string;
  createdAt: number;
  status: GenerateQueueStatus;
  /** Architecture used for the display label and the engine fallback. */
  arch: string;
  /** Prompt copy for the queue row (also present in `sample`). */
  prompt: string;
  /** Full model request snapshot, including arch and active LoRAs. */
  model: Record<string, any>;
  /** Full sample request snapshot, including the resolved seed. */
  sample: Record<string, any>;
  error?: string;
  /** Engine request id once the item starts. */
  requestId?: string;
}

export interface GenerateQueueSnapshot {
  arch: string;
  prompt: string;
  model: Record<string, any>;
  sample: Record<string, any>;
}

export interface QueueCounts {
  pending: number;
  running: number;
  error: number;
  interrupted: number;
  /** pending + running */
  active: number;
  total: number;
}

export const GENERATE_QUEUE_KEY = 'aitk_generate_queue_v1';
export const MAX_QUEUE_ITEMS = 100;

type StorageLike = {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
};

const browserStorage = (): StorageLike | null => {
  if (typeof window === 'undefined') return null;
  try {
    return window.localStorage;
  } catch {
    return null;
  }
};

let idCounter = 0;

const makeId = (): string => {
  const cryptoObj = typeof globalThis !== 'undefined' ? (globalThis as any).crypto : null;
  if (cryptoObj && typeof cryptoObj.randomUUID === 'function') return cryptoObj.randomUUID();
  // Deterministic enough for a local queue key; collisions are harmless here.
  idCounter += 1;
  return `q-${Date.now().toString(36)}-${idCounter.toString(36)}`;
};

/** Create a snapshot item. The caller owns persistence. */
export const createQueueItem = (
  snapshot: GenerateQueueSnapshot,
  options: { id?: string; now?: number } = {},
): GenerateQueueItem => ({
  id: options.id || makeId(),
  createdAt: options.now ?? Date.now(),
  status: 'pending',
  arch: snapshot.arch,
  prompt: snapshot.prompt,
  // Deep-copy simple JSON data so later form edits cannot mutate the snapshot.
  model: JSON.parse(JSON.stringify(snapshot.model || {})),
  sample: JSON.parse(JSON.stringify(snapshot.sample || {})),
});

const isQueueStatus = (value: unknown): value is GenerateQueueStatus =>
  value === 'pending' || value === 'running' || value === 'error' || value === 'interrupted';

const isPlainObject = (value: unknown): value is Record<string, any> =>
  !!value && typeof value === 'object' && !Array.isArray(value);

/** Rehydrate a stored queue, dropping malformed rows and never duplicating a run. */
export const parseQueue = (raw: string | null): GenerateQueueItem[] => {
  if (!raw) return [];
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return [];
  }
  if (!Array.isArray(parsed)) return [];
  const items: GenerateQueueItem[] = [];
  for (const value of parsed) {
    if (!isPlainObject(value)) continue;
    if (typeof value.id !== 'string' || !value.id) continue;
    if (typeof value.arch !== 'string' || !isPlainObject(value.model) || !isPlainObject(value.sample)) continue;
    if (!isQueueStatus(value.status)) continue;
    items.push({
      id: value.id,
      createdAt: typeof value.createdAt === 'number' ? value.createdAt : 0,
      status: value.status === 'running' ? 'interrupted' : value.status,
      arch: value.arch,
      prompt: typeof value.prompt === 'string' ? value.prompt : '',
      model: value.model,
      sample: value.sample,
      error: typeof value.error === 'string' ? value.error : undefined,
      requestId: typeof value.requestId === 'string' ? value.requestId : undefined,
    });
  }
  return items.slice(-MAX_QUEUE_ITEMS);
};

export const loadQueue = (storage: StorageLike | null = browserStorage()): GenerateQueueItem[] => {
  try {
    return parseQueue(storage?.getItem(GENERATE_QUEUE_KEY) ?? null);
  } catch {
    return [];
  }
};

export const saveQueue = (queue: GenerateQueueItem[], storage: StorageLike | null = browserStorage()): void => {
  try {
    storage?.setItem(GENERATE_QUEUE_KEY, JSON.stringify(queue.slice(-MAX_QUEUE_ITEMS)));
  } catch {
    // storage full or unavailable: the in-memory queue still works
  }
};

export const appendQueueItem = (queue: GenerateQueueItem[], item: GenerateQueueItem): GenerateQueueItem[] =>
  [...queue, item].slice(-MAX_QUEUE_ITEMS);

export const patchQueueItem = (
  queue: GenerateQueueItem[],
  id: string,
  patch: Partial<Omit<GenerateQueueItem, 'id' | 'createdAt'>>,
): GenerateQueueItem[] => queue.map(item => (item.id === id ? { ...item, ...patch } : item));

export const dropQueueItem = (queue: GenerateQueueItem[], id: string): GenerateQueueItem[] =>
  queue.filter(item => item.id !== id);

/** First item that should run next. Interrupted/error rows wait for a retry. */
export const nextPendingQueueItem = (queue: GenerateQueueItem[]): GenerateQueueItem | null =>
  queue.find(item => item.status === 'pending') || null;

export const queueCounts = (queue: GenerateQueueItem[]): QueueCounts => {
  const counts: QueueCounts = { pending: 0, running: 0, error: 0, interrupted: 0, active: 0, total: queue.length };
  for (const item of queue) {
    counts[item.status] += 1;
  }
  counts.active = counts.pending + counts.running;
  return counts;
};
