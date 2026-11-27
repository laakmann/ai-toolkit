import fs from 'fs';
import type { Dirent, Stats } from 'fs';
import path from 'path';
import type { JobStorage } from '../types';

/**
 * Disk usage for a job folder.
 *
 * Checkpoints are model files anywhere in the folder. Sample output is
 * everything under the top-level directories training and inference write
 * media into. `total` is the sum of those two, so the overview can present
 * three numbers that add up; logs, configs, and README files are ignored.
 */

const CHECKPOINT_EXTENSIONS = new Set(['.safetensors', '.pt', '.pth', '.ckpt', '.bin']);
const SAMPLE_DIRS = new Set(['samples', 'samples_batch', 'previews', 'outputs']);
const DIFFUSERS_SUFFIX = '_diffusers';

const STORAGE_CACHE_MS = 30_000;
const SCAN_CONCURRENCY = 4;
const STAT_CHUNK = 32;

function createLimiter(limit: number) {
  let active = 0;
  const waiting: (() => void)[] = [];

  return <T>(fn: () => Promise<T>): Promise<T> =>
    new Promise<T>((resolve, reject) => {
      const run = () => {
        active += 1;
        Promise.resolve()
          .then(fn)
          .then(resolve, reject)
          .finally(() => {
            active -= 1;
            waiting.shift()?.();
          });
      };

      if (active < limit) run();
      else waiting.push(run);
    });
}

const scanLimit = createLimiter(SCAN_CONCURRENCY);

const emptyStorage = (exists: boolean): JobStorage => ({
  exists,
  checkpoints_bytes: 0,
  samples_bytes: 0,
  total_bytes: 0,
});

/**
 * Walk a job folder and sum checkpoint and sample-output bytes.
 *
 * Only files that can contribute to either category are stat'ed, so a folder
 * full of logs and configs does not pay for stat calls it will never count.
 */
export async function collectJobStorage(jobFolder: string): Promise<JobStorage> {
  let rootStat: Stats;
  try {
    rootStat = await fs.promises.stat(jobFolder);
  } catch {
    return emptyStorage(false);
  }
  if (!rootStat.isDirectory()) return emptyStorage(false);

  const stats = emptyStorage(true);
  const files: { fullPath: string; isSample: boolean }[] = [];

  async function walk(dir: string, top: string | null): Promise<void> {
    let entries: Dirent[];
    try {
      entries = await fs.promises.readdir(dir, { withFileTypes: true });
    } catch {
      // An unreadable subfolder should not hide the rest of the job.
      return;
    }

    const subdirs: { path: string; top: string }[] = [];
    for (const entry of entries) {
      const fullPath = path.join(dir, entry.name);
      const childTop = top ?? entry.name;

      if (entry.isDirectory()) {
        subdirs.push({ path: fullPath, top: childTop });
        continue;
      }
      if (!entry.isFile()) continue;

      const isSample = SAMPLE_DIRS.has(childTop);
      const isCheckpointDir = childTop.endsWith(DIFFUSERS_SUFFIX);
      const isCheckpoint = isCheckpointDir || CHECKPOINT_EXTENSIONS.has(path.extname(entry.name).toLowerCase());
      if (isSample || isCheckpoint) {
        files.push({ fullPath, isSample });
      }
    }

    await Promise.all(subdirs.map(subdir => walk(subdir.path, subdir.top)));
  }

  await walk(jobFolder, null);

  for (let i = 0; i < files.length; i += STAT_CHUNK) {
    await Promise.all(
      files.slice(i, i + STAT_CHUNK).map(async file => {
        let size = 0;
        try {
          size = (await fs.promises.stat(file.fullPath)).size;
        } catch {
          // File was removed between readdir and stat.
          return;
        }

        if (file.isSample) {
          stats.samples_bytes += size;
        } else {
          stats.checkpoints_bytes += size;
        }
      }),
    );
  }

  stats.total_bytes = stats.checkpoints_bytes + stats.samples_bytes;
  return stats;
}

type CacheEntry = { promise: Promise<JobStorage>; timestamp: number };
const storageCache = new Map<string, CacheEntry>();

/**
 * Cached folder-size lookup. The queue polls every few seconds, but checkpoint
 * and sample folders change slowly enough that a 30 second cache keeps the
 * disk walk cheap without making the numbers feel stale.
 */
export async function getJobStorage(jobFolder: string): Promise<JobStorage> {
  const folder = path.resolve(jobFolder);
  const now = Date.now();
  const hit = storageCache.get(folder);
  if (hit && now - hit.timestamp < STORAGE_CACHE_MS) return hit.promise;

  const promise = scanLimit(() => collectJobStorage(folder));
  storageCache.set(folder, { promise, timestamp: now });
  promise.catch(() => {
    if (storageCache.get(folder)?.promise === promise) storageCache.delete(folder);
  });
  return promise;
}

/** Drop one folder's cached size, or the whole cache when no folder is given. */
export function invalidateJobStorage(jobFolder?: string): void {
  if (!jobFolder) {
    storageCache.clear();
    return;
  }
  storageCache.delete(path.resolve(jobFolder));
}
