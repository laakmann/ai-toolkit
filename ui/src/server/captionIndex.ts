import fs from 'fs';
import path from 'path';
import { captionPreview, flattenCaptionText } from '@/helpers/captionText';
import { readImageSize } from '@/server/imageDimensions';

export type CaptionSearchScope = 'both' | 'prompt' | 'filename';

export interface IndexedDataset {
  name: string;
  path: string;
  caption_ext: string;
}

export interface IndexedImage {
  path: string;
  filename: string;
  dataset: string;
  width: number | null;
  height: number | null;
  caption_ext: string;
  caption_preview: string;
  filename_text: string;
  prompt_text: string;
}

const IMAGE_EXTENSIONS = new Set(['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.gif']);
const CAPTION_FALLBACKS = ['txt', 'json', 'caption'];
const CACHE_TTL_MS = 60_000;
const IO_LIMIT = 12;

interface CacheEntry {
  images: IndexedImage[];
  expiresAt: number;
  builtAt: number;
}

const indexCache = new Map<string, CacheEntry>();

const withLimit = <T>(limit: number, tasks: (() => Promise<T>)[]): Promise<T[]> => {
  const results: T[] = new Array(tasks.length);
  let next = 0;
  const workers = new Array(Math.min(limit, tasks.length || 1)).fill(null).map(async () => {
    while (next < tasks.length) {
      const index = next++;
      results[index] = await tasks[index]();
    }
  });
  return Promise.all(workers).then(() => results);
};

const walkImages = async (root: string): Promise<string[]> => {
  const out: string[] = [];
  const walk = async (dir: string): Promise<void> => {
    let entries: fs.Dirent[];
    try {
      entries = await fs.promises.readdir(dir, { withFileTypes: true });
    } catch {
      return;
    }
    const subdirs: string[] = [];
    for (const entry of entries) {
      if (entry.name.startsWith('.')) continue;
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        if (entry.name === '_controls') continue;
        subdirs.push(full);
      } else if (entry.isFile() && IMAGE_EXTENSIONS.has(path.extname(entry.name).toLowerCase())) {
        out.push(full);
      }
    }
    await Promise.all(subdirs.map(walk));
  };
  await walk(root);
  return out;
};

const readCaption = async (
  imagePath: string,
  preferredExt: string,
): Promise<{ text: string; ext: string } | null> => {
  const stem = imagePath.replace(/\.[^/.]+$/, '');
  const candidates = [preferredExt, ...CAPTION_FALLBACKS.filter(ext => ext !== preferredExt)];
  for (const ext of candidates) {
    try {
      const text = await fs.promises.readFile(`${stem}.${ext}`, 'utf8');
      return { text, ext };
    } catch {
      // try the next caption extension
    }
  }
  return null;
};

const buildIndex = async (dataset: IndexedDataset): Promise<IndexedImage[]> => {
  let paths: string[];
  try {
    paths = await walkImages(dataset.path);
  } catch {
    return [];
  }
  paths.sort((a, b) => a.localeCompare(b));

  const tasks = paths.map(filePath => async (): Promise<IndexedImage> => {
    const filename = path.basename(filePath);
    const caption = await readCaption(filePath, dataset.caption_ext);
    const dims = await readImageSize(filePath);
    const flat = caption ? flattenCaptionText(caption.text) : '';
    return {
      path: filePath,
      filename,
      dataset: dataset.name,
      width: dims?.width ?? null,
      height: dims?.height ?? null,
      caption_ext: caption?.ext ?? dataset.caption_ext,
      caption_preview: captionPreview(flat),
      filename_text: filename.toLowerCase(),
      prompt_text: flat.toLowerCase(),
    };
  });

  return withLimit(IO_LIMIT, tasks);
};

const cacheKey = (dataset: IndexedDataset) => `${path.resolve(dataset.path)}\n${dataset.caption_ext}`;

export const getCaptionIndex = async (dataset: IndexedDataset, refresh = false): Promise<IndexedImage[]> => {
  const key = cacheKey(dataset);
  const now = Date.now();
  if (!refresh) {
    const hit = indexCache.get(key);
    if (hit && hit.expiresAt > now) return hit.images;
  }
  const images = await buildIndex(dataset);
  indexCache.set(key, { images, expiresAt: now + CACHE_TTL_MS, builtAt: now });
  return images;
};

/** Drop the index for one dataset path, or the whole cache. */
export const invalidateCaptionIndex = (rootDir?: string): void => {
  if (!rootDir) {
    indexCache.clear();
    return;
  }
  const normalized = path.resolve(rootDir);
  for (const key of Array.from(indexCache.keys())) {
    if (key.startsWith(`${normalized}\n`)) indexCache.delete(key);
  }
};

export const searchCaptionIndex = (
  images: readonly IndexedImage[],
  query: string,
  scope: CaptionSearchScope = 'both',
): IndexedImage[] => {
  const terms = query
    .trim()
    .toLowerCase()
    .split(/\s+/)
    .filter(Boolean);
  if (terms.length === 0) return [...images];
  return images.filter(image => {
    let haystack = '';
    if (scope === 'filename') haystack = image.filename_text;
    else if (scope === 'prompt') haystack = image.prompt_text;
    else haystack = `${image.filename_text}\n${image.prompt_text}`;
    return terms.every(term => haystack.includes(term));
  });
};

/** Most recently built index timestamp, for a small "indexed …" hint. */
export const captionIndexBuiltAt = (dataset: IndexedDataset): number | null =>
  indexCache.get(cacheKey(dataset))?.builtAt ?? null;
