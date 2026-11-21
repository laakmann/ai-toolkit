import { NextResponse } from 'next/server';
import path from 'path';
import zlib from 'zlib';
import { promisify } from 'util';
import prisma from '@/server/prisma';
import { getDatasetsRoot } from '@/server/settings';
import { getJobDatasets, parseJobConfig } from '@/server/evaluationContext';
import { contextDataset, resolveEvaluationRef } from '@/server/evaluationContexts';
import {
  getCaptionIndex,
  searchCaptionIndex,
  type CaptionSearchScope,
  type IndexedDataset,
} from '@/server/captionIndex';

const brotliCompress = promisify(zlib.brotliCompress);
const gzipCompress = promisify(zlib.gzip);

export const dynamic = 'force-dynamic';

const isUnder = (candidate: string, root: string): boolean => {
  const resolved = path.resolve(candidate);
  return resolved === root || resolved.startsWith(root + path.sep);
};

const resolveDatasets = async (body: any): Promise<IndexedDataset[]> => {
  const requested: string[] = Array.isArray(body?.datasets)
    ? body.datasets.filter((name: unknown): name is string => typeof name === 'string' && name.trim() !== '')
    : [];

  if (body?.jobId) {
    const resolved = await resolveEvaluationRef(String(body.jobId));
    if (!resolved) return [];
    if (resolved.kind === 'dataset' && resolved.context) {
      const entry = await contextDataset(resolved.context);
      return entry.exists && !entry.outside_root
        ? [{ name: entry.name, path: entry.path, caption_ext: entry.caption_ext }]
        : [];
    }
    const job = await prisma.job.findUnique({ where: { id: String(body.jobId) } });
    if (!job) return [];
    const entries = await getJobDatasets(parseJobConfig(job.job_config));
    return entries
      .filter(entry => !entry.outside_root && entry.exists)
      .filter(entry => requested.length === 0 || requested.includes(entry.name))
      .map(entry => ({ name: entry.name, path: entry.path, caption_ext: entry.caption_ext }));
  }

  const root = path.resolve(await getDatasetsRoot());
  return requested
    .map(name => {
      const resolved = path.resolve(root, name);
      if (!isUnder(resolved, root) || resolved === root) return null;
      return { name, path: resolved, caption_ext: 'txt' };
    })
    .filter((entry): entry is IndexedDataset => entry !== null);
};

export async function POST(request: Request) {
  let body: any;
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ error: 'Invalid JSON body' }, { status: 400 });
  }

  const datasets = await resolveDatasets(body);
  if (datasets.length === 0) {
    return NextResponse.json({ error: 'No readable datasets selected' }, { status: 400 });
  }

  const refresh = body?.refresh === true;
  const lists = await Promise.all(datasets.map(dataset => getCaptionIndex(dataset, refresh)));
  const seen = new Set<string>();
  const merged = lists.flat().filter(image => {
    if (seen.has(image.path)) return false;
    seen.add(image.path);
    return true;
  });

  const query = typeof body?.query === 'string' ? body.query : '';
  const rawScope = typeof body?.scope === 'string' ? body.scope : 'both';
  const scope: CaptionSearchScope =
    rawScope === 'prompt' || rawScope === 'filename' ? rawScope : 'both';
  const images = searchCaptionIndex(merged, query, scope);

  const payload = JSON.stringify({
    total: images.length,
    scanned: merged.length,
    datasets: datasets.map(dataset => ({ name: dataset.name, path: dataset.path })),
    images,
  });
  const acceptEncoding = request.headers.get('accept-encoding') ?? '';
  if (/\bbr\b/.test(acceptEncoding)) {
    const compressed = await brotliCompress(payload);
    return new NextResponse(compressed as any, {
      headers: { 'Content-Type': 'application/json', 'Content-Encoding': 'br' },
    });
  }
  if (/\bgzip\b/.test(acceptEncoding)) {
    const compressed = await gzipCompress(payload);
    return new NextResponse(compressed as any, {
      headers: { 'Content-Type': 'application/json', 'Content-Encoding': 'gzip' },
    });
  }
  return new NextResponse(payload, { headers: { 'Content-Type': 'application/json' } });
}
