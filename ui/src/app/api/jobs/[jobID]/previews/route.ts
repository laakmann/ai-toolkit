import { NextRequest, NextResponse } from 'next/server';
import path from 'path';
import fs from 'fs';
import prisma from '@/server/prisma';
import { getTrainingFolder } from '@/server/settings';
import { encodeFilePathForUrl } from '@/utils/basic';

/**
 * Persisted sample previews.
 *
 * A preview is an inference-engine render of one prompt, saved under the
 * training job (not in `samples/`) so it never joins the training grid:
 *
 *   <jobFolder>/previews/<preview_id>/<sample-or-index>.<ext>
 *   <jobFolder>/previews/<preview_id>/metadata.json
 *
 * The engine owns its own `outputs/` folder, so POST copies from there instead
 * of allowing an arbitrary source path.
 */

const PREVIEWS_DIR = 'previews';

const safeSegment = (value: string, fallback: string): string => {
  const cleaned = value.replace(/[^A-Za-z0-9._-]+/g, '_').replace(/^\.+/, '');
  return cleaned || fallback;
};

const metadataFor = (previewDir: string) => path.join(previewDir, 'metadata.json');

const readPreview = async (previewDir: string): Promise<any | null> => {
  try {
    const raw = await fs.promises.readFile(metadataFor(previewDir), 'utf8');
    const metadata = JSON.parse(raw);
    if (!metadata || typeof metadata !== 'object') return null;
    return metadata;
  } catch {
    return null;
  }
};

export async function GET(_request: NextRequest, { params }: { params: Promise<{ jobID: string }> }) {
  const { jobID } = await params;
  const job = await prisma.job.findUnique({ where: { id: jobID } });
  if (!job) return NextResponse.json({ error: 'Job not found' }, { status: 404 });

  const previewsRoot = path.join(await getTrainingFolder(), job.name, PREVIEWS_DIR);
  let entries: string[];
  try {
    entries = (await fs.promises.readdir(previewsRoot, { withFileTypes: true }))
      .filter(entry => entry.isDirectory())
      .map(entry => entry.name);
  } catch {
    return NextResponse.json({ previews: [] });
  }

  const previews = [];
  for (const id of entries) {
    const metadata = await readPreview(path.join(previewsRoot, id));
    if (!metadata?.path) continue;
    previews.push({
      ...metadata,
      id: metadata.id || id,
      url: `/api/img/${encodeFilePathForUrl(metadata.path)}`,
    });
  }
  previews.sort((a, b) => String(b.created_at || b.id).localeCompare(String(a.created_at || a.id)));
  return NextResponse.json({ previews });
}

export async function POST(request: NextRequest, { params }: { params: Promise<{ jobID: string }> }) {
  const { jobID } = await params;
  let body: any;
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ error: 'Invalid JSON body' }, { status: 400 });
  }

  const sourcePath = typeof body?.sourcePath === 'string' ? body.sourcePath : '';
  if (!sourcePath) return NextResponse.json({ error: 'sourcePath is required' }, { status: 400 });

  const job = await prisma.job.findUnique({ where: { id: jobID } });
  if (!job) return NextResponse.json({ error: 'Job not found' }, { status: 404 });

  const trainingFolder = path.resolve(await getTrainingFolder());
  const inferenceJobs = await prisma.job.findMany({
    where: { job_type: 'inference' },
    select: { name: true },
  });
  // The engine publishes its actual output folder in engine.json; a custom
  // `engine.output_folder` would otherwise make a valid path look foreign.
  const outputRoots: string[] = [];
  for (const inferenceJob of inferenceJobs) {
    const jobFolder = path.join(trainingFolder, inferenceJob.name);
    let outputRoot = path.join(jobFolder, 'outputs');
    try {
      const endpoint = JSON.parse(await fs.promises.readFile(path.join(jobFolder, 'engine.json'), 'utf8'));
      if (typeof endpoint?.output_folder === 'string' && endpoint.output_folder) {
        outputRoot = endpoint.output_folder;
      }
    } catch {
      // no engine running, or it never published: the default layout applies
    }
    outputRoots.push(path.resolve(outputRoot));
  }

  const resolvedSource = path.resolve(sourcePath);
  const allowedRoot = outputRoots.find(root => resolvedSource.startsWith(root + path.sep));
  if (!allowedRoot) {
    return NextResponse.json(
      { error: 'sourcePath must be a file produced by the inference engine' },
      { status: 400 },
    );
  }

  let sourceStat: fs.Stats;
  try {
    sourceStat = await fs.promises.stat(resolvedSource);
  } catch {
    return NextResponse.json({ error: 'sourcePath does not exist' }, { status: 400 });
  }
  if (!sourceStat.isFile()) {
    return NextResponse.json({ error: 'sourcePath must be a file' }, { status: 400 });
  }

  const ext = path.extname(resolvedSource).toLowerCase() || '.png';
  const sampleKey = safeSegment(
    typeof body.sampleId === 'string' && body.sampleId.trim() !== ''
      ? body.sampleId
      : typeof body.index === 'number'
        ? `index_${body.index}`
        : 'sample',
    'sample',
  );

  const previewsRoot = path.join(trainingFolder, job.name, PREVIEWS_DIR);
  const baseId = `${Date.now()}_${sampleKey}`;
  let previewId = baseId;
  let previewDir = path.join(previewsRoot, previewId);
  for (let suffix = 1; ; suffix++) {
    try {
      await fs.promises.access(previewDir);
      previewId = `${baseId}_${suffix}`;
      previewDir = path.join(previewsRoot, previewId);
    } catch {
      break;
    }
  }

  const destPath = path.join(previewDir, `${sampleKey}${ext}`);
  const metadata = {
    id: previewId,
    job_id: jobID,
    sample_id: typeof body.sampleId === 'string' ? body.sampleId : null,
    index: typeof body.index === 'number' ? body.index : null,
    prompt: typeof body.prompt === 'string' ? body.prompt : '',
    checkpoint: typeof body.checkpoint === 'string' ? body.checkpoint : null,
    checkpoint_step: typeof body.checkpointStep === 'number' ? body.checkpointStep : null,
    settings: body.settings && typeof body.settings === 'object' ? body.settings : {},
    request_id: typeof body.requestId === 'string' ? body.requestId : null,
    created_at: new Date().toISOString(),
    file: path.basename(destPath),
    path: destPath,
  };

  try {
    await fs.promises.mkdir(previewDir, { recursive: true });
    // copy, never move: the Generate page's history still points at the source
    await fs.promises.copyFile(resolvedSource, destPath);
    const tmpPath = `${metadataFor(previewDir)}.tmp`;
    await fs.promises.writeFile(tmpPath, JSON.stringify(metadata, null, 2), 'utf8');
    await fs.promises.rename(tmpPath, metadataFor(previewDir));
  } catch (error: any) {
    return NextResponse.json(
      { error: `Could not save the preview: ${error?.message || error}` },
      { status: 500 },
    );
  }

  return NextResponse.json({
    id: previewId,
    path: destPath,
    url: `/api/img/${encodeFilePathForUrl(destPath)}`,
    metadata,
  });
}
