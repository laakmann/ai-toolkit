import { NextRequest, NextResponse } from 'next/server';
import prisma from '@/server/prisma';
import path from 'path';
import fs from 'fs';
import { getTrainingFolder } from '@/server/settings';
import { retryDb } from '@/server/dbRetry';
import { hasSampleMedia } from '@/utils/sampleRounds';
import { ensureLegacyOrder, ensureSampleIds, findDuplicateSampleIds, hasSampleId } from '@/utils/sampleIds';

/**
 * Edit a training job's sample prompts in place.
 *
 * This is the only write path that can add or remove a sample slot, so it is
 * also the one place that must keep identity intact: existing IDs are preserved,
 * new rows get one, and duplicates are rejected rather than silently repaired.
 */
export async function PUT(request: NextRequest, { params }: { params: Promise<{ jobID: string }> }) {
  const { jobID } = await params;

  let body: any;
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ error: 'Invalid JSON body' }, { status: 400 });
  }

  const incoming = body?.samples;
  if (!Array.isArray(incoming)) {
    return NextResponse.json({ error: 'samples must be an array' }, { status: 400 });
  }

  const samples: any[] = [];
  for (let i = 0; i < incoming.length; i++) {
    const raw = incoming[i];
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
      return NextResponse.json({ error: `samples[${i}] must be an object` }, { status: 400 });
    }
    if (typeof raw.prompt !== 'string') {
      return NextResponse.json({ error: `samples[${i}].prompt must be a string` }, { status: 400 });
    }
    if (raw.id !== undefined && raw.id !== null && typeof raw.id !== 'string') {
      return NextResponse.json({ error: `samples[${i}].id must be a string` }, { status: 400 });
    }
    samples.push({ ...raw });
  }

  const duplicates = findDuplicateSampleIds(samples);
  if (duplicates.length > 0) {
    return NextResponse.json(
      { error: `Duplicate sample IDs: ${duplicates.join(', ')}` },
      { status: 400 },
    );
  }

  const job = await prisma.job.findUnique({ where: { id: jobID } });
  if (!job) {
    return NextResponse.json({ error: 'Job not found' }, { status: 404 });
  }
  if (job.job_type !== 'train') {
    return NextResponse.json({ error: 'Only training jobs have sample prompts' }, { status: 400 });
  }

  let jobConfig: any;
  try {
    jobConfig = JSON.parse(job.job_config);
  } catch {
    return NextResponse.json({ error: 'Job config is not valid JSON' }, { status: 500 });
  }

  const processConfig = jobConfig?.config?.process?.[0];
  if (!processConfig || !processConfig.sample) {
    return NextResponse.json({ error: 'Job has no sample config' }, { status: 400 });
  }

  // Decide "first ID assignment" from what is stored, not from the request:
  // the editor pre-assigns IDs client-side so new rows have keys immediately.
  const storedSamples = Array.isArray(processConfig.sample.samples) ? processConfig.sample.samples : [];
  const firstIdAssignment =
    storedSamples.length === 0 || storedSamples.some((sample: any) => !hasSampleId(sample?.id));
  ensureSampleIds(samples);

  const jobFolder = path.join(await getTrainingFolder(), job.name);
  let hasExistingFiles = false;
  try {
    hasExistingFiles = hasSampleMedia(await fs.promises.readdir(path.join(jobFolder, 'samples')));
  } catch {
    // no samples folder yet
  }

  const sampleConfig = processConfig.sample;
  sampleConfig.samples = samples;
  // Never keep two sources of truth: an older client's migrateJobConfig treats
  // a non-empty `prompts` array as authoritative and would overwrite `samples`.
  delete sampleConfig.prompts;
  // Only the first ID assignment may define the historical slot map; rewriting
  // it on a later reorder would move every old image to a new prompt.
  if (firstIdAssignment) ensureLegacyOrder(sampleConfig, hasExistingFiles);

  await retryDb(() =>
    prisma.job.update({
      where: { id: jobID },
      data: { job_config: JSON.stringify(jobConfig) },
    }),
  );

  // A running trainer picks the new prompts up at the next sampling round. It
  // cannot re-encode when the text encoder is unloaded or its embeddings cached.
  const train = processConfig.train || {};
  const textEncoderUnavailable = Boolean(train.unload_text_encoder) || Boolean(train.cache_text_embeddings);
  const isRunning = job.status === 'running';
  const warnings: string[] = [];
  let liveReload = false;

  if (isRunning && textEncoderUnavailable) {
    warnings.push('The text encoder is unloaded or its embeddings are cached; changes apply on the next resume.');
  } else if (isRunning) {
    try {
      await fs.promises.writeFile(
        path.join(jobFolder, '.sample_config_reload'),
        new Date().toISOString(),
        'utf8',
      );
      liveReload = true;
    } catch (error: any) {
      warnings.push(`Could not signal the running trainer: ${error?.message || error}. Changes apply on the next run.`);
    }
  }

  return NextResponse.json({
    applied: liveReload ? 'next_step' : 'next_run',
    live_reload: liveReload,
    warnings,
    samples,
  });
}
