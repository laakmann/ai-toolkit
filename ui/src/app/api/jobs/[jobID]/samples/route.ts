import { NextRequest, NextResponse } from 'next/server';
import prisma from '@/server/prisma';
import path from 'path';
import fs from 'fs';
import { getTrainingFolder } from '@/server/settings';
import { readSampleHistory } from '@/server/sampleHistory';
import { buildSampleRounds, isSampleMediaFile, sortSamplePaths } from '@/utils/sampleRounds';
import type { SampleSlotSample } from '@/utils/sampleRounds';

/**
 * List a job's sample media.
 *
 * `samples` stays a flat path list for older callers. `rounds` adds the slot
 * identity: which prompt/settings produced each file, and which files belong to
 * the same `sample()` call. The UI uses rounds to keep columns aligned after a
 * prompt is edited, added, removed, or reordered.
 */
export async function GET(request: NextRequest, { params }: { params: { jobID: string } }) {
  const { jobID } = await params;

  const job = await prisma.job.findUnique({
    where: { id: jobID },
  });

  if (!job) {
    return NextResponse.json({ error: 'Job not found' }, { status: 404 });
  }

  let jobConfig: any = null;
  try {
    jobConfig = JSON.parse(job.job_config || 'null');
  } catch {
    jobConfig = null;
  }
  const sampleConfig = jobConfig?.config?.process?.[0]?.sample;
  // A job that predates the samples array may still carry the legacy `prompts`
  // strings; treat them as position-only descriptors instead of dropping labels.
  const currentSamples: SampleSlotSample[] | null = Array.isArray(sampleConfig?.samples)
    ? sampleConfig.samples
    : Array.isArray(sampleConfig?.prompts)
      ? sampleConfig.prompts
          .filter((prompt: unknown) => typeof prompt === 'string')
          .map((prompt: string) => ({ prompt }))
      : null;
  const legacyOrder: string[] | null = Array.isArray(sampleConfig?.legacy_order)
    ? sampleConfig.legacy_order
    : null;

  const trainingFolder = await getTrainingFolder();
  const jobFolder = path.join(trainingFolder, job.name);
  const samplesFolder = path.join(jobFolder, 'samples');

  try {
    await fs.promises.access(samplesFolder);
  } catch {
    return NextResponse.json({ samples: [], rounds: [] });
  }

  // Thumbnails live in the hidden .thumbs subfolder (and partial writes in
  // .tmp) — the isFile check keeps those directories out even if their names
  // ever match. `.rounds` is a directory of manifests, never a sample.
  const names = (await fs.promises.readdir(samplesFolder, { withFileTypes: true }))
    .filter(entry => entry.isFile())
    .map(entry => entry.name);
  const mediaStems = new Set(
    names.filter(isSampleMediaFile).filter(name => !name.toLowerCase().endsWith('.txt')).map(file => file.slice(0, file.lastIndexOf('.'))),
  );
  const samples = sortSamplePaths(
    names
      .filter(file => {
        if (isSampleMediaFile(file)) {
          // a .txt next to media is the prompt sidecar, not a sample
          if (file.toLowerCase().endsWith('.txt')) return !mediaStems.has(file.slice(0, -4));
          return true;
        }
        return false;
      })
      .map(file => path.join(samplesFolder, file)),
  );

  // Best effort: a missing or unreadable history only means old images fall
  // back to legacy/current prompts, never that the sample list fails.
  let resolve: Awaited<ReturnType<typeof readSampleHistory>>['resolve'] | undefined;
  try {
    resolve = (await readSampleHistory({ jobFolder, jobName: job.name, jobConfig })).resolve;
  } catch (error) {
    console.warn('Sample history unavailable:', error);
  }

  const rounds = buildSampleRounds({
    files: samples,
    currentSamples,
    legacyOrder,
    resolve,
  });

  return NextResponse.json({ samples, rounds });
}
