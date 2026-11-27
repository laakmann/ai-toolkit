import { NextResponse } from 'next/server';
import prisma from '@/server/prisma';
import { isMac } from '@/helpers/basic';
import { cached } from '@/server/apiCache';
import { getTrainingFolder } from '@/server/settings';
import { getJobStorage } from '@/server/jobStorage';
import path from 'path';
import fs from 'fs';
import { hasSampleMedia } from '@/utils/sampleRounds';
import { ensureLegacyOrder, ensureSampleIds, repairDuplicateSampleIds } from '@/utils/sampleIds';

export async function GET(request: Request) {
  const { searchParams } = new URL(request.url);
  const id = searchParams.get('id');
  const job_ref = searchParams.get('job_ref');
  const job_type = searchParams.get('job_type');
  const only_active = searchParams.get('only_active');
  const include_storage = searchParams.get('include_storage') === 'true';

  // Size lookups are opt-in: most `/api/jobs` callers only need the rows, and
  // walking every job folder on each poll would be wasted I/O for them.
  let trainingRootPromise: Promise<string> | null = null;
  const attachStorage = async (job: any) => {
    if (!include_storage || !job) return job;
    try {
      trainingRootPromise ??= getTrainingFolder();
      const trainingRoot = await trainingRootPromise;
      const storage = await getJobStorage(path.join(trainingRoot, job.name));
      return { ...job, storage };
    } catch (error) {
      // A failed disk scan must not hide the job row.
      console.error(`Failed to read storage for job ${job.name}:`, error);
      return job;
    }
  };

  try {
    if (id) {
      const job = await prisma.job.findUnique({
        where: { id },
      });
      return NextResponse.json(await attachStorage(job));
    }
    if (job_ref) {
      const job = await prisma.job.findFirst({
        where: { job_ref },
        orderBy: { updated_at: 'desc' },
      });
      return NextResponse.json(await attachStorage(job));
    }

    const where: any = {};
    if (job_type) {
      where.job_type = job_type;
    }
    if (only_active === 'true') {
      where.status = { in: ['running', 'queued', 'stopping'] };
      const jobs = await cached(
        'jobs-active',
        () =>
          prisma.job.findMany({
            where,
            orderBy: { created_at: 'desc' },
          }),
        5000,
        { job_type },
      );
      return NextResponse.json({ jobs: await Promise.all(jobs.map(attachStorage)) });
    }

    const jobs = await prisma.job.findMany({
      where,
      orderBy: { created_at: 'desc' },
    });
    return NextResponse.json({ jobs: await Promise.all(jobs.map(attachStorage)) });
  } catch (error) {
    console.error(error);
    return NextResponse.json({ error: 'Failed to fetch training data' }, { status: 500 });
  }
}

const hasSampleFiles = async (jobName: string): Promise<boolean> => {
  if (!jobName) return false;
  try {
    const trainingFolder = await getTrainingFolder();
    const names = await fs.promises.readdir(path.join(trainingFolder, jobName, 'samples'));
    return hasSampleMedia(names);
  } catch {
    return false;
  }
};

/**
 * Give every sample prompt a stable identity before it is stored.
 *
 * Duplicates are repaired instead of rejected here: a bad config must not make
 * a job unsaveable. The prompt-edit API is strict because it is the point where
 * a new duplicate could actually be introduced.
 */
const normalizeSampleIdentity = async (jobName: string, jobConfig: any): Promise<void> => {
  const sampleConfig = jobConfig?.config?.process?.[0]?.sample;
  if (!sampleConfig || !Array.isArray(sampleConfig.samples)) return;

  // `samples` wins over the legacy `prompts` array; keeping both would let an
  // older client's migration overwrite the samples on the next load.
  if (Array.isArray(sampleConfig.prompts) && sampleConfig.prompts.length > 0) {
    if (sampleConfig.samples.length === 0) {
      sampleConfig.samples = sampleConfig.prompts.map((prompt: string) => ({ prompt }));
    }
    delete sampleConfig.prompts;
  }

  ensureSampleIds(sampleConfig.samples);
  repairDuplicateSampleIds(sampleConfig.samples);
  ensureLegacyOrder(sampleConfig, await hasSampleFiles(jobName));
};

export async function POST(request: Request) {
  try {
    const body = await request.json();
    const { id, name, job_config } = body;
    let gpu_ids: string = body.gpu_ids;

    if (isMac()) {
      gpu_ids = 'mps';
    }

    const extra: any = {};
    if ('job_ref' in body) {
      extra['job_ref'] = body.job_ref;
    }

    if ('job_type' in body) {
      extra['job_type'] = body.job_type;
    }

    await normalizeSampleIdentity(name, job_config);

    if (id) {
      // Update existing training
      const training = await prisma.job.update({
        where: { id },
        data: {
          name,
          gpu_ids,
          job_config: JSON.stringify(job_config),
          ...extra,
        },
      });
      return NextResponse.json(training);
    } else {
      // find the highest queue position and add 1000
      const highestQueuePosition = await prisma.job.aggregate({
        _max: {
          queue_position: true,
        },
      });
      const newQueuePosition = (highestQueuePosition._max.queue_position || 0) + 1000;

      // Create new training
      const training = await prisma.job.create({
        data: {
          name,
          gpu_ids,
          job_config: JSON.stringify(job_config),
          queue_position: newQueuePosition,
          ...extra,
        },
      });
      return NextResponse.json(training);
    }
  } catch (error: any) {
    if (error.code === 'P2002') {
      // Handle unique constraint violation, 409=Conflict
      return NextResponse.json({ error: 'Job name already exists' }, { status: 409 });
    }
    console.error(error);
    // Handle other errors
    return NextResponse.json({ error: 'Failed to save training data' }, { status: 500 });
  }
}
