import { NextRequest, NextResponse } from 'next/server';
import path from 'path';
import prisma from '@/server/prisma';
import { getTrainingFolder } from '@/server/settings';
import { readConfigHistory } from '@/server/configHistory';

export async function GET(_request: NextRequest, { params }: { params: Promise<{ jobID: string }> }) {
  const { jobID } = await params;

  const job = await prisma.job.findUnique({
    where: { id: jobID },
  });

  if (!job) {
    return NextResponse.json({ error: 'Job not found' }, { status: 404 });
  }

  let jobConfig: unknown = null;
  try {
    jobConfig = JSON.parse(job.job_config);
  } catch {
    jobConfig = null;
  }

  const trainingFolder = await getTrainingFolder();
  const jobFolder = path.join(trainingFolder, job.name);

  try {
    const history = await readConfigHistory({
      jobFolder,
      jobName: job.name,
      jobConfig,
      jobStep: job.step ?? null,
      jobUpdatedAt: job.updated_at ? job.updated_at.toISOString() : null,
    });
    return NextResponse.json(history);
  } catch (error) {
    console.error('Error reading config history:', error);
    return NextResponse.json({ error: 'Failed to read config history' }, { status: 500 });
  }
}
