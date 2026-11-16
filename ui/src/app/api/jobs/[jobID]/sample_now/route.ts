import { NextRequest, NextResponse } from 'next/server';
import prisma from '@/server/prisma';

export async function GET(request: NextRequest, { params }: { params: { jobID: string } }) {
  const { jobID } = await params;

  try {
    const existing = await prisma.job.findUnique({ where: { id: jobID } });
    if (!existing) {
      return NextResponse.json({ error: `Job ${jobID} not found` }, { status: 404 });
    }
    if (existing.job_type !== 'train') {
      return NextResponse.json({ error: 'Only training jobs can be sampled' }, { status: 400 });
    }
    // See save_now: a queued/stopped job has no trainer to consume the flag.
    if (existing.status !== 'running') {
      return NextResponse.json(
        { error: `Job is not running (status: ${existing.status}); nothing to sample on the next step.` },
        { status: 409 },
      );
    }

    const job = await prisma.job.update({
      where: { id: jobID },
      data: {
        sample_now: true,
      },
    });

    console.log(`Job ${jobID} marked to sample on next step`);

    return NextResponse.json(job);
  } catch (error) {
    console.error(`Error requesting sample for job ${jobID}:`, error);
    return NextResponse.json({ error: 'Could not request a sample' }, { status: 500 });
  }
}
