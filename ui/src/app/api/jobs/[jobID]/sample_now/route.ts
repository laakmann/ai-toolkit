import { NextRequest, NextResponse } from 'next/server';
import prisma from '@/server/prisma';
import { describeError, retryDb } from '@/server/dbRetry';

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

    // No status check on purpose. A queued, stopped, or completed job has no
    // trainer at this instant, but the flag is read at the end of the next step
    // -- including the first step after a resume -- so queueing it is the right
    // answer, not an error. The gear menu only offers this while the job is
    // running; landing here with another status means the page was stale, and
    // "queued" is still far more useful than "could not request a sample".
    const job = await retryDb(() =>
      prisma.job.update({
        where: { id: jobID },
        data: {
          sample_now: true,
        },
      }),
    );

    console.log(`Job ${jobID} marked to sample on next step (status: ${job.status})`);

    return NextResponse.json(job);
  } catch (error) {
    console.error(`Error requesting sample for job ${jobID}:`, error);
    return NextResponse.json(
      { error: `Could not request a sample: ${describeError(error)}` },
      { status: 500 },
    );
  }
}
