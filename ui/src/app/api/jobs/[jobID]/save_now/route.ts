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
      return NextResponse.json({ error: 'Only training jobs can be saved' }, { status: 400 });
    }
    // The gear menu is only shown for running jobs, but a status can change
    // between the poll and the click. Refuse instead of leaving a flag that
    // the trainer will never read.
    if (existing.status !== 'running') {
      return NextResponse.json(
        { error: `Job is not running (status: ${existing.status}); nothing to save on the next step.` },
        { status: 409 },
      );
    }

    const job = await prisma.job.update({
      where: { id: jobID },
      data: {
        save_now: true,
      },
    });

    console.log(`Job ${jobID} marked to save on next step`);

    return NextResponse.json(job);
  } catch (error) {
    console.error(`Error requesting save for job ${jobID}:`, error);
    return NextResponse.json({ error: 'Could not request a save' }, { status: 500 });
  }
}
