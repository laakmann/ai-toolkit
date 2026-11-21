import { NextResponse } from 'next/server';
import prisma from '@/server/prisma';
import { EvaluationStoreError, promoteEvaluationRuns } from '@/server/evaluationStore';

export const dynamic = 'force-dynamic';

export async function POST(request: Request) {
  let body: any;
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ error: 'Invalid JSON body' }, { status: 400 });
  }
  const jobId = typeof body?.jobId === 'string' ? body.jobId : '';
  const job = jobId ? await prisma.job.findUnique({ where: { id: jobId }, select: { id: true, name: true } }) : null;
  if (!job) return NextResponse.json({ error: 'Job not found' }, { status: 404 });

  const runIds = Array.isArray(body?.runIds)
    ? body.runIds.filter((id: unknown): id is string => typeof id === 'string' && id.length > 0)
    : [];
  if (runIds.length === 0) return NextResponse.json({ error: 'runIds is required' }, { status: 400 });

  try {
    const result = await promoteEvaluationRuns({
      job,
      runIds,
      datasetName: body?.datasetName,
      captionExt: body?.captionExt,
    });
    return NextResponse.json(result);
  } catch (error) {
    if (error instanceof EvaluationStoreError) {
      return NextResponse.json({ error: error.message }, { status: error.status });
    }
    console.error('Evaluation promote error:', error);
    return NextResponse.json({ error: 'Could not promote the evaluation runs' }, { status: 500 });
  }
}
