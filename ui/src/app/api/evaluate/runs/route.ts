import { NextResponse } from 'next/server';
import {
  EvaluationStoreError,
  deleteEvaluationRun,
  listEvaluationRuns,
  readEvaluationRun,
  saveEvaluationRun,
  updateEvaluationReview,
  type EvalJobRef,
} from '@/server/evaluationStore';
import { resolveEvaluationRef } from '@/server/evaluationContexts';

export const dynamic = 'force-dynamic';

const getJobRef = async (jobId: unknown): Promise<EvalJobRef | null> => {
  if (!jobId || typeof jobId !== 'string') return null;
  const resolved = await resolveEvaluationRef(jobId);
  return resolved?.ref || null;
};

const errorResponse = (error: unknown) => {
  if (error instanceof EvaluationStoreError) {
    return NextResponse.json({ error: error.message }, { status: error.status });
  }
  console.error('Evaluation run error:', error);
  return NextResponse.json({ error: 'Evaluation request failed' }, { status: 500 });
};

export async function GET(request: Request) {
  const { searchParams } = new URL(request.url);
  const job = await getJobRef(searchParams.get('job'));
  if (!job) return NextResponse.json({ error: 'Job not found' }, { status: 404 });

  try {
    const runId = searchParams.get('run');
    if (runId) {
      const run = await readEvaluationRun(job, runId);
      return NextResponse.json({
        ...run,
        summary: {
          id: run.settings.run_id,
          result_path: run.resultPath,
        },
      });
    }
    const image = searchParams.get('image') || undefined;
    const runs = await listEvaluationRuns(job, image);
    return NextResponse.json({ runs });
  } catch (error) {
    return errorResponse(error);
  }
}

export async function POST(request: Request) {
  let body: any;
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ error: 'Invalid JSON body' }, { status: 400 });
  }
  const job = await getJobRef(body?.jobId);
  if (!job) return NextResponse.json({ error: 'Job not found' }, { status: 404 });

  try {
    const run = await saveEvaluationRun({
      job,
      sourcePath: body?.sourcePath,
      prompt: body?.prompt,
      sourcePrompt: body?.sourcePrompt,
      source: body?.source,
      checkpoint: body?.checkpoint,
      settings: body?.settings,
      result: body?.result,
      parentRunId: body?.parentRunId,
      promptModified: body?.promptModified,
      triggerInjected: body?.triggerInjected,
      triggerWord: body?.triggerWord,
      triggerMode: body?.triggerMode,
    });
    return NextResponse.json({ run });
  } catch (error) {
    return errorResponse(error);
  }
}

export async function DELETE(request: Request) {
  const { searchParams } = new URL(request.url);
  const job = await getJobRef(searchParams.get('job'));
  if (!job) return NextResponse.json({ error: 'Job not found' }, { status: 404 });
  const runId = searchParams.get('run');
  if (!runId) return NextResponse.json({ error: 'run is required' }, { status: 400 });

  try {
    await deleteEvaluationRun(job, runId);
    return NextResponse.json({ ok: true });
  } catch (error) {
    return errorResponse(error);
  }
}

export async function PATCH(request: Request) {
  let body: any;
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ error: 'Invalid JSON body' }, { status: 400 });
  }
  const job = await getJobRef(body?.jobId);
  if (!job) return NextResponse.json({ error: 'Job not found' }, { status: 404 });
  if (!body?.runId) return NextResponse.json({ error: 'runId is required' }, { status: 400 });

  try {
    const run = await updateEvaluationReview(job, String(body.runId), {
      starred: typeof body.starred === 'boolean' ? body.starred : undefined,
      rating: body.rating === null ? null : typeof body.rating === 'number' ? body.rating : undefined,
    });
    return NextResponse.json({ run });
  } catch (error) {
    return errorResponse(error);
  }
}
