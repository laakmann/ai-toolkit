import { NextResponse } from 'next/server';
import prisma from '@/server/prisma';
import { getProcessConfig, previewSupport } from '@/helpers/previewJob';
import { getJobCheckpoints, getJobDatasets, parseJobConfig } from '@/server/evaluationContext';

export const dynamic = 'force-dynamic';

/**
 * Everything the evaluation page needs for one training job: its model/sample
 * config, the datasets it trained on, and its checkpoint list.
 */
export async function GET(request: Request) {
  const { searchParams } = new URL(request.url);
  const jobId = searchParams.get('job');
  if (!jobId) return NextResponse.json({ error: 'job is required' }, { status: 400 });

  const job = await prisma.job.findUnique({ where: { id: jobId } });
  if (!job) return NextResponse.json({ error: 'Job not found' }, { status: 404 });

  const jobConfig = parseJobConfig(job.job_config);
  const processConfig = getProcessConfig(jobConfig);
  const support = previewSupport(jobConfig);
  const [datasets, checkpoints] = await Promise.all([getJobDatasets(jobConfig), getJobCheckpoints(job)]);

  const sample = { ...(processConfig?.sample || {}) };
  delete sample.samples;
  delete sample.prompts;

  return NextResponse.json({
    job: {
      id: job.id,
      name: job.name,
      status: job.status,
      gpu_ids: job.gpu_ids,
      updated_at: job.updated_at,
    },
    // A trimmed config keeps the payload small while giving the client the
    // exact shape buildPreviewPayload expects.
    jobConfig: {
      config: {
        process: [
          {
            model: processConfig?.model || null,
            network: processConfig?.network || null,
            train: processConfig?.train || null,
            sample,
          },
        ],
      },
    },
    support,
    datasets,
    checkpoints,
    baseLora:
      typeof processConfig?.network?.pretrained_lora_path === 'string'
        ? processConfig.network.pretrained_lora_path
        : null,
  });
}
