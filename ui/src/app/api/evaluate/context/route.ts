import { NextResponse } from 'next/server';
import prisma from '@/server/prisma';
import { getProcessConfig, previewSupport } from '@/helpers/previewJob';
import { sizeMultipleForArch } from '@/helpers/evaluation';
import { getJobCheckpoints, getJobDatasets, parseJobConfig } from '@/server/evaluationContext';
import { contextDataset, resolveEvaluationRef } from '@/server/evaluationContexts';

export const dynamic = 'force-dynamic';

/**
 * Everything the evaluation page needs for one context. A context is either a
 * training job or a persisted dataset/base-model stub. Both use the same
 * response shape so the page and run store do not care which one is active.
 */
export async function GET(request: Request) {
  const { searchParams } = new URL(request.url);
  const contextId = searchParams.get('job') || searchParams.get('context');
  if (!contextId) return NextResponse.json({ error: 'job is required' }, { status: 400 });

  const resolved = await resolveEvaluationRef(contextId);
  if (!resolved) return NextResponse.json({ error: 'Evaluation context not found' }, { status: 404 });

  if (resolved.kind === 'dataset' && resolved.context) {
    const context = resolved.context;
    const dataset = await contextDataset(context);
    const linkedJob = context.linked_job ? await prisma.job.findUnique({ where: { id: context.linked_job.id } }) : null;
    const processConfig = getProcessConfig(context.jobConfig);
    const support = previewSupport(context.jobConfig);
    const checkpoints = linkedJob ? await getJobCheckpoints({ id: linkedJob.id, name: linkedJob.name }) : [];
    const processTrigger =
      typeof processConfig?.train?.trigger_word === 'string' && processConfig.train.trigger_word.trim() !== ''
        ? processConfig.train.trigger_word.trim()
        : null;
    const warnings = [...support.warnings];
    if (linkedJob) {
      warnings.push(
        `Checkpoints come from ${linkedJob.name}. That job's config is only read; its datasets and settings are not changed.`,
      );
    } else {
      warnings.push(
        `Base model evaluation (${context.arch}). Results use the model's default base path and quantization.`,
      );
    }
    return NextResponse.json({
      kind: 'dataset',
      ref: resolved.ref,
      job: linkedJob
        ? {
            id: linkedJob.id,
            name: linkedJob.name,
            status: linkedJob.status,
            gpu_ids: linkedJob.gpu_ids,
            updated_at: linkedJob.updated_at,
          }
        : null,
      dataset,
      linkedJob: linkedJob
        ? {
            id: linkedJob.id,
            name: linkedJob.name,
            status: linkedJob.status,
            gpu_ids: linkedJob.gpu_ids,
            updated_at: linkedJob.updated_at,
          }
        : null,
      associatedJobs: [],
      jobConfig: context.jobConfig,
      support: {
        supported: support.supported,
        reason: support.reason,
        warnings,
      },
      datasets: [dataset],
      checkpoints,
      baseLora:
        typeof processConfig?.network?.pretrained_lora_path === 'string'
          ? processConfig.network.pretrained_lora_path
          : null,
      triggerWord: context.trigger_word || processTrigger,
      sizeMultiple: sizeMultipleForArch(context.arch),
    });
  }

  const job = await prisma.job.findUnique({ where: { id: contextId } });
  if (!job) return NextResponse.json({ error: 'Job not found' }, { status: 404 });

  const jobConfig = parseJobConfig(job.job_config);
  const processConfig = getProcessConfig(jobConfig);
  const support = previewSupport(jobConfig);
  const [datasets, checkpoints] = await Promise.all([getJobDatasets(jobConfig), getJobCheckpoints(job)]);

  const sample = { ...(processConfig?.sample || {}) };
  delete sample.samples;
  delete sample.prompts;

  const processTrigger =
    typeof processConfig?.train?.trigger_word === 'string' && processConfig.train.trigger_word.trim() !== ''
      ? processConfig.train.trigger_word.trim()
      : null;
  const triggerWord = datasets.find(dataset => dataset.trigger_word)?.trigger_word || processTrigger;

  return NextResponse.json({
    kind: 'job',
    ref: resolved.ref,
    job: {
      id: job.id,
      name: job.name,
      status: job.status,
      gpu_ids: job.gpu_ids,
      updated_at: job.updated_at,
    },
    dataset: null,
    associatedJobs: [],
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
    triggerWord,
    sizeMultiple: sizeMultipleForArch(processConfig?.model?.arch as string | undefined),
  });
}
