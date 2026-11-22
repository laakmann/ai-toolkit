import { NextResponse } from 'next/server';
import fs from 'fs';
import path from 'path';
import prisma from '@/server/prisma';
import { getDatasetsRoot } from '@/server/settings';
import { getJobDatasets, parseJobConfig } from '@/server/evaluationContext';
import { getProcessConfig } from '@/helpers/previewJob';
import { listStubContexts } from '@/server/evaluationContexts';

export const dynamic = 'force-dynamic';

interface AssociatedJob {
  id: string;
  name: string;
  status: string;
  updated_at: string;
}

/**
 * Dataset-first context browser: every dataset under DATASETS_FOLDER with the
 * training jobs that used it and any saved base-model contexts for it.
 */
export async function GET() {
  const root = path.resolve(await getDatasetsRoot());
  let names: string[] = [];
  try {
    names = (await fs.promises.readdir(root, { withFileTypes: true }))
      .filter(entry => entry.isDirectory() && !entry.name.startsWith('.'))
      .map(entry => entry.name)
      .sort((a, b) => a.localeCompare(b));
  } catch {
    names = [];
  }

  const jobs = await prisma.job.findMany({
    where: { job_type: 'train' },
    select: { id: true, name: true, status: true, updated_at: true, job_config: true },
    orderBy: { updated_at: 'desc' },
  });

  const jobsByDataset = new Map<string, AssociatedJob[]>();
  const jobRows: Array<AssociatedJob & { supports_lora: boolean }> = [];
  await Promise.all(
    jobs.map(async job => {
      const config = parseJobConfig(job.job_config);
      if (!config) return;
      const process = getProcessConfig(config);
      const row = {
        id: job.id,
        name: job.name,
        status: job.status,
        updated_at: job.updated_at.toISOString(),
      };
      jobRows.push({ ...row, supports_lora: !!process?.network && !!process?.model?.arch });
      const datasets = await getJobDatasets(config);
      for (const dataset of datasets) {
        if (dataset.outside_root) continue;
        const list = jobsByDataset.get(dataset.name) || [];
        list.push(row);
        jobsByDataset.set(dataset.name, list);
      }
    }),
  );

  const contexts = await listStubContexts();
  const datasets = names.map(name => ({
    name,
    path: path.join(root, name),
    jobs: (jobsByDataset.get(name) || []).sort((a, b) => a.name.localeCompare(b.name)),
    contexts: contexts
      .filter(context => context.dataset === name)
      .map(context => ({
        id: context.id,
        name: context.name,
        arch: context.arch,
        dataset: context.dataset,
        updated_at: context.updated_at,
        linked_job: context.linked_job || null,
      })),
  }));

  jobRows.sort((a, b) => a.name.localeCompare(b.name));
  return NextResponse.json({ datasets, contexts, jobs: jobRows });
}
