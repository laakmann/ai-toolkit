import path from 'path';
import prisma from '../prisma';
import { getTrainingFolder } from '../paths';
import { isProcessAlive, watchDetachedJob } from './startJob';
import { isJobProcess, readProcCmdline, reconcileDecision } from '../jobStatus';

/**
 * Repair job rows left in an active state by a restart.
 *
 * The worker is the only thing that watches a job process, and its observers
 * are in-memory: the child's 'exit' listener on Linux, the detached-pid poll on
 * Windows. Restart or recreate the container and they are gone, so a row that
 * was 'running' when the UI went down stays 'running'. The queue then sees a
 * job it thinks is running and never starts the next one, and the UI shows a
 * job that is not there until someone presses "Mark as Stopped".
 *
 * That is mostly a deploy problem: force-recreating the container kills the
 * trainer, and if the kill lands between the UI's "stopped" write and the
 * trainer's own final write, the row never learns it ended. The trainer now
 * refuses to write 'running' once a stop is requested, so the common case
 * (stop pressed, then deploy) ends at 'stopped'; this pass is the backstop for
 * every other way a process can disappear between worker lifetimes.
 */
export default async function reconcileJobs(): Promise<void> {
  const jobs = await prisma.job.findMany({
    where: { status: { in: ['running', 'stopping'] } },
  });
  if (jobs.length === 0) return;

  const trainingFolder = await getTrainingFolder();

  for (const job of jobs) {
    const jobFolder = path.join(trainingFolder, job.name);
    const decision = reconcileDecision(job, pid =>
      isJobProcess(pid, isProcessAlive, readProcCmdline),
    );

    if (decision.action === 'keep') {
      if (job.pid != null) {
        console.log(`Job ${job.id} (${job.name}) is still running; reattaching its watcher`);
        watchDetachedJob(job.pid, job.id, path.join(jobFolder, 'log.txt'));
      }
      continue;
    }

    // Match the status we read so a concurrent write (the trainer finishing on
    // its own) is not clobbered by this repair.
    const result = await prisma.job.updateMany({
      where: { id: job.id, status: job.status },
      data: { status: decision.action, info: decision.info, pid: null },
    });

    if (result.count > 0) {
      console.log(
        `Job ${job.id} (${job.name}) was ${job.status} with no live process; marked ${decision.action}`,
      );
    }
  }
}
