import fs from 'fs';
import type { Job } from '@prisma/client';

/**
 * Decision logic for repairing job rows left active by a restart.
 *
 * Kept free of database and worker imports so it can be unit tested directly;
 * `actions/reconcileJobs.ts` is the part that talks to Prisma and the OS.
 */

const ACTIVE_STATUSES = ['running', 'stopping'];

export const NO_PROCESS_INFO =
  'Job process is no longer running; the UI restarted while this job was active. Resume the job to continue.';

export type ReconcileDecision =
  | { action: 'keep' }
  | { action: 'stopped'; info: string }
  | { action: 'error'; info: string };

type ReconcileJob = Pick<Job, 'status' | 'stop' | 'pid'>;

/**
 * What to do with one job row, given whether its recorded pid is still a job
 * process.
 *
 * `stop` wins over the liveness check: a stop request already means the user
 * wanted this job gone, so the state they asked for is the truthful one, and it
 * also covers a trainer that restored 'running' with its last queued write
 * before a deploy killed it.
 */
export function reconcileDecision(
  job: ReconcileJob,
  pidIsJobProcess: (pid: number) => boolean,
): ReconcileDecision {
  if (!ACTIVE_STATUSES.includes(job.status)) return { action: 'keep' };

  if (job.stop) return { action: 'stopped', info: 'Job stopped' };

  if (job.pid == null || !pidIsJobProcess(job.pid)) {
    return { action: 'error', info: NO_PROCESS_INFO };
  }

  return { action: 'keep' };
}

/**
 * Whether a pid still belongs to a job started by the UI.
 *
 * Liveness alone is not enough: a container restart resets the pid space, so a
 * stale pid can be the new worker, the Next server, or anything else that
 * happens to get the same number. Every UI job is `python run.py <config>`, so
 * the command line is what distinguishes it. Windows has no /proc, so it falls
 * back to liveness alone.
 *
 * At boot -- when this runs -- nothing else has launched a job yet, so no live
 * job process can be mistaken for another job's.
 */
export function isJobProcess(
  pid: number,
  isAlive: (pid: number) => boolean,
  readCmdline: (pid: number) => string | null,
  platform: NodeJS.Platform = process.platform,
): boolean {
  if (!isAlive(pid)) return false;
  if (platform !== 'linux') return true;

  const cmdline = readCmdline(pid);
  // No /proc entry to read: trust the liveness check we already did.
  if (cmdline === null) return true;

  return cmdline.includes('run.py');
}

/** The real /proc reader, injectable in tests. */
export const readProcCmdline = (pid: number): string | null => {
  try {
    // NUL-separated argv
    return fs.readFileSync(`/proc/${pid}/cmdline`, 'utf8');
  } catch {
    return null;
  }
};
