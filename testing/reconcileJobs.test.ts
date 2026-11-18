import test from 'node:test';
import assert from 'node:assert/strict';
import { isJobProcess, NO_PROCESS_INFO, reconcileDecision } from '../ui/cron/jobStatus.ts';

const job = (overrides: Partial<{ status: string; stop: boolean; pid: number | null }> = {}) => ({
  status: 'running',
  stop: false,
  pid: 100,
  ...overrides,
});

test('a stop request wins over a stale running write', () => {
  // the trainer can restore 'running' with its last queued write after the UI
  // stop route already wrote 'stopped'; a deploy can then kill it before the
  // final write. The user's intent is what the row should say.
  assert.deepEqual(reconcileDecision(job({ stop: true }), () => true), {
    action: 'stopped',
    info: 'Job stopped',
  });
  assert.deepEqual(reconcileDecision(job({ stop: true, pid: null }), () => false), {
    action: 'stopped',
    info: 'Job stopped',
  });
  assert.deepEqual(reconcileDecision(job({ status: 'stopping', stop: true }), () => true), {
    action: 'stopped',
    info: 'Job stopped',
  });
});

test('a running row with no live process becomes an error', () => {
  assert.deepEqual(reconcileDecision(job({ pid: null }), () => true), {
    action: 'error',
    info: NO_PROCESS_INFO,
  });
  assert.deepEqual(reconcileDecision(job({ pid: 4242 }), () => false), {
    action: 'error',
    info: NO_PROCESS_INFO,
  });
});

test('a live job is left alone', () => {
  assert.deepEqual(reconcileDecision(job(), () => true), { action: 'keep' });
});

test('terminal and queued rows are never touched', () => {
  for (const status of ['stopped', 'completed', 'error', 'queued']) {
    assert.deepEqual(
      reconcileDecision(job({ status, pid: null }), () => false),
      { action: 'keep' },
      status,
    );
  }
});

test('isJobProcess trusts liveness where /proc does not exist', () => {
  assert.equal(isJobProcess(7, () => true, () => null, 'win32'), true);
  assert.equal(isJobProcess(7, () => false, () => null, 'win32'), false);
});

test('isJobProcess rejects a recycled pid that is not a job', () => {
  // a container restart resets the pid space, so the recorded pid can belong to
  // the new worker or the Next server
  const cmdline = (value: string) => () => value;

  assert.equal(isJobProcess(9, () => true, cmdline('node\0dist/cron/worker.js\0'), 'linux'), false);
  assert.equal(isJobProcess(9, () => true, cmdline('node\0next-server\0'), 'linux'), false);
  assert.equal(isJobProcess(9, () => true, cmdline('python\0/app/ai-toolkit/run.py\0'), 'linux'), true);
  // unreadable /proc after a successful liveness check is still a live job
  assert.equal(isJobProcess(9, () => true, () => null, 'linux'), true);
});
