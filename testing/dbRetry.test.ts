import test from 'node:test';
import assert from 'node:assert/strict';
import {
  describeError,
  isRetryableDbError,
  retryDb,
} from '../ui/src/server/dbRetry.ts';

const locked = () => Object.assign(new Error('database is locked'), { code: 'P1008' });

test('retryable sqlite/busy errors are recognised', () => {
  assert.equal(isRetryableDbError(locked()), true);
  assert.equal(isRetryableDbError(Object.assign(new Error('x'), { code: 'P2024' })), true);
  assert.equal(isRetryableDbError(Object.assign(new Error('x'), { code: 'SQLITE_BUSY' })), true);
  assert.equal(isRetryableDbError(new Error('database table is locked')), true);
});

test('ordinary failures are not retried', () => {
  assert.equal(isRetryableDbError(new Error('Record to update not found')), false);
  assert.equal(isRetryableDbError(Object.assign(new Error('x'), { code: 'P2025' })), false);
  assert.equal(isRetryableDbError(undefined), false);
  assert.equal(isRetryableDbError('database is locked'), false);
});

test('a successful write is not retried', async () => {
  let calls = 0;
  const value = await retryDb(async () => {
    calls += 1;
    return 'ok';
  });
  assert.equal(value, 'ok');
  assert.equal(calls, 1);
});

test('a transient lock is retried until it succeeds', async () => {
  let calls = 0;
  const value = await retryDb(
    async () => {
      calls += 1;
      if (calls < 3) throw locked();
      return calls;
    },
    3,
    [0, 0],
  );
  assert.equal(value, 3);
  assert.equal(calls, 3);
});

test('a non-retryable failure is raised immediately', async () => {
  let calls = 0;
  await assert.rejects(
    retryDb(
      async () => {
        calls += 1;
        throw new Error('no such column: sample_now');
      },
      3,
      [0, 0],
    ),
    /no such column/,
  );
  assert.equal(calls, 1);
});

test('retries stop at the attempt limit and keep the last error', async () => {
  let calls = 0;
  await assert.rejects(
    retryDb(
      async () => {
        calls += 1;
        throw locked();
      },
      3,
      [0, 0],
    ),
    /database is locked/,
  );
  assert.equal(calls, 3);
});

test('describeError keeps the code and the last message line', () => {
  const error = Object.assign(
    new Error('Invalid `prisma.job.update()` invocation:\n\ndatabase is locked'),
    { code: 'P1008' },
  );
  assert.equal(describeError(error), 'P1008: database is locked');
  assert.equal(describeError(new Error('boom')), 'boom');
  assert.equal(describeError(Object.assign(new Error('x'), { code: 'P2025' })), 'P2025: x');
});

test('describeError names a stale Prisma client instead of a phantom typo', () => {
  // Verbatim shape of the production failure: the schema has `sample_now`,
  // the generated client does not, so Prisma reports it as an unknown argument.
  const error = new Error(
    'Invalid `prisma.job.update()` invocation:\n\n' +
      'Unknown argument `sample_now`. Did you mean `save_now`? Available options are marked with ?.',
  );

  const described = describeError(error);
  assert.match(described, /Unknown argument `sample_now`/);
  assert.match(described, /npm run update_db/);
  assert.match(described, /Prisma client predates/);

  // Unrelated failures must not grow the hint.
  assert.doesNotMatch(describeError(new Error('database is locked')), /update_db/);
  assert.doesNotMatch(describeError(new Error('Record to update not found')), /update_db/);
});
