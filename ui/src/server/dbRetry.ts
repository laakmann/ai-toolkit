/**
 * Retry helper for the small Job-flag writes (`stop`, `save_now`, `sample_now`).
 *
 * SQLite allows one writer at a time, and the Python trainer holds short
 * `BEGIN IMMEDIATE` transactions while it writes step/info to the same file.
 * Prisma normally waits out the lock, but when it gives up it surfaces as a
 * busy/timeout error (P1008, P2024, "database is locked"). Those are transient:
 * retrying turns a spurious 500 into the click the user actually asked for.
 *
 * Deliberately free of Prisma imports so it can be unit-tested without a DB.
 */

const RETRYABLE_CODES = new Set(['P1008', 'P2024', 'P2034', 'SQLITE_BUSY']);

const RETRYABLE_MESSAGE = /database is locked|database table is locked|sqlite_busy|timed out/i;

export const isRetryableDbError = (error: unknown): boolean => {
  if (!error || typeof error !== 'object') return false;
  const { code, message } = error as { code?: unknown; message?: unknown };
  if (typeof code === 'string' && RETRYABLE_CODES.has(code)) return true;
  return typeof message === 'string' && RETRYABLE_MESSAGE.test(message);
};

/**
 * Prisma validates `data:` keys against the generated client, not against the
 * schema file. When the two drift -- a column was added to the schema but
 * `prisma generate` never ran in this image -- the error reads like a typo in
 * our own code ("Unknown argument `sample_now`. Did you mean `save_now`?"),
 * which points the search at the source instead of at the deployment. Name the
 * real cause, because the fix is a regeneration, not an edit.
 */
const STALE_CLIENT_HINT =
  'the server\'s Prisma client predates ui/prisma/schema.prisma; run "npm run update_db" in ui/ and restart';

const isStaleClientError = (text: string): boolean => /Unknown argument/i.test(text);

/** Short, user-facing reason for an error, so an API response can say what broke. */
export const describeError = (error: unknown): string => {
  if (!error || typeof error !== 'object') return String(error);
  const { code, message } = error as { code?: unknown; message?: unknown };
  const text = typeof message === 'string' ? message.split('\n').filter(Boolean).pop() || message : '';
  const reason = typeof code === 'string' && text ? `${code}: ${text}` : text || String(error);
  return isStaleClientError(text) ? `${reason} (${STALE_CLIENT_HINT})` : reason;
};

/**
 * Run `fn`, retrying only transient busy/lock failures.
 *
 * The default schedule (150ms, 500ms) is well inside the trainer's own write
 * window: its lock is held for a single UPDATE, not for a whole step.
 */
export const retryDb = async <T>(
  fn: () => Promise<T>,
  attempts = 3,
  delaysMs: number[] = [150, 500],
): Promise<T> => {
  const maxAttempts = Math.max(1, attempts);
  let lastError: unknown;

  for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
    try {
      return await fn();
    } catch (error) {
      lastError = error;
      if (!isRetryableDbError(error) || attempt === maxAttempts - 1) break;
      const delay = delaysMs[Math.min(attempt, delaysMs.length - 1)] ?? 0;
      if (delay > 0) {
        await new Promise(resolve => setTimeout(resolve, delay));
      }
    }
  }

  throw lastError;
};
