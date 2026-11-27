import test from 'node:test';
import assert from 'node:assert/strict';
import { CHANGELOG_ENTRIES, CHANGELOG_REPO_URL } from '../ui/src/changelog/entries.ts';
import { CHANGELOG_BASE, CHANGELOG_COMMITS } from '../ui/src/changelog/commits.generated.ts';

const DATE_RE = /^\d{4}-\d{2}-\d{2}$/;
const HASH_RE = /^[0-9a-f]{7,40}$/;
const AREAS = new Set(['losses', 'training', 'datasets', 'slider', 'ui', 'reliability']);
const KINDS = new Set(['feature', 'improvement', 'fix', 'performance']);
const COMMIT_TYPES = new Set([
  'feat',
  'fix',
  'perf',
  'refactor',
  'docs',
  'test',
  'chore',
  'build',
  'ci',
  'style',
  'revert',
  'merge',
  'other',
]);

function assertDate(value: string, label: string) {
  assert.match(value, DATE_RE, `${label} is not YYYY-MM-DD: ${value}`);
  assert.ok(!Number.isNaN(Date.parse(`${value}T00:00:00Z`)), `${label} is not a real date: ${value}`);
}

test('changelog entries have unique ids and required fields', () => {
  assert.ok(CHANGELOG_ENTRIES.length > 0);
  const ids = new Set<string>();
  for (const entry of CHANGELOG_ENTRIES) {
    assert.ok(entry.id.length > 0, entry.title);
    assert.ok(!ids.has(entry.id), `duplicate entry id: ${entry.id}`);
    ids.add(entry.id);
    assert.ok(entry.title.length > 0, entry.id);
    assert.ok(entry.summary.length > 20, `${entry.id} summary is too short`);
    assert.ok(AREAS.has(entry.area), `${entry.id} has unknown area: ${entry.area}`);
    assert.ok(KINDS.has(entry.kind), `${entry.id} has unknown kind: ${entry.kind}`);
  }
});

test('changelog entry dates are valid and ordered', () => {
  for (const entry of CHANGELOG_ENTRIES) {
    assertDate(entry.date, `${entry.id}.date`);
    if (entry.endDate) {
      assertDate(entry.endDate, `${entry.id}.endDate`);
      assert.ok(entry.endDate >= entry.date, `${entry.id} ends before it starts`);
    }
  }
});

test('changelog entries point at commits and places', () => {
  for (const entry of CHANGELOG_ENTRIES) {
    assert.ok(entry.commits.length > 0, `${entry.id} has no commits`);
    for (const hash of entry.commits) {
      assert.match(hash, HASH_RE, `${entry.id} has an invalid commit hash: ${hash}`);
    }
    assert.ok(entry.where.length > 0, `${entry.id} has no where-to-find pointers`);
    for (const where of entry.where) {
      assert.ok(where.label.length > 0, `${entry.id} has an empty pointer label`);
      if (where.href) {
        assert.ok(
          where.href.startsWith('/') || where.href.startsWith('https://'),
          `${entry.id} has an unsupported href: ${where.href}`,
        );
      }
    }
    for (const key of entry.configKeys ?? []) {
      assert.ok(key.length > 0, `${entry.id} has an empty config key`);
    }
  }
});

test('changelog commits are all present in the generated range', () => {
  const known = new Set(CHANGELOG_COMMITS.map(commit => commit.shortHash));
  for (const commit of CHANGELOG_COMMITS) known.add(commit.hash);
  for (const entry of CHANGELOG_ENTRIES) {
    for (const hash of entry.commits) {
      assert.ok(known.has(hash), `${entry.id} references a commit outside the generated range: ${hash}`);
    }
  }
});

test('generated changelog range is well formed', () => {
  assert.match(CHANGELOG_BASE.baseCommit, /^[0-9a-f]{40}$/);
  assert.match(CHANGELOG_BASE.headCommit, /^[0-9a-f]{40}$/);
  assert.ok(CHANGELOG_BASE.baseVersion.length > 0);
  assert.ok(CHANGELOG_BASE.branch.length > 0);
  assertDate(CHANGELOG_BASE.generatedAt, 'generatedAt');
  assert.ok(CHANGELOG_REPO_URL.startsWith('https://github.com/'), CHANGELOG_REPO_URL);
});

test('generated changelog commits are sorted, unique, and typed', () => {
  assert.ok(CHANGELOG_COMMITS.length > 0);
  const hashes = new Set<string>();
  let previousDate = '';
  for (const commit of CHANGELOG_COMMITS) {
    assert.match(commit.hash, /^[0-9a-f]{40}$/);
    assert.match(commit.shortHash, HASH_RE);
    assertDate(commit.date, `commit ${commit.shortHash}`);
    assert.ok(!hashes.has(commit.hash), `duplicate commit hash: ${commit.hash}`);
    hashes.add(commit.hash);
    assert.ok(COMMIT_TYPES.has(commit.type), `${commit.shortHash} has unknown type: ${commit.type}`);
    assert.ok(commit.subject.length > 0, `${commit.shortHash} has no subject`);
    if (previousDate) {
      assert.ok(commit.date <= previousDate, `commits are not newest-first at ${commit.shortHash}`);
    }
    previousDate = commit.date;
  }
});

test('every feature, fix, and performance commit is represented in a highlight', () => {
  const highlighted = new Set<string>();
  for (const entry of CHANGELOG_ENTRIES) {
    for (const hash of entry.commits) highlighted.add(hash);
  }
  const missing = CHANGELOG_COMMITS.filter(
    commit =>
      ['feat', 'fix', 'perf'].includes(commit.type) &&
      commit.scope !== 'changelog' &&
      !highlighted.has(commit.shortHash),
  );
  assert.deepEqual(
    missing.map(commit => `${commit.shortHash} ${commit.subject}`),
    [],
    'add these commits to a curated entry or regenerate with a narrower range',
  );
});
