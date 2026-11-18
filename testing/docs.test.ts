import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  buildDocSearchText,
  docSummary,
  docTitle,
  firstHeading,
  firstParagraph,
  isDocFileName,
  isValidDocSlug,
  parseDocFile,
  sortDocs,
} from '../ui/src/utils/docs.ts';

const DOCS_DIR = fileURLToPath(new URL('../ui/src/content/docs/', import.meta.url));

test('frontmatter is parsed and stripped from the body', () => {
  const { frontmatter, body } = parseDocFile(
    ['---', 'title: Hello there', 'summary: A one-liner.', 'tags: [ema, checkpoints]', 'order: 20', '---', '', '# Body', '', 'Text.'].join(
      '\n',
    ),
  );
  assert.equal(frontmatter.title, 'Hello there');
  assert.equal(frontmatter.summary, 'A one-liner.');
  assert.deepEqual(frontmatter.tags, ['ema', 'checkpoints']);
  assert.equal(frontmatter.order, 20);
  assert.equal(body, '# Body\n\nText.');
});

test('a file without frontmatter is all body', () => {
  const { frontmatter, body } = parseDocFile('# Just a heading\n\ntext');
  assert.deepEqual(frontmatter, { tags: [] });
  assert.equal(body, '# Just a heading\n\ntext');
});

test('an unterminated frontmatter block is left as text', () => {
  const raw = '---\ntitle: nope\n\nstill going';
  const { frontmatter, body } = parseDocFile(raw);
  assert.deepEqual(frontmatter, { tags: [] });
  assert.equal(body, raw);
});

test('a leading horizontal rule is not mistaken for frontmatter', () => {
  const raw = '---\n\nA document that starts with a rule.';
  const { frontmatter, body } = parseDocFile(raw);
  assert.deepEqual(frontmatter, { tags: [] });
  assert.equal(body, raw);
});

test('unknown keys, quoted values and comma tags are handled', () => {
  const { frontmatter } = parseDocFile(
    ['---', 'title: "Quoted: title"', 'tags: ema, training', 'author: someone', 'order: not-a-number', '---', 'body'].join('\n'),
  );
  assert.equal(frontmatter.title, 'Quoted: title');
  assert.deepEqual(frontmatter.tags, ['ema', 'training']);
  assert.equal(frontmatter.order, undefined);
});

test('CRLF files parse the same way', () => {
  const { frontmatter, body } = parseDocFile('---\r\ntitle: Windows\r\n---\r\n\r\nBody\r\n');
  assert.equal(frontmatter.title, 'Windows');
  assert.equal(body, 'Body\n');
});

test('slugs are limited to what a file name can safely hold', () => {
  assert.equal(isValidDocSlug('ema-decay'), true);
  assert.equal(isValidDocSlug('ema'), true);
  for (const bad of ['', '../ema', 'Ema', 'ema decay', 'ema.md', '-ema', '.hidden']) {
    assert.equal(isValidDocSlug(bad), false, bad);
  }
});

test('only markdown article files are listed', () => {
  assert.equal(isDocFileName('ema.md'), true);
  assert.equal(isDocFileName('_draft.md'), false);
  assert.equal(isDocFileName('.hidden.md'), false);
  assert.equal(isDocFileName('notes.txt'), false);
  assert.equal(isDocFileName('Bad Name.md'), false);
});

test('title and summary fall back to the first heading and paragraph', () => {
  const body = [
    '## The real title',
    '',
    'Some `inline` text that becomes the summary, long enough to be useful.',
  ].join('\n');
  assert.equal(firstHeading(body), 'The real title');
  assert.equal(docTitle('some-slug', { tags: [] }, body), 'The real title');
  assert.equal(
    docSummary({ tags: [] }, body),
    'Some inline text that becomes the summary, long enough to be useful.',
  );
  // nothing usable in the body: derive a title from the file name
  assert.equal(docTitle('plain-slug', { tags: [] }, ''), 'Plain slug');
});

test('headings inside code fences are not treated as titles', () => {
  const body = ['```', '# not a heading', '```', '', '# Real'].join('\n');
  assert.equal(firstHeading(body), 'Real');
  assert.equal(firstParagraph(body), null);
});

test('summaries are truncated on a word boundary', () => {
  const long = 'word '.repeat(80);
  const summary = docSummary({ tags: [], summary: long }, '');
  assert.ok(summary.length <= 201, String(summary.length));
  assert.ok(summary.endsWith('\u2026'));
  assert.ok(!summary.includes('  '));
});

test('articles sort by order, then title', () => {
  const sorted = sortDocs([
    { title: 'B', order: 20 },
    { title: 'A' },
    { title: 'A order ten', order: 10 },
    { title: 'A again', order: 20 },
  ]);
  assert.deepEqual(
    sorted.map(doc => doc.title),
    ['A order ten', 'A again', 'B', 'A'],
  );
});

test('search text covers title, summary, tags and body', () => {
  const text = buildDocSearchText({
    title: 'EMA',
    summary: 'Averaging',
    tags: ['checkpoints'],
    body: 'decay lag',
  });
  for (const needle of ['ema', 'averaging', 'checkpoints', 'decay lag']) {
    assert.ok(text.includes(needle), needle);
  }
});

test('every shipped article parses and has a title and summary', () => {
  const files = fs.readdirSync(DOCS_DIR).filter(isDocFileName);
  assert.ok(files.length > 0, 'content/docs should contain at least one article');
  for (const file of files) {
    const raw = fs.readFileSync(path.join(DOCS_DIR, file), 'utf-8');
    const { frontmatter, body } = parseDocFile(raw);
    const slug = file.slice(0, -3);
    assert.ok(frontmatter.title, `${file} needs a frontmatter title`);
    assert.ok(docSummary(frontmatter, body).length > 0, `${file} needs a summary or a first paragraph`);
    assert.equal(docTitle(slug, frontmatter, body), frontmatter.title, file);
    // The article is rendered from `body`, so the frontmatter must not leak in.
    assert.ok(!body.startsWith('---'), `${file} body still starts with the frontmatter fence`);
  }
});
