// Rules for the Documents / FAQ tab.
//
// Kept dependency-free (no imports at all) so the server, the client, and
// `node --test` share one definition of what an article is. The directory scan
// and file reading live in `@/server/docs`; everything here is pure.

export interface DocArticle {
  /** File name without `.md`; also the URL parameter. */
  slug: string;
  title: string;
  summary: string;
  tags: string[];
  /** Sort key; articles without one come last, ordered by title. */
  order?: number;
  /** Markdown with the frontmatter block already stripped. */
  body: string;
}

export interface DocFrontmatter {
  title?: string;
  summary?: string;
  tags: string[];
  order?: number;
}

const KNOWN_KEYS = new Set(['title', 'summary', 'tags', 'order']);
const SUMMARY_LENGTH = 200;

/** Slugs are file names, so keep them to what a path can safely hold. */
export const DOC_SLUG_RE = /^[a-z0-9][a-z0-9-]*$/;

export function isValidDocSlug(slug: string): boolean {
  return DOC_SLUG_RE.test(slug);
}

/** Markdown files that are deliberately not articles (drafts, templates). */
export function isDocFileName(file: string): boolean {
  if (!file.endsWith('.md')) return false;
  if (file.startsWith('_') || file.startsWith('.')) return false;
  return isValidDocSlug(file.slice(0, -3));
}

function unquote(value: string): string {
  const trimmed = value.trim();
  if (trimmed.length >= 2) {
    const first = trimmed[0];
    const last = trimmed[trimmed.length - 1];
    if ((first === '"' || first === "'") && first === last) {
      return trimmed.slice(1, -1);
    }
  }
  return trimmed;
}

function parseTagList(value: string): string[] {
  let body = value.trim();
  if (body.startsWith('[') && body.endsWith(']')) {
    body = body.slice(1, -1);
  }
  return body
    .split(',')
    .map(tag => unquote(tag))
    .filter(tag => tag.length > 0);
}

/**
 * Split a markdown file into its frontmatter and body.
 *
 * The block is only recognised at the very top of the file and only when the
 * closing fence is a line of its own, so a document that starts with a
 * horizontal rule is not mistaken for one. Unknown keys are ignored; a missing
 * block is normal.
 */
export function parseDocFile(raw: string): { frontmatter: DocFrontmatter; body: string } {
  const text = (raw ?? '').replace(/\r\n?/g, '\n');
  const empty: DocFrontmatter = { tags: [] };

  const lines = text.split('\n');
  if (lines.length === 0 || lines[0].trim() !== '---') {
    return { frontmatter: empty, body: text };
  }

  let closing = -1;
  for (let i = 1; i < lines.length; i += 1) {
    if (lines[i].trim() === '---') {
      closing = i;
      break;
    }
  }
  // An unterminated block is just text; render it as the author wrote it.
  if (closing === -1) {
    return { frontmatter: empty, body: text };
  }

  const frontmatter: DocFrontmatter = { tags: [] };
  for (const line of lines.slice(1, closing)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;
    const match = /^([A-Za-z][\w-]*)\s*:\s*(.*)$/.exec(trimmed);
    if (!match) continue;
    const key = match[1].toLowerCase();
    if (!KNOWN_KEYS.has(key)) continue;
    const value = match[2];

    if (key === 'tags') {
      frontmatter.tags = parseTagList(value);
    } else if (key === 'order') {
      const parsed = Number(unquote(value));
      if (Number.isFinite(parsed)) frontmatter.order = parsed;
    } else {
      const textValue = unquote(value);
      if (textValue) frontmatter[key as 'title' | 'summary'] = textValue;
    }
  }

  const body = lines
    .slice(closing + 1)
    .join('\n')
    .replace(/^\n+/, '');
  return { frontmatter, body };
}

/** Strip the inline markers that would look like noise in a title or excerpt. */
export function stripInlineMarkdown(text: string): string {
  return text
    .replace(/!\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/(\*\*|__)(.*?)\1/g, '$2')
    .replace(/(\*|_)([^*_]+)\1/g, '$2')
    .replace(/\s+/g, ' ')
    .trim();
}

function isBlockSyntax(line: string): boolean {
  const trimmed = line.trim();
  return (
    trimmed === '' ||
    trimmed.startsWith('#') ||
    trimmed.startsWith('>') ||
    trimmed.startsWith('|') ||
    trimmed.startsWith('```') ||
    trimmed.startsWith('~~~') ||
    /^([-*_])(\s*\1){2,}$/.test(trimmed) ||
    /^([-*+]|\d+[.)])\s+/.test(trimmed)
  );
}

/** First heading in the body, used when frontmatter has no title. */
export function firstHeading(body: string): string | null {
  let inFence = false;
  for (const line of (body ?? '').split('\n')) {
    const trimmed = line.trim();
    if (trimmed.startsWith('```') || trimmed.startsWith('~~~')) {
      inFence = !inFence;
      continue;
    }
    if (inFence) continue;
    const match = /^#{1,6}\s+(.+?)\s*#*$/.exec(trimmed);
    if (match) return stripInlineMarkdown(match[1]);
  }
  return null;
}

/** First real paragraph in the body, used when frontmatter has no summary. */
export function firstParagraph(body: string): string | null {
  let inFence = false;
  const paragraph: string[] = [];

  const flush = () => (paragraph.length > 0 ? stripInlineMarkdown(paragraph.join(' ')) : null);

  for (const line of (body ?? '').split('\n')) {
    const trimmed = line.trim();
    if (trimmed.startsWith('```') || trimmed.startsWith('~~~')) {
      if (inFence) {
        inFence = false;
        continue;
      }
      if (paragraph.length > 0) return flush();
      inFence = true;
      continue;
    }
    if (inFence) continue;
    if (isBlockSyntax(trimmed)) {
      if (paragraph.length > 0) return flush();
      continue;
    }
    paragraph.push(trimmed);
  }

  return flush();
}

function truncate(text: string, limit = SUMMARY_LENGTH): string {
  if (text.length <= limit) return text;
  const cut = text.slice(0, limit).trimEnd();
  // Prefer a word boundary so the list does not end mid-word.
  const lastSpace = cut.lastIndexOf(' ');
  const value = lastSpace > limit / 2 ? cut.slice(0, lastSpace) : cut;
  return `${value}\u2026`;
}

function humanizeSlug(slug: string): string {
  const spaced = slug.replace(/-/g, ' ').trim();
  if (!spaced) return slug;
  return spaced[0].toUpperCase() + spaced.slice(1);
}

export function docTitle(slug: string, frontmatter: DocFrontmatter, body: string): string {
  return frontmatter.title ?? firstHeading(body) ?? humanizeSlug(slug);
}

export function docSummary(frontmatter: DocFrontmatter, body: string): string {
  const source = frontmatter.summary ?? firstParagraph(body) ?? '';
  return truncate(source);
}

/** Order first, then title; articles without an order sort last. */
export function sortDocs<T extends { order?: number; title: string }>(articles: T[]): T[] {
  return [...articles].sort((a, b) => {
    const orderA = a.order ?? Number.MAX_SAFE_INTEGER;
    const orderB = b.order ?? Number.MAX_SAFE_INTEGER;
    if (orderA !== orderB) return orderA - orderB;
    return a.title.localeCompare(b.title);
  });
}

/** Everything the search box matches against, lowercased once. */
export function buildDocSearchText(article: Pick<DocArticle, 'title' | 'summary' | 'tags' | 'body'>): string {
  return [article.title, article.summary, article.tags.join(' '), article.body].join('\n').toLowerCase();
}
