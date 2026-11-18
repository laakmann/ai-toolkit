import fs from 'fs';
import path from 'path';
import {
  docSummary,
  docTitle,
  isDocFileName,
  parseDocFile,
  sortDocs,
  type DocArticle,
} from '@/utils/docs';

/**
 * Articles for the Documents / FAQ tab.
 *
 * The content is plain markdown in `ui/src/content/docs/`, next to the rest of
 * the app source, so it ships with the code and is bind-mounted in the dev
 * container: editing a file and refreshing the page is enough, no rebuild.
 *
 * The directory is read on every request because these are author-editable
 * files, not build-time data. A few dozen small files is well under a
 * millisecond of I/O, which is cheaper than a cache that can go stale.
 */

// `next start` runs from `ui/`; tests and tooling may run from the repo root.
const DOC_DIR_CANDIDATES: string[] = [
  process.env.AITK_DOCS_DIR ?? '',
  path.join(process.cwd(), 'src', 'content', 'docs'),
  path.join(process.cwd(), 'ui', 'src', 'content', 'docs'),
].filter(candidate => candidate.length > 0);

export function getDocsDir(): string | null {
  for (const candidate of DOC_DIR_CANDIDATES) {
    try {
      if (fs.statSync(candidate).isDirectory()) return candidate;
    } catch {
      // not here; try the next layout
    }
  }
  return null;
}

/** Every article, frontmatter resolved and sorted for display. */
export function readDocs(): DocArticle[] {
  const dir = getDocsDir();
  if (dir === null) {
    console.warn(
      '[docs] No documents directory found. Expected ui/src/content/docs (set AITK_DOCS_DIR to override).',
    );
    return [];
  }

  let files: string[];
  try {
    files = fs.readdirSync(dir).filter(isDocFileName);
  } catch (error) {
    console.warn(`[docs] Could not list ${dir}:`, error);
    return [];
  }

  const articles: DocArticle[] = [];
  for (const file of files.sort()) {
    const slug = file.slice(0, -'.md'.length);
    let raw: string;
    try {
      raw = fs.readFileSync(path.join(dir, file), 'utf-8');
    } catch (error) {
      console.warn(`[docs] Could not read ${file}:`, error);
      continue;
    }

    const { frontmatter, body } = parseDocFile(raw);
    articles.push({
      slug,
      title: docTitle(slug, frontmatter, body),
      summary: docSummary(frontmatter, body),
      tags: frontmatter.tags,
      order: frontmatter.order,
      body,
    });
  }

  return sortDocs(articles);
}
