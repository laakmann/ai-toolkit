'use client';

import { useEffect, useMemo, useState } from 'react';
import { BookOpen, Search } from 'lucide-react';
import { MainContent, TopBar } from '@/components/layout';
import MarkdownContent from '@/components/MarkdownContent';
import { buildDocSearchText, type DocArticle } from '@/utils/docs';

/**
 * Documents / FAQ tab.
 *
 * The server hands over every article's markdown, so search covers the full
 * text without a second request. Selection lives in `?a=<slug>` so a specific
 * article can be linked to from anywhere (tooltips, changelog, chat) and the
 * URL survives a refresh.
 */
export default function DocsView({ articles }: { articles: DocArticle[] }) {
  const [query, setQuery] = useState('');
  const [selected, setSelected] = useState<string>(articles[0]?.slug ?? '');

  // Deep link. Read after mount so the page still server-renders the first
  // article instead of flashing an empty pane.
  useEffect(() => {
    const slug = new URLSearchParams(window.location.search).get('a');
    if (slug && articles.some(article => article.slug === slug)) {
      setSelected(slug);
    }
  }, [articles]);

  const select = (slug: string) => {
    setSelected(slug);
    const url = new URL(window.location.href);
    url.searchParams.set('a', slug);
    window.history.replaceState(null, '', url.toString());
  };

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase();
    if (!needle) return articles;
    return articles.filter(article => buildDocSearchText(article).includes(needle));
  }, [articles, query]);

  const active = articles.find(article => article.slug === selected) ?? articles[0];

  return (
    <>
      <TopBar>
        <div>
          <h1 className="text-base sm:text-lg">Documents &amp; FAQ</h1>
        </div>
        <div className="flex-1"></div>
        <div className="pr-1 text-xs text-gray-500">
          {articles.length} {articles.length === 1 ? 'article' : 'articles'}
        </div>
      </TopBar>
      <MainContent>
        <div className="mx-auto flex max-w-6xl flex-col gap-4 pb-10 pt-2 md:flex-row">
          <aside className="md:w-72 md:shrink-0">
            <div className="relative">
              <Search className="pointer-events-none absolute left-2 top-2.5 h-4 w-4 text-gray-500" />
              <input
                type="search"
                value={query}
                onChange={event => setQuery(event.target.value)}
                placeholder="Search articles"
                aria-label="Search articles"
                className="w-full rounded-lg border border-gray-800 bg-gray-900 py-2 pl-8 pr-2 text-sm text-gray-100 placeholder:text-gray-500 focus:border-gray-600 focus:outline-none"
              />
            </div>

            {/* One collapsible list on mobile, a persistent pane on desktop. */}
            <div className="mt-3 md:hidden">
              <select
                value={active?.slug ?? ''}
                onChange={event => select(event.target.value)}
                aria-label="Article"
                className="w-full rounded-lg border border-gray-800 bg-gray-900 px-2 py-2 text-sm text-gray-100 focus:border-gray-600 focus:outline-none"
              >
                {filtered.map(article => (
                  <option key={article.slug} value={article.slug}>
                    {article.title}
                  </option>
                ))}
              </select>
            </div>

            <ul className="mt-3 hidden space-y-1 md:block">
              {filtered.map(article => {
                const isActive = article.slug === active?.slug;
                return (
                  <li key={article.slug}>
                    <button
                      type="button"
                      onClick={() => select(article.slug)}
                      aria-current={isActive ? 'page' : undefined}
                      className={`w-full rounded-lg px-3 py-2 text-left text-sm transition-colors ${
                        isActive
                          ? 'bg-gray-800 text-gray-100'
                          : 'text-gray-400 hover:bg-gray-900 hover:text-gray-200'
                      }`}
                    >
                      {article.title}
                    </button>
                  </li>
                );
              })}
              {filtered.length === 0 && (
                <li className="px-3 py-2 text-sm text-gray-500">No articles match.</li>
              )}
            </ul>
          </aside>

          <article className="min-w-0 flex-1 rounded-lg border border-gray-800 bg-gray-900 p-5">
            {active ? (
              <>
                <header className="mb-4 border-b border-gray-800 pb-3">
                  <h2 className="flex items-center gap-2 text-lg font-semibold text-gray-100">
                    <BookOpen className="h-4 w-4 shrink-0 text-sky-400" />
                    {active.title}
                  </h2>
                  {active.tags.length > 0 && (
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {active.tags.map(tag => (
                        <span
                          key={tag}
                          className="rounded border border-gray-700 bg-gray-800 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-gray-300"
                        >
                          {tag}
                        </span>
                      ))}
                    </div>
                  )}
                </header>
                <MarkdownContent markdown={active.body} />
              </>
            ) : (
              <div className="space-y-2 text-sm text-gray-400">
                <p className="text-gray-200">No articles yet.</p>
                <p>
                  Add a markdown file to{' '}
                  <code className="rounded bg-gray-950/60 px-1 py-0.5 font-mono text-[0.85em] text-gray-300">
                    ui/src/content/docs/
                  </code>{' '}
                  and refresh this page. The file name becomes the link (
                  <code className="rounded bg-gray-950/60 px-1 py-0.5 font-mono text-[0.85em] text-gray-300">
                    ema.md
                  </code>{' '}
                  &rarr; <code className="rounded bg-gray-950/60 px-1 py-0.5 font-mono text-[0.85em] text-gray-300">/docs?a=ema</code>
                  ), and an optional frontmatter block sets the title, summary, tags and order.
                </p>
              </div>
            )}
          </article>
        </div>
      </MainContent>
    </>
  );
}
