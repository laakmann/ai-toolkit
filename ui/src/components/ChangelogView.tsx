'use client';

import { useMemo, useState, type ReactNode } from 'react';
import Link from 'next/link';
import { ChevronDown, ExternalLink, GitBranch, Sparkles } from 'lucide-react';
import { MainContent, TopBar } from '@/components/layout';
import {
  CHANGELOG_AREA_LABELS,
  CHANGELOG_KIND_LABELS,
  type ChangelogArea,
  type ChangelogCommit,
  type ChangelogEntry,
  type ChangelogKind,
  type ChangelogRange,
} from '@/changelog/types';

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

function formatDate(value: string): string {
  const [year, month, day] = value.split('-').map(Number);
  if (!year || !month || !day) return value;
  return `${MONTHS[month - 1] ?? month} ${day}, ${year}`;
}

function formatRange(entry: ChangelogEntry): string {
  const start = formatDate(entry.date);
  if (!entry.endDate || entry.endDate === entry.date) return start;
  return `${start} – ${formatDate(entry.endDate)}`;
}

function shortHash(hash: string): string {
  return hash.slice(0, 8);
}

const AREA_STYLES: Record<ChangelogArea, string> = {
  losses: 'border-rose-500/30 bg-rose-500/10 text-rose-200',
  training: 'border-sky-500/30 bg-sky-500/10 text-sky-200',
  datasets: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-200',
  slider: 'border-fuchsia-500/30 bg-fuchsia-500/10 text-fuchsia-200',
  ui: 'border-violet-500/30 bg-violet-500/10 text-violet-200',
  reliability: 'border-amber-500/30 bg-amber-500/10 text-amber-200',
};

const KIND_STYLES: Record<ChangelogKind, string> = {
  feature: 'border-blue-500/30 bg-blue-500/10 text-blue-200',
  improvement: 'border-cyan-500/30 bg-cyan-500/10 text-cyan-200',
  fix: 'border-amber-500/30 bg-amber-500/10 text-amber-200',
  performance: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-200',
};

const TYPE_STYLES: Record<string, string> = {
  feat: 'text-sky-300',
  fix: 'text-amber-300',
  perf: 'text-emerald-300',
  refactor: 'text-violet-300',
  docs: 'text-cyan-300',
  test: 'text-gray-400',
  chore: 'text-gray-500',
  build: 'text-gray-500',
  ci: 'text-gray-500',
  style: 'text-gray-500',
  revert: 'text-rose-300',
  merge: 'text-gray-500',
  other: 'text-gray-400',
};

const AREA_ORDER: ChangelogArea[] = ['losses', 'training', 'datasets', 'ui', 'reliability'];
const KIND_ORDER: ChangelogKind[] = ['feature', 'improvement', 'fix', 'performance'];
const DEFAULT_COMMIT_TYPES = new Set(['feat', 'fix', 'perf']);

function Badge({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <span
      className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide ${className ?? ''}`}
    >
      {children}
    </span>
  );
}

/** Render `backticked` spans as inline code without pulling in a markdown parser. */
function InlineText({ text }: { text: string }) {
  const parts = text.split('`');
  return (
    <>
      {parts.map((part, index) =>
        index % 2 === 1 ? (
          <code key={index} className="rounded bg-gray-950/60 px-1 py-0.5 font-mono text-[0.9em] text-gray-200">
            {part}
          </code>
        ) : (
          part
        ),
      )}
    </>
  );
}

function FilterButton({ active, onClick, children }: { active: boolean; onClick: () => void; children: ReactNode }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={active}
      className={`rounded-full border px-2.5 py-1 text-[11px] transition-colors ${
        active
          ? 'border-gray-500 bg-gray-700 text-gray-100'
          : 'border-gray-800 bg-gray-900 text-gray-400 hover:border-gray-700 hover:text-gray-200'
      }`}
    >
      {children}
    </button>
  );
}

function CommitChips({ commits, repoUrl, limit = 6 }: { commits: string[]; repoUrl: string; limit?: number }) {
  const [expanded, setExpanded] = useState(false);
  if (commits.length === 0) return null;
  const visible = expanded ? commits : commits.slice(0, limit);
  const hiddenCount = commits.length - visible.length;
  return (
    <div className="flex flex-wrap items-center gap-1.5">
      {visible.map(hash => (
        <a
          key={hash}
          href={`${repoUrl}/commit/${hash}`}
          target="_blank"
          rel="noreferrer"
          title={`Open commit ${hash} on GitHub`}
          className="rounded border border-gray-700 bg-gray-800 px-1.5 py-0.5 font-mono text-[11px] text-gray-300 transition-colors hover:border-gray-600 hover:text-white"
        >
          {hash}
        </a>
      ))}
      {hiddenCount > 0 ? (
        <button
          type="button"
          onClick={() => setExpanded(true)}
          className="rounded border border-gray-800 px-1.5 py-0.5 text-[11px] text-gray-500 hover:border-gray-700 hover:text-gray-300"
        >
          +{hiddenCount} more
        </button>
      ) : null}
    </div>
  );
}

function WhereLinks({ entry }: { entry: ChangelogEntry }) {
  if (entry.where.length === 0) return null;
  return (
    <div className="mt-3">
      <div className="text-[10px] font-semibold uppercase tracking-wide text-gray-500">Where to find it</div>
      <div className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-xs">
        {entry.where.map(where => {
          if (!where.href) {
            return (
              <span key={where.label} className="text-gray-400">
                {where.label}
              </span>
            );
          }
          if (where.href.startsWith('http')) {
            return (
              <a
                key={where.label}
                href={where.href}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 text-sky-400 underline decoration-sky-500/30 hover:text-sky-300"
              >
                {where.label}
                <ExternalLink className="h-3 w-3" />
              </a>
            );
          }
          return (
            <Link
              key={where.label}
              href={where.href}
              className="text-sky-400 underline decoration-sky-500/30 hover:text-sky-300"
            >
              {where.label}
            </Link>
          );
        })}
      </div>
    </div>
  );
}

export default function ChangelogView({
  entries,
  commits,
  range,
  repoUrl,
  appVersion,
}: {
  entries: ChangelogEntry[];
  commits: ChangelogCommit[];
  range: ChangelogRange;
  repoUrl: string;
  appVersion: string;
}) {
  const [areaFilter, setAreaFilter] = useState<'all' | ChangelogArea>('all');
  const [kindFilter, setKindFilter] = useState<'all' | ChangelogKind>('all');
  const [showAllCommits, setShowAllCommits] = useState(false);
  const [showAllTypes, setShowAllTypes] = useState(false);

  const filteredEntries = useMemo(
    () =>
      entries
        .filter(
          entry =>
            (areaFilter === 'all' || entry.area === areaFilter) && (kindFilter === 'all' || entry.kind === kindFilter),
        )
        .sort((a, b) => (b.endDate ?? b.date).localeCompare(a.endDate ?? a.date)),
    [entries, areaFilter, kindFilter],
  );

  const visibleCommits = useMemo(
    () => (showAllTypes ? commits : commits.filter(commit => DEFAULT_COMMIT_TYPES.has(commit.type))),
    [commits, showAllTypes],
  );

  const oldestDate = commits.length > 0 ? commits[commits.length - 1].date : range.generatedAt;
  const newestDate = commits.length > 0 ? commits[0].date : range.generatedAt;
  const compareUrl = `${repoUrl}/compare/${range.baseCommit}...${range.headCommit}`;

  return (
    <>
      <TopBar>
        <div>
          <h1 className="text-base sm:text-lg">What&apos;s New</h1>
        </div>
        <div className="flex-1"></div>
        <div className="flex items-center gap-2 pr-1 text-xs text-gray-500">
          <span className="rounded border border-gray-800 bg-gray-900 px-2 py-1 font-mono">v{appVersion}</span>
        </div>
      </TopBar>
      <MainContent>
        <div className="mx-auto max-w-5xl space-y-5 pb-10">
          <section className="rounded-lg border border-gray-800 bg-gray-900 p-5">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <h2 className="flex items-center gap-2 text-lg font-semibold text-gray-100">
                  <Sparkles className="h-4 w-4 text-sky-400" />
                  Changes in this build
                </h2>
                <p className="mt-1 text-sm text-gray-400">
                  Fork work since upstream v{range.baseVersion} ({shortHash(range.baseCommit)}) on branch{' '}
                  <code className="rounded bg-gray-950/60 px-1 py-0.5 font-mono text-[11px] text-gray-300">
                    {range.branch}
                  </code>
                  .
                </p>
              </div>
              <div className="flex flex-col items-end gap-1 text-xs">
                <a
                  href={compareUrl}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 text-sky-400 hover:text-sky-300"
                >
                  Compare on GitHub
                  <ExternalLink className="h-3 w-3" />
                </a>
                <a
                  href={`${repoUrl}/commit/${range.headCommit}`}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 font-mono text-[11px] text-gray-500 hover:text-gray-300"
                >
                  <GitBranch className="h-3 w-3" />
                  {shortHash(range.headCommit)}
                </a>
              </div>
            </div>
            <div className="mt-4 flex flex-wrap gap-x-6 gap-y-1 border-t border-gray-800 pt-3 text-xs text-gray-400">
              <span>
                <strong className="text-gray-200">{entries.length}</strong> highlighted changes
              </span>
              <span>
                <strong className="text-gray-200">{commits.length}</strong> non-merge commits
              </span>
              <span>
                {formatDate(oldestDate)} – {formatDate(newestDate)}
              </span>
            </div>
          </section>

          <section className="space-y-2">
            <div className="flex flex-wrap items-center gap-2">
              <span className="w-12 text-[10px] font-semibold uppercase tracking-wide text-gray-500">Kind</span>
              <FilterButton active={kindFilter === 'all'} onClick={() => setKindFilter('all')}>
                All
              </FilterButton>
              {KIND_ORDER.map(kind => (
                <FilterButton key={kind} active={kindFilter === kind} onClick={() => setKindFilter(kind)}>
                  {CHANGELOG_KIND_LABELS[kind]}
                </FilterButton>
              ))}
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <span className="w-12 text-[10px] font-semibold uppercase tracking-wide text-gray-500">Area</span>
              <FilterButton active={areaFilter === 'all'} onClick={() => setAreaFilter('all')}>
                All
              </FilterButton>
              {AREA_ORDER.map(area => (
                <FilterButton key={area} active={areaFilter === area} onClick={() => setAreaFilter(area)}>
                  {CHANGELOG_AREA_LABELS[area]}
                </FilterButton>
              ))}
            </div>
          </section>

          <section className="space-y-3">
            {filteredEntries.length === 0 ? (
              <div className="rounded-lg border border-dashed border-gray-800 bg-gray-900/50 p-6 text-center text-sm text-gray-500">
                No entries match these filters.
              </div>
            ) : (
              filteredEntries.map(entry => (
                <article key={entry.id} className="rounded-lg border border-gray-800 bg-gray-900 p-4 sm:p-5">
                  <div className="flex flex-wrap items-center gap-2">
                    <Badge className={AREA_STYLES[entry.area]}>{CHANGELOG_AREA_LABELS[entry.area]}</Badge>
                    <Badge className={KIND_STYLES[entry.kind]}>{CHANGELOG_KIND_LABELS[entry.kind]}</Badge>
                    <span className="text-[11px] text-gray-500">{formatRange(entry)}</span>
                  </div>
                  <h3 className="mt-2 text-base font-semibold text-gray-100">{entry.title}</h3>
                  <p className="mt-1 text-sm leading-relaxed text-gray-300">
                    <InlineText text={entry.summary} />
                  </p>
                  {entry.bullets && entry.bullets.length > 0 ? (
                    <ul className="mt-2 space-y-1 text-sm text-gray-400">
                      {entry.bullets.map(bullet => (
                        <li key={bullet} className="flex gap-2">
                          <span className="mt-[7px] h-1 w-1 shrink-0 rounded-full bg-gray-600" />
                          <span>
                            <InlineText text={bullet} />
                          </span>
                        </li>
                      ))}
                    </ul>
                  ) : null}
                  <WhereLinks entry={entry} />
                  {entry.configKeys && entry.configKeys.length > 0 ? (
                    <div className="mt-3">
                      <div className="text-[10px] font-semibold uppercase tracking-wide text-gray-500">Config</div>
                      <div className="mt-1 flex flex-wrap gap-1.5">
                        {entry.configKeys.map(key => (
                          <code
                            key={key}
                            className="rounded border border-gray-800 bg-gray-950/60 px-1.5 py-0.5 font-mono text-[11px] text-gray-300"
                          >
                            {key}
                          </code>
                        ))}
                      </div>
                    </div>
                  ) : null}
                  {entry.commits.length > 0 ? (
                    <div className="mt-3 flex flex-wrap items-center gap-2">
                      <span className="text-[10px] font-semibold uppercase tracking-wide text-gray-500">Commits</span>
                      <CommitChips commits={entry.commits} repoUrl={repoUrl} />
                    </div>
                  ) : null}
                </article>
              ))
            )}
          </section>

          <section className="overflow-hidden rounded-lg border border-gray-800 bg-gray-900">
            <button
              type="button"
              onClick={() => setShowAllCommits(value => !value)}
              aria-expanded={showAllCommits}
              className="flex w-full items-center justify-between gap-3 p-4 text-left hover:bg-gray-800/40"
            >
              <div>
                <h2 className="text-sm font-semibold text-gray-100">All commits in this range</h2>
                <p className="mt-0.5 text-xs text-gray-500">
                  {commits.length} non-merge commits from {shortHash(range.baseCommit)} to {shortHash(range.headCommit)}
                  . Default view hides chores, tests, docs, and refactors.
                </p>
              </div>
              <ChevronDown
                className={`h-4 w-4 shrink-0 text-gray-500 transition-transform ${showAllCommits ? 'rotate-180' : ''}`}
              />
            </button>
            {showAllCommits ? (
              <div className="border-t border-gray-800">
                <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2">
                  <label className="flex cursor-pointer items-center gap-2 text-xs text-gray-400">
                    <input
                      type="checkbox"
                      checked={showAllTypes}
                      onChange={event => setShowAllTypes(event.target.checked)}
                      className="h-3.5 w-3.5 rounded border-gray-700 bg-gray-900"
                    />
                    Show chores, tests, docs, and refactors
                  </label>
                  <span className="text-[11px] text-gray-500">{visibleCommits.length} shown</span>
                </div>
                <div className="divide-y divide-gray-800 border-t border-gray-800">
                  {visibleCommits.map(commit => (
                    <div
                      key={commit.hash}
                      className="flex flex-col gap-1 px-4 py-2 text-sm sm:flex-row sm:items-baseline sm:gap-3"
                    >
                      <span className="shrink-0 text-[11px] text-gray-500 sm:w-24">{formatDate(commit.date)}</span>
                      <span
                        className={`shrink-0 font-mono text-[11px] sm:w-28 ${TYPE_STYLES[commit.type] ?? 'text-gray-400'}`}
                      >
                        {commit.type}
                        {commit.scope ? `(${commit.scope})` : ''}
                      </span>
                      <span className="flex-1 text-gray-300">{commit.subject}</span>
                      <a
                        href={`${repoUrl}/commit/${commit.hash}`}
                        target="_blank"
                        rel="noreferrer"
                        className="shrink-0 font-mono text-[11px] text-gray-500 hover:text-sky-400"
                      >
                        {commit.shortHash}
                      </a>
                    </div>
                  ))}
                </div>
              </div>
            ) : null}
          </section>

          <p className="text-[11px] leading-relaxed text-gray-500">
            Generated {formatDate(range.generatedAt)} from {shortHash(range.baseCommit)}..{shortHash(range.headCommit)}{' '}
            on <code className="font-mono text-gray-400">{range.branch}</code>. Regenerate with{' '}
            <code className="rounded bg-gray-900 px-1 py-0.5 font-mono text-gray-400">
              python scripts/generate_changelog.py
            </code>{' '}
            after syncing.
          </p>
        </div>
      </MainContent>
    </>
  );
}
