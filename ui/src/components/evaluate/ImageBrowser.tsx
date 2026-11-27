'use client';

import { useEffect, useMemo, useState } from 'react';
import { ChevronDown, ImageOff, Loader2, RefreshCw, Search } from 'lucide-react';
import { aspectLabel } from '@/helpers/evaluation';
import { encodeFilePathForUrl } from '@/utils/basic';
import type { EvaluationDataset, EvaluationImage, ImageRunStat } from './types';

export type ImageFilter = 'all' | 'untested' | 'tested' | 'modified';
export type ImageSort = 'last' | 'filename' | 'dataset';
export type SearchScope = 'both' | 'prompt' | 'filename';

interface Props {
  images: EvaluationImage[];
  datasets: EvaluationDataset[];
  selectedDatasets: string[];
  onToggleDataset: (name: string) => void;
  onSelectDatasets: (names: string[]) => void;
  query: string;
  onQueryChange: (query: string) => void;
  scope: SearchScope;
  onScopeChange: (scope: SearchScope) => void;
  status: 'idle' | 'loading' | 'success' | 'error';
  onRefresh: () => void;
  selectedPath: string | null;
  onSelect: (image: EvaluationImage) => void;
  checked: Set<string>;
  onToggleChecked: (path: string) => void;
  onCheckAll: (paths: string[]) => void;
  runsByImage: Map<string, ImageRunStat>;
  onQueueSelected: () => void;
}

const fmtDate = (iso: string | null | undefined) => {
  if (!iso) return '';
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? '' : date.toLocaleDateString();
};

const FILTERS: { value: ImageFilter; label: string }[] = [
  { value: 'all', label: 'All' },
  { value: 'untested', label: 'Untested' },
  { value: 'tested', label: 'Tested' },
  { value: 'modified', label: 'Modified' },
];

const SORTS: { value: ImageSort; label: string }[] = [
  { value: 'last', label: 'Last evaluated' },
  { value: 'filename', label: 'Filename' },
  { value: 'dataset', label: 'Dataset' },
];

export default function ImageBrowser({
  images,
  datasets,
  selectedDatasets,
  onToggleDataset,
  onSelectDatasets,
  query,
  onQueryChange,
  scope,
  onScopeChange,
  status,
  onRefresh,
  selectedPath,
  onSelect,
  checked,
  onToggleChecked,
  onCheckAll,
  runsByImage,
  onQueueSelected,
}: Props) {
  const [filter, setFilter] = useState<ImageFilter>('all');
  const [sort, setSort] = useState<ImageSort>('last');
  const [visibleCount, setVisibleCount] = useState(240);

  useEffect(() => setVisibleCount(240), [images.length, query, filter, sort]);

  const visible = useMemo(() => {
    const filtered = images.filter(image => {
      const stat = runsByImage.get(image.path);
      if (filter === 'untested') return !stat;
      if (filter === 'tested') return !!stat;
      if (filter === 'modified') return !!stat?.modified;
      return true;
    });
    return filtered.sort((a, b) => {
      if (sort === 'filename') return a.filename.localeCompare(b.filename);
      if (sort === 'dataset') return a.dataset.localeCompare(b.dataset) || a.filename.localeCompare(b.filename);
      const sa = runsByImage.get(a.path);
      const sb = runsByImage.get(b.path);
      if (!!sa !== !!sb) return sa ? -1 : 1;
      if (sa && sb && sa.lastAt !== sb.lastAt) return sb.lastAt.localeCompare(sa.lastAt);
      return a.filename.localeCompare(b.filename);
    });
  }, [images, filter, sort, runsByImage]);

  const shown = visible.slice(0, visibleCount);
  const testedCount = useMemo(
    () => images.reduce((total, image) => total + (runsByImage.has(image.path) ? 1 : 0), 0),
    [images, runsByImage],
  );

  return (
    <div className="w-[360px] shrink-0 border-r border-gray-800 bg-gray-950/60 flex flex-col min-h-0">
      <div className="p-2 border-b border-gray-800 space-y-2">
        <div className="flex items-center gap-2">
          <div className="relative flex-1 min-w-0">
            <Search className="w-3.5 h-3.5 absolute left-2 top-2 text-gray-500" />
            <input
              value={query}
              onChange={event => onQueryChange(event.target.value)}
              placeholder="Search prompts or filenames"
              className="w-full pl-7 pr-2 py-1.5 text-xs bg-gray-900 border border-gray-700 rounded-md text-gray-100 outline-none focus:border-blue-500"
            />
          </div>
          <select
            value={scope}
            onChange={event => onScopeChange(event.target.value as SearchScope)}
            className="bg-gray-900 border border-gray-700 rounded-md text-[11px] text-gray-200 px-1.5 py-1.5"
            title="What to search"
          >
            <option value="both">Both</option>
            <option value="prompt">Prompt</option>
            <option value="filename">File</option>
          </select>
          <button
            type="button"
            onClick={onRefresh}
            title="Rebuild the caption index"
            className="p-1.5 rounded-md border border-gray-700 text-gray-400 hover:text-gray-100 hover:bg-gray-800"
          >
            {status === 'loading' ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <RefreshCw className="w-3.5 h-3.5" />
            )}
          </button>
        </div>

        {datasets.length > 1 && (
          <div className="flex items-center gap-1">
            <div className="flex flex-wrap gap-1 flex-1 min-w-0">
              {datasets.map(dataset => {
                const active = selectedDatasets.includes(dataset.name);
                return (
                  <button
                    key={dataset.name}
                    type="button"
                    onClick={event => {
                      if (event.altKey) onSelectDatasets([dataset.name]);
                      else onToggleDataset(dataset.name);
                    }}
                    title={`${dataset.path}\nClick to toggle · Alt-click to show only this dataset`}
                    className={`px-1.5 py-0.5 rounded text-[10px] border ${
                      active
                        ? 'bg-blue-900/40 border-blue-700 text-blue-200'
                        : 'bg-gray-900 border-gray-700 text-gray-500'
                    }`}
                  >
                    {dataset.name}
                  </button>
                );
              })}
            </div>
            <button
              type="button"
              onClick={() => onSelectDatasets(datasets.map(dataset => dataset.name))}
              className="shrink-0 text-[10px] text-gray-500 hover:text-gray-200"
              title="Select all datasets"
            >
              All
            </button>
            <button
              type="button"
              onClick={() => onSelectDatasets([])}
              className="shrink-0 text-[10px] text-gray-500 hover:text-gray-200"
              title="Unselect all datasets"
            >
              None
            </button>
          </div>
        )}

        <div className="flex items-center gap-1 text-[11px]">
          {FILTERS.map(entry => (
            <button
              key={entry.value}
              type="button"
              onClick={() => setFilter(entry.value)}
              className={`px-1.5 py-0.5 rounded ${
                filter === entry.value ? 'bg-gray-700 text-gray-100' : 'text-gray-500 hover:text-gray-300'
              }`}
            >
              {entry.label}
            </button>
          ))}
          <div className="flex-1" />
          <select
            value={sort}
            onChange={event => setSort(event.target.value as ImageSort)}
            className="bg-gray-900 border border-gray-700 rounded text-[11px] text-gray-300 px-1 py-0.5"
            title="Sort images"
          >
            {SORTS.map(entry => (
              <option key={entry.value} value={entry.value}>
                {entry.label}
              </option>
            ))}
          </select>
        </div>

        <div className="flex items-center gap-2 text-[11px] text-gray-500">
          <span>
            {visible.length.toLocaleString()} image{visible.length === 1 ? '' : 's'} · {testedCount.toLocaleString()}{' '}
            tested
          </span>
          <div className="flex-1" />
          <button
            type="button"
            onClick={() => onCheckAll(shown.map(image => image.path))}
            className="text-gray-500 hover:text-gray-200"
          >
            Select shown
          </button>
          <button type="button" onClick={() => onCheckAll([])} className="text-gray-500 hover:text-gray-200">
            Clear
          </button>
        </div>
      </div>

      <div className="flex-1 min-h-0 overflow-y-auto p-2">
        {status === 'error' && (
          <div className="text-xs text-rose-300 bg-rose-950/40 border border-rose-900 rounded p-2">
            Could not load the dataset. Check the path and try Refresh.
          </div>
        )}
        {status === 'success' && visible.length === 0 && (
          <div className="flex flex-col items-center justify-center py-16 text-gray-600 text-xs gap-2">
            <ImageOff className="w-7 h-7" />
            No images match.
          </div>
        )}
        <div className="grid grid-cols-2 gap-2">
          {shown.map(image => {
            const stat = runsByImage.get(image.path);
            const selected = selectedPath === image.path;
            const isChecked = checked.has(image.path);
            return (
              <div
                key={image.path}
                className={`relative group rounded-lg overflow-hidden border bg-gray-900 ${
                  selected ? 'border-blue-500 ring-1 ring-blue-500/40' : 'border-gray-800 hover:border-gray-600'
                }`}
              >
                <button
                  type="button"
                  onClick={() => onSelect(image)}
                  className="block w-full text-left"
                  title={image.path}
                >
                  <div className="relative aspect-square bg-gray-950">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={`/api/img/${encodeFilePathForUrl(image.path, 'thumb=1')}`}
                      alt={image.filename}
                      loading="lazy"
                      className="absolute inset-0 w-full h-full object-cover"
                    />
                    {stat && (
                      <span
                        className="absolute top-1 left-1 rounded bg-gray-950/85 px-1 py-0.5 text-[9px] text-emerald-300"
                        title={`${stat.count} run${stat.count === 1 ? '' : 's'} · last ${fmtDate(stat.lastAt)}`}
                      >
                        {stat.count} run{stat.count === 1 ? '' : 's'}
                      </span>
                    )}
                    {stat?.modified && (
                      <span className="absolute top-1 right-1 rounded bg-amber-950/90 text-amber-200 px-1 py-0.5 text-[9px]">
                        mod
                      </span>
                    )}
                  </div>
                  <div className="px-1.5 py-1">
                    <div className="truncate text-[11px] text-gray-200" title={image.filename}>
                      {image.filename}
                    </div>
                    <div className="truncate text-[10px] text-gray-500">
                      {image.width && image.height
                        ? `${image.width}×${image.height} · ${aspectLabel(image.width, image.height)}`
                        : image.dataset}
                    </div>
                    {stat && (
                      <div className="truncate text-[9px] text-gray-600">
                        last {fmtDate(stat.lastAt)}
                        {stat.lastSeconds != null ? ` · ${stat.lastSeconds.toFixed(1)}s` : ''}
                      </div>
                    )}
                  </div>
                </button>
                <button
                  type="button"
                  onClick={event => {
                    event.stopPropagation();
                    onToggleChecked(image.path);
                  }}
                  title={isChecked ? 'Remove from batch selection' : 'Add to batch selection'}
                  className={`absolute bottom-1 right-1 w-5 h-5 rounded border text-[10px] leading-none flex items-center justify-center ${
                    isChecked
                      ? 'bg-blue-600 border-blue-400 text-white'
                      : 'bg-gray-950/80 border-gray-600 text-gray-500 opacity-0 group-hover:opacity-100'
                  }`}
                >
                  {isChecked ? '✓' : '+'}
                </button>
              </div>
            );
          })}
        </div>
        {visible.length > shown.length && (
          <button
            type="button"
            onClick={() => setVisibleCount(count => count + 240)}
            className="mt-3 w-full py-2 rounded border border-gray-800 text-xs text-gray-400 hover:bg-gray-900 flex items-center justify-center gap-1"
          >
            <ChevronDown className="w-3.5 h-3.5" /> Show {Math.min(240, visible.length - shown.length)} more
          </button>
        )}
      </div>

      {checked.size > 0 && (
        <div className="p-2 border-t border-gray-800 flex items-center gap-2">
          <span className="text-[11px] text-gray-400 flex-1">{checked.size} selected</span>
          <button
            type="button"
            onClick={onQueueSelected}
            className="px-2 py-1 rounded bg-gray-800 hover:bg-gray-700 text-[11px] text-gray-200"
          >
            Queue selected…
          </button>
        </div>
      )}
    </div>
  );
}
