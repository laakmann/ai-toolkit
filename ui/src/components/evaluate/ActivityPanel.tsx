'use client';

import { Loader2, Pause, Play, RotateCcw, Trash2, X } from 'lucide-react';
import { aspectLabel } from '@/helpers/evaluation';
import { encodeFilePathForUrl } from '@/utils/basic';
import type { EvalQueueItem, EvaluationRunSummary } from './types';

interface Props {
  queue: EvalQueueItem[];
  recent: EvaluationRunSummary[];
  running: boolean;
  unreadQueue: number;
  unreadRecent: number;
  onStart: () => void;
  onPause: () => void;
  onClearFinished: () => void;
  onRemove: (id: string) => void;
  onRetry: (id: string) => void;
  onSelectRun: (runId: string, imagePath: string) => void;
}

const statusClass = (status: EvalQueueItem['status']) => {
  switch (status) {
    case 'running':
      return 'text-blue-300';
    case 'done':
      return 'text-emerald-300';
    case 'error':
      return 'text-rose-300';
    case 'cancelled':
      return 'text-gray-500';
    case 'interrupted':
      return 'text-amber-300';
    default:
      return 'text-gray-400';
  }
};

const statusLabel = (item: EvalQueueItem) => {
  if (item.status === 'done') return 'done';
  if (item.status === 'running') return 'running';
  if (item.status === 'error') return item.error || 'error';
  if (item.status === 'interrupted') return 'interrupted';
  return item.status;
};

const secs = (value?: number | null) =>
  typeof value === 'number' && Number.isFinite(value) ? `${value.toFixed(1)}s` : null;

const fmtDate = (iso: string) => {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : date.toLocaleString();
};

export default function ActivityPanel({
  queue,
  recent,
  running,
  unreadQueue,
  unreadRecent,
  onStart,
  onPause,
  onClearFinished,
  onRemove,
  onRetry,
  onSelectRun,
}: Props) {
  const pending = queue.filter(item => item.status === 'pending' || item.status === 'interrupted').length;
  const done = queue.filter(item => item.status === 'done').length;
  const failed = queue.filter(item => item.status === 'error').length;

  return (
    <div className="space-y-2">
      <div className="rounded-lg border border-gray-800 bg-gray-900/50 p-2">
        <div className="flex items-center gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-wide text-gray-400 flex-1">
            Batch queue
            {unreadQueue > 0 && (
              <span className="ml-1.5 inline-flex min-w-4 items-center justify-center rounded-full bg-blue-600 px-1 text-[9px] text-white">
                {unreadQueue}
              </span>
            )}
          </span>
          <span className="text-[10px] text-gray-500">
            {pending} pending · {done} done{failed ? ` · ${failed} failed` : ''}
          </span>
        </div>
        <div className="mt-2 flex flex-wrap gap-1.5">
          {running ? (
            <button
              type="button"
              onClick={onPause}
              className="px-2 py-1 rounded bg-amber-800 hover:bg-amber-700 text-[11px] text-white flex items-center gap-1"
            >
              <Pause className="w-3 h-3" /> Pause after current
            </button>
          ) : (
            <button
              type="button"
              onClick={onStart}
              disabled={pending === 0}
              className="px-2 py-1 rounded bg-blue-700 hover:bg-blue-600 text-[11px] text-white disabled:opacity-40 flex items-center gap-1"
            >
              <Play className="w-3 h-3" /> Resume queue
            </button>
          )}
          <button
            type="button"
            onClick={onClearFinished}
            disabled={running || queue.length === 0}
            className="px-2 py-1 rounded bg-gray-800 hover:bg-gray-700 text-[11px] text-gray-200 disabled:opacity-40"
          >
            Clear finished
          </button>
          <button
            type="button"
            onClick={() => queue.forEach(item => onRemove(item.id))}
            disabled={running || queue.length === 0}
            className="px-2 py-1 rounded bg-gray-800 hover:bg-gray-700 text-[11px] text-gray-200 disabled:opacity-40 flex items-center gap-1"
          >
            <Trash2 className="w-3 h-3" /> Clear all
          </button>
        </div>
        <p className="mt-1.5 text-[10px] text-gray-600">
          Runs are saved as they finish. Closing this tab pauses the queue; pending items resume here when you return.
        </p>
      </div>

      <div className="space-y-1">
        {queue.length === 0 && (
          <div className="rounded border border-dashed border-gray-800 p-3 text-center text-[11px] text-gray-600">
            Click Generate to queue a run, or use Queue… for several images or checkpoints.
          </div>
        )}
        {queue.map(item => {
          const progress = item.progress;
          const pct = progress?.total ? Math.min(100, (progress.step / progress.total) * 100) : null;
          return (
            <div key={item.id} className="rounded border border-gray-800 bg-gray-900/40 px-2 py-1.5">
              <div className="flex items-center gap-2">
                <span
                  className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                    item.status === 'running'
                      ? 'bg-blue-400 animate-pulse'
                      : item.status === 'done'
                        ? 'bg-emerald-400'
                        : item.status === 'error'
                          ? 'bg-rose-400'
                          : item.status === 'interrupted'
                            ? 'bg-amber-400'
                            : 'bg-gray-600'
                  }`}
                />
                <div className="min-w-0 flex-1">
                  <div className="truncate text-[11px] text-gray-200" title={item.imagePath}>
                    {item.imageName}
                  </div>
                  <div className="truncate text-[10px] text-gray-500">
                    {item.checkpoint.label} · {item.sample.width}×{item.sample.height}
                    {item.promptModified ? ' · modified' : ''}
                    {item.seconds ? ` · ${secs(item.seconds)}` : ''}
                  </div>
                  <div className={`truncate text-[10px] ${statusClass(item.status)}`} title={statusLabel(item)}>
                    {item.status === 'running' && <Loader2 className="w-3 h-3 animate-spin inline mr-1" />}
                    {statusLabel(item)}
                  </div>
                  {item.status === 'running' && (
                    <div className="mt-1 flex items-center gap-1.5">
                      <div className="h-1 flex-1 rounded bg-gray-800 overflow-hidden">
                        <div
                          className={`h-1 rounded bg-blue-500 ${pct == null ? 'animate-pulse w-1/3' : ''}`}
                          style={pct == null ? undefined : { width: `${pct}%` }}
                        />
                      </div>
                      {progress?.total ? (
                        <span className="text-[9px] text-blue-300 shrink-0">
                          {progress.step}/{progress.total}
                        </span>
                      ) : null}
                    </div>
                  )}
                </div>
                {item.status === 'done' && item.runId && (
                  <button
                    type="button"
                    onClick={() => onSelectRun(item.runId!, item.imagePath)}
                    className="text-[10px] text-blue-300 hover:text-blue-200"
                  >
                    view
                  </button>
                )}
                {item.status === 'error' || item.status === 'interrupted' || item.status === 'cancelled' ? (
                  <button
                    type="button"
                    onClick={() => onRetry(item.id)}
                    className="text-gray-500 hover:text-gray-200"
                    title="Retry"
                  >
                    <RotateCcw className="w-3 h-3" />
                  </button>
                ) : null}
                <button
                  type="button"
                  onClick={() => onRemove(item.id)}
                  disabled={running && item.status === 'running'}
                  className="text-gray-600 hover:text-rose-300 disabled:opacity-30"
                  title="Remove"
                >
                  <X className="w-3 h-3" />
                </button>
              </div>
              <div className="mt-0.5 truncate pl-3.5 text-[9px] text-gray-600" title={item.prompt}>
                {item.prompt}
              </div>
            </div>
          );
        })}
      </div>

      <div className="pt-1">
        <div className="mb-1 flex items-center gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-wide text-gray-400 flex-1">
            Recently completed
            {unreadRecent > 0 && (
              <span className="ml-1.5 inline-flex min-w-4 items-center justify-center rounded-full bg-emerald-600 px-1 text-[9px] text-white">
                {unreadRecent}
              </span>
            )}
          </span>
          <span className="text-[10px] text-gray-600">{recent.length} run{recent.length === 1 ? '' : 's'}</span>
        </div>
        {recent.length === 0 ? (
          <div className="rounded border border-dashed border-gray-800 p-3 text-center text-[11px] text-gray-600">
            No completed runs yet.
          </div>
        ) : (
          <div className="space-y-1">
            {recent.map(run => (
              <button
                key={run.id}
                type="button"
                onClick={() => onSelectRun(run.id, run.source_image_path)}
                className="w-full flex items-center gap-2 rounded border border-gray-800 bg-gray-900/30 p-1.5 text-left hover:border-gray-600"
                title={run.prompt_preview}
              >
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={`/api/img/${encodeFilePathForUrl(run.result_path)}`}
                  alt={run.prompt_preview}
                  loading="lazy"
                  className="w-10 h-10 rounded object-cover bg-gray-950 shrink-0"
                />
                <div className="min-w-0 flex-1">
                  <div className="truncate text-[11px] text-gray-200">{run.checkpoint_label}</div>
                  <div className="truncate text-[10px] text-gray-500">
                    {run.width && run.height
                      ? `${run.width}×${run.height} · ${aspectLabel(run.width, run.height)} · `
                      : ''}
                    {run.seconds != null ? secs(run.seconds) : `seed ${run.seed ?? '?'}`}
                  </div>
                  <div className="truncate text-[9px] text-gray-600">{fmtDate(run.created_at)}</div>
                </div>
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
