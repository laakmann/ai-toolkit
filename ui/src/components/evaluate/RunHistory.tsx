'use client';

import { Copy, FolderPlus, RotateCcw, Trash2 } from 'lucide-react';
import { aspectLabel } from '@/helpers/evaluation';
import { encodeFilePathForUrl } from '@/utils/basic';
import type { EvaluationRunSummary } from './types';

interface Props {
  runs: EvaluationRunSummary[];
  selectedRunId: string | null;
  onSelect: (run: EvaluationRunSummary) => void;
  onLoadSettings: (run: EvaluationRunSummary) => void;
  onRepeat: (run: EvaluationRunSummary) => void;
  onPromote: (run: EvaluationRunSummary) => void;
  onDelete: (run: EvaluationRunSummary) => void;
}

const fmtDate = (iso: string) => {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : date.toLocaleString();
};

export default function RunHistory({
  runs,
  selectedRunId,
  onSelect,
  onLoadSettings,
  onRepeat,
  onPromote,
  onDelete,
}: Props) {
  if (runs.length === 0) {
    return (
      <div className="rounded-lg border border-dashed border-gray-800 p-4 text-center text-[11px] text-gray-600">
        No runs for this image yet. Generate one, or use different checkpoints to fill this list.
      </div>
    );
  }

  return (
    <div className="space-y-1.5">
      {runs.map(run => {
        const selected = selectedRunId === run.id;
        const promoted = run.promotions.length > 0;
        return (
          <div
            key={run.id}
            className={`rounded-lg border p-1.5 ${
              selected ? 'border-blue-600 bg-blue-950/20' : 'border-gray-800 bg-gray-900/40'
            }`}
          >
            <button type="button" onClick={() => onSelect(run)} className="w-full flex gap-2 text-left">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={`/api/img/${encodeFilePathForUrl(run.result_path)}`}
                alt={run.prompt_preview}
                loading="lazy"
                className="w-14 h-14 rounded object-cover bg-gray-950 shrink-0"
              />
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-1.5">
                  <span className="truncate text-[11px] text-gray-200 flex-1">{run.checkpoint_label}</span>
                  {run.prompt_modified && (
                    <span className="rounded bg-amber-950/80 text-amber-200 px-1 text-[9px]">modified</span>
                  )}
                  {promoted && (
                    <span className="rounded bg-emerald-950/80 text-emerald-200 px-1 text-[9px]">dataset</span>
                  )}
                </div>
                <div className="truncate text-[10px] text-gray-500">
                  {run.width && run.height
                    ? `${run.width}×${run.height} · ${aspectLabel(run.width, run.height)} · `
                    : ''}
                  seed {run.seed ?? '?'}
                  {run.steps ? ` · ${run.steps} steps` : ''}
                  {run.seconds != null ? ` · ${run.seconds.toFixed(1)}s` : ''}
                </div>
                <div className="truncate text-[10px] text-gray-600" title={run.prompt_preview}>
                  {run.prompt_preview || '(empty prompt)'}
                </div>
                <div className="truncate text-[9px] text-gray-600">{fmtDate(run.created_at)}</div>
              </div>
            </button>
            <div className="mt-1 flex items-center gap-1">
              <button
                type="button"
                onClick={() => onLoadSettings(run)}
                className="flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] text-gray-400 hover:bg-gray-800 hover:text-gray-100"
                title="Load this run's prompt and settings into the form"
              >
                <Copy className="w-3 h-3" /> Use settings
              </button>
              <button
                type="button"
                onClick={() => onRepeat(run)}
                className="flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] text-gray-400 hover:bg-gray-800 hover:text-gray-100"
                title="Repeat this prompt against one or more checkpoints"
              >
                <RotateCcw className="w-3 h-3" /> Repeat
              </button>
              <button
                type="button"
                onClick={() => onPromote(run)}
                className="flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] text-gray-400 hover:bg-gray-800 hover:text-gray-100"
                title="Copy this image and its prompt into a dataset"
              >
                <FolderPlus className="w-3 h-3" /> Dataset
              </button>
              <div className="flex-1" />
              <button
                type="button"
                onClick={() => onDelete(run)}
                className="text-gray-600 hover:text-rose-300"
                title="Delete this run"
              >
                <Trash2 className="w-3 h-3" />
              </button>
            </div>
          </div>
        );
      })}
    </div>
  );
}
