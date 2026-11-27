'use client';

import { Download, FolderPlus } from 'lucide-react';
import { aspectLabel, evaluationResultFilename } from '@/helpers/evaluation';
import { encodeFilePathForUrl } from '@/utils/basic';
import type { EvaluationRunSummary } from './types';
import RunReviewControls from './RunReviewControls';

interface Props {
  runs: EvaluationRunSummary[];
  selectedRunId: string | null;
  empty: string;
  hint?: string;
  onOpen: (run: EvaluationRunSummary) => void;
  onToggleStar: (run: EvaluationRunSummary) => void;
  onRate: (run: EvaluationRunSummary, rating: number) => void;
  onPromote?: (run: EvaluationRunSummary) => void;
}

const fmtDate = (iso: string) => {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : date.toLocaleString();
};

export default function RunListPanel({
  runs,
  selectedRunId,
  empty,
  hint,
  onOpen,
  onToggleStar,
  onRate,
  onPromote,
}: Props) {
  if (runs.length === 0) {
    return (
      <div className="rounded-lg border border-dashed border-gray-800 p-4 text-center text-[11px] text-gray-600">
        {empty}
      </div>
    );
  }

  return (
    <div className="space-y-1.5">
      {hint && <p className="px-1 text-[10px] text-gray-600">{hint}</p>}
      {runs.map(run => {
        const selected = selectedRunId === run.id;
        const downloadName = evaluationResultFilename({
          checkpointLabel: run.checkpoint_label,
          checkpointStep: run.checkpoint_step,
          sourceFilename: run.source_image_path,
          seed: run.seed,
          runId: run.id,
          resultPath: run.result_path,
        });
        return (
          <div
            key={run.id}
            className={`rounded-lg border p-1.5 ${
              selected ? 'border-blue-600 bg-blue-950/20' : 'border-gray-800 bg-gray-900/40'
            }`}
          >
            <button type="button" onClick={() => onOpen(run)} className="w-full flex gap-2 text-left">
              <div className="flex gap-1 shrink-0">
                <div className="relative">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={`/api/img/${encodeFilePathForUrl(run.source_image_path, 'thumb=1')}`}
                    alt="target"
                    loading="lazy"
                    className="w-11 h-11 rounded object-cover bg-gray-950"
                    title={run.source_image_path}
                  />
                  <span className="absolute bottom-0 left-0 rounded-tr bg-gray-950/85 px-0.5 text-[7px] text-gray-400">
                    target
                  </span>
                </div>
                <div className="relative">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={`/api/img/${encodeFilePathForUrl(run.result_path)}`}
                    alt={run.prompt_preview}
                    loading="lazy"
                    className="w-11 h-11 rounded object-cover bg-gray-950"
                  />
                  <span className="absolute bottom-0 left-0 rounded-tr bg-gray-950/85 px-0.5 text-[7px] text-gray-400">
                    result
                  </span>
                </div>
              </div>
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-1.5">
                  <span className="truncate text-[11px] text-gray-200 flex-1">{run.checkpoint_label}</span>
                  {run.prompt_modified && (
                    <span className="rounded bg-amber-950/80 text-amber-200 px-1 text-[9px]">modified</span>
                  )}
                  {run.promotions.length > 0 && (
                    <span className="rounded bg-emerald-950/80 text-emerald-200 px-1 text-[9px]">dataset</span>
                  )}
                </div>
                <div className="truncate text-[10px] text-gray-500">
                  {run.width && run.height
                    ? `${run.width}×${run.height} · ${aspectLabel(run.width, run.height)} · `
                    : ''}
                  seed {run.seed ?? '?'}
                  {run.seconds != null ? ` · ${run.seconds.toFixed(1)}s` : ''}
                </div>
                <div className="truncate text-[10px] text-gray-600" title={run.prompt_preview}>
                  {run.prompt_preview || '(empty prompt)'}
                </div>
                <div className="truncate text-[9px] text-gray-600">{fmtDate(run.created_at)}</div>
              </div>
            </button>
            <div className="mt-1 flex items-center gap-1">
              <RunReviewControls
                compact
                starred={run.starred}
                rating={run.rating}
                onToggleStar={() => onToggleStar(run)}
                onRate={rating => onRate(run, rating)}
              />
              <div className="flex-1" />
              {onPromote && (
                <button
                  type="button"
                  onClick={() => onPromote(run)}
                  className="flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] text-gray-400 hover:bg-gray-800 hover:text-gray-100"
                  title="Copy this result and its prompt into a dataset"
                >
                  <FolderPlus className="w-3 h-3" /> Dataset
                </button>
              )}
              <a
                href={`/api/img/${encodeFilePathForUrl(run.result_path)}`}
                download={downloadName}
                className="text-gray-500 hover:text-gray-200"
                title={`Download ${downloadName}`}
              >
                <Download className="w-3 h-3" />
              </a>
            </div>
          </div>
        );
      })}
    </div>
  );
}
