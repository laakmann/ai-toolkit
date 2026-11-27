'use client';

import React from 'react';
import { AlertTriangle, ChevronDown, ChevronLeft, Clock3, Loader2, Pause, Play, RotateCcw, X } from 'lucide-react';
import { Button } from '@headlessui/react';
import type { GenerateQueueItem, QueueCounts } from './generateQueue';

interface GenerateQueueCardProps {
  queue: GenerateQueueItem[];
  counts: QueueCounts;
  open: boolean;
  onToggle: () => void;
  engineReady: boolean;
  engineStarting: boolean;
  engineBusy: boolean;
  paused: boolean;
  autoStartEngine: boolean;
  progressPercent: number | null;
  activeItemId: string | null;
  onPause: () => void;
  onResume: () => void;
  onStartEngineAndRun: () => void;
  onToggleAutoStart: (value: boolean) => void;
  onClearWaiting: () => void;
  onClearFailed: () => void;
  onRemove: (id: string) => void;
  onRetry: (id: string) => void;
  onLoadSettings: (item: GenerateQueueItem) => void;
}

const statusIcon = (item: GenerateQueueItem, activeItemId: string | null) => {
  if (item.status === 'running') return <Loader2 className="w-3.5 h-3.5 shrink-0 animate-spin text-blue-400" />;
  if (item.status === 'error') return <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-rose-400" />;
  if (item.status === 'interrupted') return <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-amber-400" />;
  return <Clock3 className={`w-3.5 h-3.5 shrink-0 ${item.id === activeItemId ? 'text-blue-400' : 'text-gray-500'}`} />;
};

export default function GenerateQueueCard({
  queue,
  counts,
  open,
  onToggle,
  engineReady,
  engineStarting,
  engineBusy,
  paused,
  autoStartEngine,
  progressPercent,
  activeItemId,
  onPause,
  onResume,
  onStartEngineAndRun,
  onToggleAutoStart,
  onClearWaiting,
  onClearFailed,
  onRemove,
  onRetry,
  onLoadSettings,
}: GenerateQueueCardProps) {
  const failed = counts.error + counts.interrupted;
  const subtitle = counts.total ? `${counts.active} waiting/running${failed ? ` · ${failed} failed` : ''}` : 'empty';

  return (
    <div className="bg-gray-900 rounded-xl border border-gray-800">
      <button
        type="button"
        onClick={onToggle}
        className="w-full flex items-center justify-between gap-2 px-3 py-1.5 text-xs text-gray-200 font-semibold"
      >
        <span className="flex items-baseline gap-2 min-w-0">
          <span>Queue</span>
          <span className="text-[11px] font-normal text-gray-500 truncate">{subtitle}</span>
        </span>
        {open ? <ChevronDown className="w-4 h-4 text-gray-400" /> : <ChevronLeft className="w-4 h-4 text-gray-400" />}
      </button>
      <div className={open ? 'px-3 pb-3 space-y-2' : 'hidden'}>
        <div className="flex items-center gap-1.5">
          {engineReady ? (
            paused ? (
              <Button
                onClick={onResume}
                className="flex-1 px-2 py-1 rounded-md bg-blue-700 hover:bg-blue-600 text-white text-xs flex items-center justify-center gap-1"
              >
                <Play className="w-3.5 h-3.5" /> Resume queue
              </Button>
            ) : (
              <Button
                onClick={onPause}
                disabled={!counts.active}
                className="flex-1 px-2 py-1 rounded-md bg-gray-800 hover:bg-gray-700 disabled:opacity-40 text-gray-200 text-xs flex items-center justify-center gap-1"
              >
                <Pause className="w-3.5 h-3.5" /> Pause after current
              </Button>
            )
          ) : (
            <Button
              onClick={onStartEngineAndRun}
              disabled={engineStarting || engineBusy}
              className="flex-1 px-2 py-1 rounded-md bg-blue-700 hover:bg-blue-600 disabled:opacity-40 text-white text-xs flex items-center justify-center gap-1"
            >
              {engineStarting ? (
                <>
                  <Loader2 className="w-3.5 h-3.5 animate-spin" /> Starting engine…
                </>
              ) : (
                <>
                  <Play className="w-3.5 h-3.5" /> Start engine &amp; run queue
                </>
              )}
            </Button>
          )}
        </div>

        <label className="flex items-start gap-2 text-[11px] text-gray-400 cursor-pointer">
          <input
            type="checkbox"
            checked={autoStartEngine}
            onChange={e => onToggleAutoStart(e.target.checked)}
            className="mt-0.5 accent-blue-600"
          />
          <span>
            Start the engine automatically when I queue
            <span className="block text-[10px] text-gray-500">
              The engine job joins the normal queue and starts after training and other queued jobs.
            </span>
          </span>
        </label>

        {!engineReady && !engineStarting && (
          <div className="text-[10px] text-gray-500">
            Queueing works while the engine is off. Nothing runs until it is started.
          </div>
        )}

        {counts.pending + counts.running + counts.error + counts.interrupted === 0 ? (
          <div className="text-[11px] text-gray-600 px-1">No queued generations.</div>
        ) : (
          <>
            <div className="max-h-56 overflow-y-auto space-y-1.5 pr-0.5">
              {queue.map((item, index) => {
                const canRetry = item.status === 'error' || item.status === 'interrupted';
                const isRunning = item.status === 'running';
                return (
                  <div
                    key={item.id}
                    className={`rounded-md border px-2 py-1.5 ${
                      isRunning ? 'border-blue-800/80 bg-blue-950/30' : 'border-gray-800 bg-gray-950/60'
                    }`}
                  >
                    <div className="flex items-start gap-1.5">
                      {statusIcon(item, activeItemId)}
                      <div className="min-w-0 flex-1">
                        <div
                          className={`truncate text-[11px] ${item.status === 'error' ? 'text-rose-200' : 'text-gray-200'}`}
                          title={item.prompt || '(no prompt)'}
                        >
                          {item.prompt || '(no prompt)'}
                        </div>
                        <div className="flex items-center gap-1 text-[10px] text-gray-500 min-w-0">
                          <span className="shrink-0">#{index + 1}</span>
                          <span className="truncate" title={item.arch}>
                            {item.arch}
                          </span>
                          {isRunning && progressPercent !== null && (
                            <span className="shrink-0 tabular-nums text-blue-300">· {progressPercent}%</span>
                          )}
                          {item.status === 'interrupted' && (
                            <span className="shrink-0 text-amber-400">· interrupted</span>
                          )}
                          {item.error && (
                            <span className="truncate text-rose-400" title={item.error}>
                              · {item.error}
                            </span>
                          )}
                        </div>
                      </div>
                      <div className="flex shrink-0 items-center gap-0.5">
                        {canRetry && (
                          <button
                            type="button"
                            onClick={() => onRetry(item.id)}
                            title="Retry this generation"
                            className="p-1 rounded text-gray-400 hover:text-blue-300 hover:bg-gray-800"
                          >
                            <RotateCcw className="w-3 h-3" />
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => onLoadSettings(item)}
                          title="Load these settings into the form"
                          className="p-1 rounded text-gray-400 hover:text-gray-100 hover:bg-gray-800 text-[10px] font-medium"
                        >
                          Load
                        </button>
                        <button
                          type="button"
                          onClick={() => onRemove(item.id)}
                          title="Remove from the queue"
                          className="p-1 rounded text-gray-500 hover:text-rose-300 hover:bg-gray-800"
                        >
                          <X className="w-3 h-3" />
                        </button>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
            <div className="flex items-center gap-2 text-[10px]">
              {counts.pending > 0 && (
                <button
                  type="button"
                  onClick={onClearWaiting}
                  className="text-gray-500 hover:text-gray-200"
                  title="Remove waiting items; the active run keeps going"
                >
                  Clear waiting
                </button>
              )}
              {counts.error + counts.interrupted > 0 && (
                <button
                  type="button"
                  onClick={onClearFailed}
                  className="text-gray-500 hover:text-gray-200"
                  title="Remove failed and interrupted items"
                >
                  Clear failed
                </button>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
