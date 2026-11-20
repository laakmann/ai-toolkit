'use client';

import { useCallback, useEffect, useMemo, useState } from 'react';
import { Dialog, DialogBackdrop, DialogPanel, DialogTitle, Button } from '@headlessui/react';
import { Job } from '@prisma/client';
import { FaArrowDown, FaArrowUp, FaEye, FaPlus, FaSave, FaTimes, FaTrash } from 'react-icons/fa';
import classNames from 'classnames';
import { apiClient } from '@/utils/api';
import { JobConfig, SampleItem } from '@/types';
import { ensureSampleIds } from '@/utils/sampleIds';
import SamplePreviewModal from './SamplePreviewModal';

interface Props {
  job: Job;
  open: boolean;
  onClose: () => void;
  onSaved?: () => void;
}

interface SaveResult {
  applied: 'next_step' | 'next_run';
  warnings: string[];
}

const cloneRows = (rows: SampleItem[]): SampleItem[] => rows.map(row => ({ ...row }));

const errorText = (error: any): string =>
  error?.response?.data?.error || error?.response?.data?.message || error?.message || String(error);

/**
 * In-place editor for a training job's sample prompts.
 *
 * Rows carry a stable `id`, so deleting or reordering never renames another
 * sample's column. The API decides whether a running job can reload the new
 * prompts now or only on the next run.
 */
export default function SamplePromptEditor({ job, open, onClose, onSaved }: Props) {
  const jobConfig = useMemo<JobConfig | null>(() => {
    try {
      return JSON.parse(job.job_config) as JobConfig;
    } catch {
      return null;
    }
  }, [job.job_config]);

  const processConfig = jobConfig?.config.process[0];
  const sampleConfig = processConfig?.sample;
  const train = processConfig?.train;

  const [rows, setRows] = useState<SampleItem[]>([]);
  const [savedRows, setSavedRows] = useState<SampleItem[]>([]);
  const [status, setStatus] = useState<'idle' | 'saving' | 'saved' | 'error'>('idle');
  const [message, setMessage] = useState<string | null>(null);
  const [result, setResult] = useState<SaveResult | null>(null);
  // row index whose preview modal is open; the modal uses the unsaved prompt
  const [previewIndex, setPreviewIndex] = useState<number | null>(null);

  // Load the current prompts every time the modal opens. Deliberately not
  // reactive to `job.job_config`: the 5s job poll would otherwise overwrite
  // text the user is still typing.
  useEffect(() => {
    if (!open) {
      setPreviewIndex(null);
      return;
    }
    const initial: SampleItem[] = Array.isArray(sampleConfig?.samples)
      ? cloneRows(sampleConfig.samples)
      : Array.isArray(sampleConfig?.prompts)
        ? sampleConfig.prompts.map(prompt => ({ prompt }))
        : [];
    ensureSampleIds(initial);
    setRows(initial);
    setSavedRows(cloneRows(initial));
    setStatus('idle');
    setMessage(null);
    setResult(null);
    setPreviewIndex(null);
  }, [open, job.id]);

  const dirty = useMemo(() => JSON.stringify(rows) !== JSON.stringify(savedRows), [rows, savedRows]);

  const textEncoderUnavailable = Boolean(train?.unload_text_encoder) || Boolean(train?.cache_text_embeddings);

  const updateRow = useCallback((index: number, patch: Partial<SampleItem>) => {
    setRows(previous => previous.map((row, i) => (i === index ? { ...row, ...patch } : row)));
  }, []);

  const moveRow = useCallback((index: number, delta: number) => {
    setRows(previous => {
      const next = [...previous];
      const target = index + delta;
      if (target < 0 || target >= next.length) return previous;
      [next[index], next[target]] = [next[target], next[index]];
      return next;
    });
  }, []);

  const removeRow = useCallback((index: number) => {
    setRows(previous => previous.filter((_, i) => i !== index));
  }, []);

  const addRow = useCallback(() => {
    setRows(previous => [...previous, { prompt: '' }]);
  }, []);

  const save = useCallback(async () => {
    if (status === 'saving') return;
    setStatus('saving');
    setMessage(null);
    try {
      const res = await apiClient.put(`/api/jobs/${job.id}/sample-prompts`, { samples: rows });
      const data = res.data;
      setResult({
        applied: data.applied === 'next_step' ? 'next_step' : 'next_run',
        warnings: Array.isArray(data.warnings) ? data.warnings : [],
      });
      // the server may have assigned IDs to newly added rows
      const saved: SampleItem[] = Array.isArray(data.samples) ? data.samples : cloneRows(rows);
      setRows(cloneRows(saved));
      setSavedRows(cloneRows(saved));
      setStatus('saved');
      onSaved?.();
    } catch (error) {
      setStatus('error');
      setMessage(errorText(error));
    }
  }, [job.id, rows, status, onSaved]);

  const effectiveSummary = useCallback(
    (row: SampleItem, index: number) => {
      const width = row.width ?? sampleConfig?.width ?? '?';
      const height = row.height ?? sampleConfig?.height ?? '?';
      const baseSeed = sampleConfig?.walk_seed ? (sampleConfig?.seed ?? 0) + index : sampleConfig?.seed;
      const seed = row.seed ?? baseSeed ?? '?';
      return `${width} × ${height} · seed ${seed}`;
    },
    [sampleConfig],
  );

  return (
    <>
      <Dialog open={open} onClose={onClose} className="relative z-30">
      <DialogBackdrop
        transition
        className="fixed inset-0 bg-gray-900/75 transition-opacity data-closed:opacity-0 data-enter:duration-200 data-enter:ease-out data-leave:duration-150 data-leave:ease-in"
      />
      <div className="fixed inset-0 z-10 w-screen overflow-y-auto p-0 sm:p-4">
        <div className="flex min-h-full items-center justify-center">
          <DialogPanel className="w-full sm:max-w-3xl max-h-[95vh] flex flex-col rounded-none sm:rounded-lg bg-gray-800 text-gray-200 shadow-xl overflow-hidden">
            <div className="flex items-center justify-between gap-3 px-4 py-3 border-b border-gray-700">
              <div className="min-w-0">
                <DialogTitle as="h3" className="text-base font-semibold">
                  Sample Prompts
                </DialogTitle>
                <p className="text-xs text-gray-400 truncate">{job.name}</p>
              </div>
              <Button
                onClick={onClose}
                title="Close"
                className="p-2 rounded hover:bg-gray-700 text-gray-400 hover:text-gray-100"
              >
                <FaTimes />
              </Button>
            </div>

            <div className="px-4 py-2 border-b border-gray-700 flex flex-wrap items-center gap-2 text-xs">
              <span className="text-gray-400">
                {rows.length} prompt{rows.length === 1 ? '' : 's'}
              </span>
              {dirty && (
                <span className="px-2 py-0.5 rounded bg-amber-900/50 text-amber-200">Unsaved changes</span>
              )}
              <div className="flex-1" />
              <Button
                onClick={addRow}
                className="flex items-center gap-1.5 px-3 py-1 rounded bg-gray-700 hover:bg-gray-600"
              >
                <FaPlus /> Add Sample
              </Button>
              <Button
                onClick={save}
                disabled={status === 'saving' || !dirty}
                className={classNames(
                  'flex items-center gap-1.5 px-3 py-1 rounded',
                  status === 'saving' || !dirty
                    ? 'bg-gray-700/50 text-gray-500 cursor-not-allowed'
                    : 'bg-blue-600 hover:bg-blue-500 text-white',
                )}
              >
                <FaSave /> {status === 'saving' ? 'Saving…' : 'Save'}
              </Button>
            </div>

            {textEncoderUnavailable && (
              <div className="px-4 py-2 text-xs bg-amber-950/40 text-amber-200 border-b border-amber-900/50">
                This job unloads the text encoder or caches its embeddings. Prompt edits are saved immediately
                but can only apply when the job is resumed, because prompts are pre-encoded.
              </div>
            )}

            <div className="overflow-y-auto px-4 py-3 space-y-3">
              {rows.length === 0 && (
                <p className="text-sm text-gray-400 py-6 text-center">
                  No sample prompts. Add one to start generating sample images during training.
                </p>
              )}
              {rows.map((row, index) => (
                <div key={row.id ?? `row-${index}`} className="rounded-lg border border-gray-700 bg-gray-900/40 p-3">
                  <div className="flex items-start gap-3">
                    <div className="flex flex-col items-center gap-1 pt-1 text-gray-500">
                      <span className="text-[11px] font-mono tabular-nums">{index + 1}</span>
                      <button
                        type="button"
                        onClick={() => moveRow(index, -1)}
                        disabled={index === 0}
                        title="Move up"
                        className={classNames(
                          'p-1 rounded hover:bg-gray-700 hover:text-gray-200',
                          index === 0 && 'opacity-30 cursor-not-allowed',
                        )}
                      >
                        <FaArrowUp />
                      </button>
                      <button
                        type="button"
                        onClick={() => moveRow(index, 1)}
                        disabled={index === rows.length - 1}
                        title="Move down"
                        className={classNames(
                          'p-1 rounded hover:bg-gray-700 hover:text-gray-200',
                          index === rows.length - 1 && 'opacity-30 cursor-not-allowed',
                        )}
                      >
                        <FaArrowDown />
                      </button>
                    </div>

                    <div className="flex-1 min-w-0">
                      <textarea
                        value={row.prompt ?? ''}
                        onChange={event => updateRow(index, { prompt: event.target.value })}
                        rows={3}
                        spellCheck={false}
                        placeholder="Prompt for this sample slot"
                        className="w-full resize-y rounded bg-gray-950 border border-gray-700 px-3 py-2 text-sm text-gray-100 focus:outline-none focus:border-blue-500"
                      />
                      <div className="mt-1 flex items-center justify-between gap-2 text-[11px] text-gray-500">
                        <span>{effectiveSummary(row, index)}</span>
                        <span className="font-mono truncate" title={row.id}>
                          {row.id ?? 'new'}
                        </span>
                      </div>
                    </div>

                    <div className="flex flex-col items-center gap-1 mt-1">
                      <button
                        type="button"
                        onClick={() => setPreviewIndex(index)}
                        title="Preview this prompt with a saved checkpoint"
                        className="p-2 rounded text-gray-400 hover:bg-gray-700 hover:text-gray-100"
                      >
                        <FaEye />
                      </button>
                      <button
                        type="button"
                        onClick={() => removeRow(index)}
                        title="Delete prompt"
                        className="p-2 rounded text-gray-500 hover:bg-red-950/50 hover:text-red-300"
                      >
                        <FaTrash />
                      </button>
                    </div>
                  </div>
                </div>
              ))}
            </div>

            <div className="px-4 py-3 border-t border-gray-700 space-y-2 text-xs">
              <p className="text-gray-500">
                Deleting a prompt removes its column from future rounds. Historical sample images are kept.
                Reordering only affects future rounds; existing images stay attached to the prompt that made
                them.
              </p>

              {status === 'error' && message && (
                <p className="rounded bg-red-950/50 border border-red-900 px-3 py-2 text-red-200">{message}</p>
              )}

              {status === 'saved' && result && (
                <div className="space-y-1">
                  <p
                    className={classNames(
                      'rounded px-3 py-2 border',
                      result.applied === 'next_step'
                        ? 'bg-green-950/40 border-green-900 text-green-200'
                        : 'bg-amber-950/40 border-amber-900 text-amber-200',
                    )}
                  >
                    {result.applied === 'next_step'
                      ? 'Saved. The running trainer reloads these prompts on its next sampling round.'
                      : 'Saved. These prompts apply the next time the job runs.'}
                  </p>
                  {result.warnings.map((warning, i) => (
                    <p key={i} className="rounded bg-amber-950/40 border border-amber-900 px-3 py-2 text-amber-200">
                      {warning}
                    </p>
                  ))}
                </div>
              )}
            </div>
          </DialogPanel>
        </div>
      </div>
      </Dialog>
      {previewIndex !== null && rows[previewIndex] && (
        <SamplePreviewModal
          key={rows[previewIndex].id ?? previewIndex}
          job={job}
          open
          onClose={() => setPreviewIndex(null)}
          sample={rows[previewIndex]}
          sampleIndex={previewIndex}
          prompt={rows[previewIndex].prompt ?? ''}
        />
      )}
    </>
  );
}
