'use client';

import { useEffect, useMemo, useState } from 'react';
import { Loader2, Plus, Trash2 } from 'lucide-react';
import { Modal } from '@/components/Modal';
import { TextInput } from '@/components/formInputs';
import { openConfirm } from '@/components/ConfirmModal';
import { apiClient } from '@/utils/api';
import { useModelArchs } from '@/extensions/modelArchs';
import { getGenerateDefaults } from '@/app/jobs/new/options';
import type { EvaluationDatasetSummary } from './types';

interface JobChoice {
  id: string;
  name: string;
  status: string;
  updated_at: string;
  supports_lora: boolean;
}

interface Props {
  isOpen: boolean;
  onClose: () => void;
  initialDataset?: string | null;
  onOpenJob: (jobId: string) => void;
  onOpenContext: (contextId: string) => void;
}

export default function ContextDialog({ isOpen, onClose, initialDataset, onOpenJob, onOpenContext }: Props) {
  const { archs } = useModelArchs();
  const imageArchs = useMemo(() => archs.filter(arch => arch.group !== 'llm'), [archs]);
  const [datasets, setDatasets] = useState<EvaluationDatasetSummary[]>([]);
  const [allJobs, setAllJobs] = useState<JobChoice[]>([]);
  const [status, setStatus] = useState<'idle' | 'loading' | 'success' | 'error'>('idle');
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState('');
  const [selectedName, setSelectedName] = useState<string>('');
  const [contextMode, setContextMode] = useState<'base' | 'job'>('base');
  const [linkedJobId, setLinkedJobId] = useState('');
  const [arch, setArch] = useState('');
  const [modelPath, setModelPath] = useState('');
  const [triggerWord, setTriggerWord] = useState('');
  const [busy, setBusy] = useState(false);

  const load = async () => {
    setStatus('loading');
    setError(null);
    try {
      const response = await apiClient.get('/api/evaluate/datasets');
      const list: EvaluationDatasetSummary[] = response.data.datasets || [];
      setDatasets(list);
      setAllJobs(Array.isArray(response.data.jobs) ? response.data.jobs : []);
      setSelectedName(current => current || initialDataset || list[0]?.name || '');
      setStatus('success');
    } catch (err: any) {
      setStatus('error');
      setError(err?.response?.data?.error || err?.message || String(err));
    }
  };

  useEffect(() => {
    if (!isOpen) return;
    setFilter('');
    setSelectedName(initialDataset || '');
    setContextMode('base');
    setLinkedJobId('');
    setError(null);
    setBusy(false);
    load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isOpen, initialDataset]);

  useEffect(() => {
    if (!isOpen || imageArchs.length === 0 || arch) return;
    const preferred = imageArchs.find(entry => entry.name === 'zimage') || imageArchs[0];
    setArch(preferred.name);
  }, [isOpen, imageArchs, arch]);

  const selected = datasets.find(dataset => dataset.name === selectedName) || null;
  const selectedArch = imageArchs.find(entry => entry.name === arch) || null;
  const defaults = useMemo(() => (selectedArch ? getGenerateDefaults(selectedArch) : null), [selectedArch]);
  const selectedJob = allJobs.find(job => job.id === linkedJobId) || null;
  const loraJobs = useMemo(() => allJobs.filter(job => job.supports_lora), [allJobs]);

  useEffect(() => {
    if (contextMode !== 'job' || linkedJobId) return;
    const preferred =
      selected?.jobs.find(job => loraJobs.some(candidate => candidate.id === job.id))?.id || loraJobs[0]?.id || '';
    if (preferred) setLinkedJobId(preferred);
  }, [contextMode, linkedJobId, selected, loraJobs]);

  useEffect(() => {
    if (!defaults) return;
    setModelPath(typeof defaults.model.name_or_path === 'string' ? defaults.model.name_or_path : '');
  }, [defaults]);

  const filtered = useMemo(() => {
    const query = filter.trim().toLowerCase();
    if (!query) return datasets;
    return datasets.filter(dataset => dataset.name.toLowerCase().includes(query));
  }, [datasets, filter]);

  const createContext = async () => {
    if (!selected) {
      setError('Pick a dataset.');
      return;
    }
    if (contextMode === 'base' && (!selectedArch || !defaults)) {
      setError('Pick a dataset and a model architecture.');
      return;
    }
    if (contextMode === 'job' && !selectedJob) {
      setError('Pick a training job with LoRA checkpoints.');
      return;
    }
    setBusy(true);
    setError(null);
    try {
      let response;
      if (contextMode === 'job' && selectedJob) {
        response = await apiClient.post('/api/evaluate/contexts', {
          name: `${selected.name} · ${selectedJob.name}`,
          dataset: selected.name,
          jobId: selectedJob.id,
          triggerWord: triggerWord.trim() || null,
        });
      } else if (selectedArch && defaults) {
        const model = { ...defaults.model };
        if (modelPath.trim()) model.name_or_path = modelPath.trim();
        else delete model.name_or_path;
        response = await apiClient.post('/api/evaluate/contexts', {
          name: `${selected.name} · ${selectedArch.label}`,
          dataset: selected.name,
          arch: selectedArch.name,
          model,
          sample: defaults.sample,
          triggerWord: triggerWord.trim() || null,
        });
      }
      const contextId = response?.data?.context?.id;
      if (!contextId) throw new Error('The server did not return a context id.');
      onOpenContext(contextId);
      onClose();
    } catch (err: any) {
      setError(err?.response?.data?.error || err?.message || String(err));
    } finally {
      setBusy(false);
    }
  };

  const deleteContext = (id: string) => {
    const context = datasets.flatMap(dataset => dataset.contexts).find(item => item.id === id);
    openConfirm({
      title: 'Delete evaluation context',
      message: `Delete "${context?.name || id}" and its evaluation runs? The dataset images are not touched.`,
      type: 'warning',
      confirmText: 'Delete',
      onConfirm: async () => {
        try {
          await apiClient.delete('/api/evaluate/contexts', { params: { id } });
          await load();
        } catch (err: any) {
          setError(err?.response?.data?.error || err?.message || String(err));
        }
      },
    });
  };

  return (
    <Modal isOpen={isOpen} onClose={onClose} title="Evaluate a dataset" size="xl">
      <div className="grid grid-cols-1 gap-3 text-sm text-gray-200 md:grid-cols-[240px_1fr]">
        <div className="min-w-0">
          <TextInput label="Filter datasets" value={filter} onChange={setFilter} placeholder="name" />
          <div className="mt-2 max-h-[50vh] overflow-y-auto rounded border border-gray-800 bg-gray-950/50 p-1">
            {status === 'loading' && (
              <div className="flex items-center gap-2 p-2 text-xs text-gray-500">
                <Loader2 className="w-3.5 h-3.5 animate-spin" /> Loading datasets…
              </div>
            )}
            {status === 'success' && filtered.length === 0 && (
              <div className="p-2 text-xs text-gray-600">No datasets match.</div>
            )}
            {filtered.map(dataset => (
              <button
                key={dataset.name}
                type="button"
                onClick={() => setSelectedName(dataset.name)}
                className={`w-full rounded px-2 py-1.5 text-left text-xs ${
                  dataset.name === selectedName ? 'bg-blue-950/60 text-blue-200' : 'text-gray-300 hover:bg-gray-900'
                }`}
              >
                <div className="truncate">{dataset.name}</div>
                <div className="text-[10px] text-gray-500">
                  {dataset.jobs.length} job{dataset.jobs.length === 1 ? '' : 's'} · {dataset.contexts.length} base
                  context{dataset.contexts.length === 1 ? '' : 's'}
                </div>
              </button>
            ))}
          </div>
        </div>

        <div className="min-w-0 space-y-3">
          {!selected ? (
            <div className="rounded border border-dashed border-gray-800 p-4 text-xs text-gray-600">
              Pick a dataset to see its jobs and saved base-model contexts.
            </div>
          ) : (
            <>
              <div>
                <div className="text-[11px] font-semibold uppercase tracking-wide text-gray-400">Training jobs</div>
                <div className="mt-1 space-y-1">
                  {selected.jobs.length === 0 && (
                    <div className="rounded border border-dashed border-gray-800 p-2 text-xs text-gray-600">
                      No training job uses this dataset.
                    </div>
                  )}
                  {selected.jobs.map(job => (
                    <button
                      key={job.id}
                      type="button"
                      onClick={() => {
                        onOpenJob(job.id);
                        onClose();
                      }}
                      className="w-full flex items-center gap-2 rounded border border-gray-800 bg-gray-900/50 px-2 py-1.5 text-left hover:border-blue-700"
                    >
                      <span className="min-w-0 flex-1 truncate text-xs text-gray-200">{job.name}</span>
                      <span className="text-[10px] text-gray-500">{job.status}</span>
                    </button>
                  ))}
                </div>
              </div>

              {selected.contexts.length > 0 && (
                <div>
                  <div className="text-[11px] font-semibold uppercase tracking-wide text-gray-400">
                    Saved dataset contexts
                  </div>
                  <div className="mt-1 space-y-1">
                    {selected.contexts.map(context => (
                      <div
                        key={context.id}
                        className="flex items-center gap-2 rounded border border-gray-800 bg-gray-900/50 px-2 py-1.5"
                      >
                        <button
                          type="button"
                          onClick={() => {
                            onOpenContext(context.id);
                            onClose();
                          }}
                          className="min-w-0 flex-1 text-left"
                        >
                          <div className="truncate text-xs text-gray-200">{context.name}</div>
                          <div className="text-[10px] text-gray-500">
                            {context.linked_job ? `LoRA from ${context.linked_job.name}` : context.arch}
                          </div>
                        </button>
                        <button
                          type="button"
                          onClick={() => deleteContext(context.id)}
                          className="text-gray-600 hover:text-rose-300"
                          title="Delete this context and its runs"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <div className="rounded border border-gray-800 bg-gray-900/40 p-2">
                <div className="flex items-center gap-2">
                  <span className="text-[11px] font-semibold uppercase tracking-wide text-gray-400 flex-1">
                    New dataset context
                  </span>
                  <Plus className="w-3.5 h-3.5 text-gray-600" />
                </div>
                <div className="mt-2 flex rounded-md border border-gray-800 overflow-hidden">
                  <button
                    type="button"
                    onClick={() => setContextMode('base')}
                    className={`flex-1 px-2 py-1 text-[11px] ${
                      contextMode === 'base' ? 'bg-blue-950/60 text-blue-200' : 'text-gray-400 hover:bg-gray-900'
                    }`}
                  >
                    Base model
                  </button>
                  <button
                    type="button"
                    onClick={() => setContextMode('job')}
                    className={`flex-1 px-2 py-1 text-[11px] ${
                      contextMode === 'job' ? 'bg-blue-950/60 text-blue-200' : 'text-gray-400 hover:bg-gray-900'
                    }`}
                  >
                    Job checkpoints
                  </button>
                </div>

                {contextMode === 'base' ? (
                  <div className="mt-2 grid grid-cols-1 gap-2 sm:grid-cols-2">
                    <label className="flex flex-col gap-0.5">
                      <span className="text-[10px] text-gray-400">Architecture</span>
                      <select
                        value={arch}
                        onChange={event => setArch(event.target.value)}
                        className="bg-gray-950 border border-gray-700 rounded px-2 py-1.5 text-xs text-gray-100"
                      >
                        {imageArchs.map(entry => (
                          <option key={entry.name} value={entry.name}>
                            {entry.label}
                          </option>
                        ))}
                      </select>
                    </label>
                    <TextInput label="Base model path" value={modelPath} onChange={setModelPath} />
                    <TextInput label="Trigger word (optional)" value={triggerWord} onChange={setTriggerWord} />
                  </div>
                ) : (
                  <div className="mt-2 grid grid-cols-1 gap-2 sm:grid-cols-2">
                    <label className="flex flex-col gap-0.5 sm:col-span-2">
                      <span className="text-[10px] text-gray-400">Use checkpoints from</span>
                      <select
                        value={linkedJobId}
                        onChange={event => setLinkedJobId(event.target.value)}
                        className="bg-gray-950 border border-gray-700 rounded px-2 py-1.5 text-xs text-gray-100"
                      >
                        {loraJobs.length === 0 && <option value="">No jobs with LoRA checkpoints</option>}
                        {loraJobs.map(job => (
                          <option key={job.id} value={job.id}>
                            {job.name} ({job.status})
                          </option>
                        ))}
                      </select>
                    </label>
                    <TextInput label="Trigger word (optional)" value={triggerWord} onChange={setTriggerWord} />
                  </div>
                )}

                <div className="mt-2 flex items-center gap-2">
                  <p className="flex-1 text-[10px] text-gray-600">
                    {contextMode === 'job'
                      ? 'Reads this job’s model, sampling defaults, and checkpoints. The job config and its datasets are not changed.'
                      : 'Creates a saved dataset + base-model context under DATA_ROOT/evaluations. It never enters the training queue.'}
                  </p>
                  <button
                    type="button"
                    onClick={createContext}
                    disabled={busy || (contextMode === 'base' ? !selectedArch : !selectedJob)}
                    className="px-2.5 py-1.5 rounded bg-emerald-700 hover:bg-emerald-600 text-xs text-white disabled:opacity-40 flex items-center gap-1"
                  >
                    {busy && <Loader2 className="w-3 h-3 animate-spin" />} Open
                  </button>
                </div>
              </div>
            </>
          )}

          {error && (
            <div className="rounded border border-rose-900 bg-rose-950/40 p-2 text-xs text-rose-200">{error}</div>
          )}
        </div>
      </div>
    </Modal>
  );
}
