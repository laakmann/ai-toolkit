'use client';

import { useEffect, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { Modal } from '@/components/Modal';

interface Props {
  isOpen: boolean;
  onClose: () => void;
  count: number;
  datasets: string[];
  onPromote: (datasetName: string, captionExt: string) => Promise<void>;
}

export default function PromoteDialog({ isOpen, onClose, count, datasets, onPromote }: Props) {
  const [datasetName, setDatasetName] = useState('');
  const [captionExt, setCaptionExt] = useState('auto');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!isOpen) return;
    setDatasetName(datasets[0] || 'evaluations');
    setCaptionExt('auto');
    setBusy(false);
    setError(null);
  }, [isOpen, datasets]);

  const submit = async () => {
    if (!datasetName.trim()) {
      setError('Enter a dataset name.');
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await onPromote(datasetName.trim(), captionExt === 'auto' ? '' : captionExt);
      onClose();
    } catch (err: any) {
      setError(err?.response?.data?.error || err?.message || String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Modal isOpen={isOpen} onClose={onClose} title="Add result to a dataset" size="md">
      <div className="space-y-3 text-sm text-gray-200">
        <p className="text-xs text-gray-400">
          Copy {count} generated image{count === 1 ? '' : 's'} and the prompt as its caption into a dataset. The
          evaluation run stays where it is, so you can still compare it later.
        </p>
        <label className="flex flex-col gap-1">
          <span className="text-[11px] uppercase tracking-wide text-gray-400">Dataset</span>
          <input
            list="evaluate-dataset-names"
            value={datasetName}
            onChange={event => setDatasetName(event.target.value)}
            placeholder="existing or new dataset name"
            className="bg-gray-950 border border-gray-700 rounded px-2 py-1.5 text-sm text-gray-100 outline-none focus:border-blue-500"
          />
          <datalist id="evaluate-dataset-names">
            {datasets.map(name => (
              <option key={name} value={name} />
            ))}
          </datalist>
        </label>
        <label className="flex flex-col gap-1">
          <span className="text-[11px] uppercase tracking-wide text-gray-400">Caption file</span>
          <select
            value={captionExt}
            onChange={event => setCaptionExt(event.target.value)}
            className="bg-gray-950 border border-gray-700 rounded px-2 py-1.5 text-sm text-gray-100 outline-none focus:border-blue-500"
          >
            <option value="auto">Auto (json for Ideogram captions, else txt)</option>
            <option value="txt">txt</option>
            <option value="json">json</option>
            <option value="caption">caption</option>
          </select>
        </label>
        <p className="text-[10px] text-gray-600">
          The prompt used for the result is written as the caption. The target image is not copied.
        </p>
        {error && <div className="rounded border border-rose-900 bg-rose-950/40 p-2 text-xs text-rose-200">{error}</div>}
        <div className="flex justify-end gap-2">
          <button
            type="button"
            onClick={onClose}
            className="px-3 py-1.5 rounded-md bg-gray-800 hover:bg-gray-700 text-sm text-gray-200"
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={submit}
            disabled={busy}
            className="px-3 py-1.5 rounded-md bg-emerald-700 hover:bg-emerald-600 text-sm text-white disabled:opacity-40 flex items-center gap-2"
          >
            {busy && <Loader2 className="w-3.5 h-3.5 animate-spin" />} Copy to dataset
          </button>
        </div>
      </div>
    </Modal>
  );
}
