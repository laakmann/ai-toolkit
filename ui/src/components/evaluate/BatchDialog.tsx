'use client';

import { useEffect, useMemo, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { Modal } from '@/components/Modal';
import { apiClient } from '@/utils/api';
import { MEGAPIXEL, exactSizeForTarget, promptPair, sizeForAspect } from '@/helpers/evaluation';
import type { CheckpointChoice } from '@/helpers/previewJob';
import { NumberInput } from '@/components/formInputs';
import type { EvalQueueItem, EvaluationImage, EvalSampleSettings, TriggerMode } from './types';

export type BatchPromptMode = 'current' | 'caption';
export type BatchSizeMode = 'current' | 'aspect' | 'exact';

interface Props {
  isOpen: boolean;
  onClose: () => void;
  title?: string;
  images: EvaluationImage[];
  currentPrompt: string;
  currentSample: EvalSampleSettings;
  checkpoints: CheckpointChoice[];
  initialCheckpointPaths?: string[];
  parentRunId?: string | null;
  defaultPromptMode?: BatchPromptMode;
  defaultSizeMode?: BatchSizeMode;
  megapixels?: number;
  sizeMultiple?: number;
  triggerWord?: string | null;
  triggerMode?: TriggerMode;
  onQueue: (items: EvalQueueItem[]) => void;
}

const sizeForImage = (
  image: EvaluationImage,
  sample: EvalSampleSettings,
  mode: BatchSizeMode,
  megapixels: number,
  multiple: number,
): { width: number; height: number } => {
  if (mode === 'current') return { width: sample.width, height: sample.height };
  if (!image.width || !image.height) return { width: sample.width, height: sample.height };
  return mode === 'exact'
    ? exactSizeForTarget(image.width, image.height, multiple)
    : sizeForAspect(image.width, image.height, { area: megapixels * MEGAPIXEL, multiple });
};

export default function BatchDialog({
  isOpen,
  onClose,
  title,
  images,
  currentPrompt,
  currentSample,
  checkpoints,
  initialCheckpointPaths,
  parentRunId = null,
  defaultPromptMode = 'current',
  defaultSizeMode = 'current',
  megapixels = 1,
  sizeMultiple = 16,
  triggerWord = null,
  triggerMode = 'aitk',
  onQueue,
}: Props) {
  const [checkpointPaths, setCheckpointPaths] = useState<string[]>([]);
  const [promptMode, setPromptMode] = useState<BatchPromptMode>(defaultPromptMode);
  const [sizeMode, setSizeMode] = useState<BatchSizeMode>(defaultSizeMode);
  const [mp, setMp] = useState(megapixels);
  const [trigger, setTrigger] = useState<TriggerMode>(triggerMode);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const allCheckpoints = useMemo<CheckpointChoice[]>(
    () => [{ path: '', filename: '', step: 0, label: 'Base model' }, ...checkpoints],
    [checkpoints],
  );

  useEffect(() => {
    if (!isOpen) return;
    setCheckpointPaths(
      initialCheckpointPaths && initialCheckpointPaths.length > 0
        ? initialCheckpointPaths
        : [allCheckpoints[0]?.path || ''],
    );
    setPromptMode(images.length > 1 ? defaultPromptMode : 'current');
    setSizeMode(images.length > 1 ? (defaultSizeMode === 'current' ? 'aspect' : defaultSizeMode) : defaultSizeMode);
    setMp(megapixels);
    setTrigger(triggerMode);
    setBusy(false);
    setError(null);
  }, [isOpen, images.length, allCheckpoints, initialCheckpointPaths, defaultPromptMode, defaultSizeMode, megapixels, triggerMode]);

  const selectedCheckpoints = useMemo(
    () => allCheckpoints.filter(checkpoint => checkpointPaths.includes(checkpoint.path)),
    [allCheckpoints, checkpointPaths],
  );

  const toggleCheckpoint = (path: string) => {
    setCheckpointPaths(paths => (paths.includes(path) ? paths.filter(item => item !== path) : [...paths, path]));
  };

  const build = async () => {
    setError(null);
    if (images.length === 0) {
      setError('Select at least one image.');
      return;
    }
    if (selectedCheckpoints.length === 0) {
      setError('Select at least one checkpoint.');
      return;
    }
    setBusy(true);
    try {
      const captions = await Promise.all(
        images.map(async image => {
          try {
            const response = await apiClient.post(
              '/api/caption/get',
              { imgPath: image.path, ext: image.caption_ext },
              { transformResponse: [(data: any) => data] },
            );
            const text = typeof response.data === 'string' ? response.data : '';
            return text.trim();
          } catch {
            return '';
          }
        }),
      );
      const prompts = images.map((image, index) =>
        promptMode === 'caption' ? captions[index] || currentPrompt : currentPrompt,
      );
      if (prompts.every(prompt => !prompt.trim())) {
        setError('No prompt is available. Add a caption or enter a prompt first.');
        return;
      }
      const sourcePrompts = images.map((image, index) => captions[index] || prompts[index]);

      const items: EvalQueueItem[] = [];
      images.forEach((image, imageIndex) => {
        const size = sizeForImage(image, currentSample, sizeMode, mp, sizeMultiple);
        const rawPrompt = prompts[imageIndex];
        const itemTrigger = image.trigger_word || triggerWord;
        for (const checkpoint of selectedCheckpoints) {
          const promptState = promptPair(sourcePrompts[imageIndex], rawPrompt);
          items.push({
            id: `${Date.now()}_${imageIndex}_${checkpoint.step ?? 'base'}_${items.length}_${Math.random()
              .toString(36)
              .slice(2, 7)}`,
            imagePath: image.path,
            imageName: image.filename,
            dataset: image.dataset,
            prompt: rawPrompt,
            sourcePrompt: promptState.sourcePrompt,
            captionExt: image.caption_ext,
            checkpoint,
            sample: {
              ...currentSample,
              width: size.width,
              height: size.height,
            },
            targetWidth: image.width,
            targetHeight: image.height,
            parentRunId,
            promptModified: promptState.modified,
            triggerWord: itemTrigger,
            triggerMode: trigger,
            status: 'pending',
          });
        }
      });
      onQueue(items);
      onClose();
    } catch (err: any) {
      setError(err?.response?.data?.error || err?.message || String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Modal isOpen={isOpen} onClose={onClose} title={title || 'Queue evaluation runs'} size="lg">
      <div className="space-y-3 text-sm text-gray-200">
        <div className="text-xs text-gray-400">
          {images.length} image{images.length === 1 ? '' : 's'} × {selectedCheckpoints.length} checkpoint
          {selectedCheckpoints.length === 1 ? '' : 's'} ={' '}
          <span className="text-gray-200">{images.length * selectedCheckpoints.length} run(s)</span>
        </div>

        <div>
          <div className="mb-1 text-[11px] font-semibold uppercase tracking-wide text-gray-400">Checkpoints</div>
          <div className="max-h-40 overflow-y-auto rounded border border-gray-800 bg-gray-950/50 p-1.5 space-y-0.5">
            {checkpoints.length === 0 && (
              <div className="px-1.5 text-[10px] text-amber-300">This context has no saved checkpoints; base model only.</div>
            )}
            {allCheckpoints.map(checkpoint => (
              <label
                key={checkpoint.path}
                className="flex items-center gap-2 rounded px-1.5 py-1 text-xs hover:bg-gray-900 cursor-pointer"
              >
                <input
                  type="checkbox"
                  checked={checkpointPaths.includes(checkpoint.path)}
                  onChange={() => toggleCheckpoint(checkpoint.path)}
                />
                <span className="truncate">{checkpoint.label}</span>
                <span className="ml-auto truncate text-[10px] text-gray-600 max-w-[45%]" title={checkpoint.filename}>
                  {checkpoint.filename}
                </span>
              </label>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <div>
            <div className="mb-1 text-[11px] font-semibold uppercase tracking-wide text-gray-400">Prompt</div>
            <div className="space-y-1 rounded border border-gray-800 bg-gray-950/50 p-2 text-xs">
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="radio"
                  checked={promptMode === 'current'}
                  onChange={() => setPromptMode('current')}
                />
                <span>Use the current prompt for every image</span>
              </label>
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="radio"
                  checked={promptMode === 'caption'}
                  onChange={() => setPromptMode('caption')}
                />
                <span>Use each image&apos;s caption</span>
              </label>
              {promptMode === 'current' && (
                <div className="line-clamp-2 pt-1 text-[10px] text-gray-500" title={currentPrompt}>
                  {currentPrompt || '(empty prompt)'}
                </div>
              )}
            </div>
          </div>

          <div>
            <div className="mb-1 text-[11px] font-semibold uppercase tracking-wide text-gray-400">Sizing</div>
            <div className="space-y-1 rounded border border-gray-800 bg-gray-950/50 p-2 text-xs">
              <label className="flex items-center gap-2 cursor-pointer">
                <input type="radio" checked={sizeMode === 'current'} onChange={() => setSizeMode('current')} />
                <span>
                  Use current settings ({currentSample.width}×{currentSample.height})
                </span>
              </label>
              <label className="flex items-center gap-2 cursor-pointer">
                <input type="radio" checked={sizeMode === 'aspect'} onChange={() => setSizeMode('aspect')} />
                <span>Match each image&apos;s aspect at the megapixels below</span>
              </label>
              <label className="flex items-center gap-2 cursor-pointer">
                <input type="radio" checked={sizeMode === 'exact'} onChange={() => setSizeMode('exact')} />
                <span>Exact target size (rounded to {sizeMultiple}px)</span>
              </label>
              <div className="flex items-end gap-2 pt-1">
                <div className="w-24">
                  <NumberInput
                    label="Megapixels"
                    value={mp}
                    onChange={value => {
                      setSizeMode('aspect');
                      setMp(Math.max(0.1, Math.min(16, value ?? 1)));
                    }}
                    min={0.1}
                    max={16}
                  />
                </div>
                {triggerWord && (
                  <label className="flex flex-1 flex-col gap-0.5">
                    <span className="text-[10px] text-gray-400">Trigger</span>
                    <select
                      value={trigger}
                      onChange={event => setTrigger(event.target.value as TriggerMode)}
                      className="bg-gray-900 border border-gray-700 rounded px-1.5 py-1 text-xs text-gray-200"
                    >
                      <option value="aitk">AITK (add if missing)</option>
                      <option value="tokens">Tokens only</option>
                      <option value="off">Off</option>
                    </select>
                  </label>
                )}
              </div>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-3 gap-2 text-xs">
          <div className="rounded border border-gray-800 bg-gray-950/50 p-2">
            <div className="text-[10px] text-gray-500">Steps</div>
            <div>{currentSample.num_inference_steps}</div>
          </div>
          <div className="rounded border border-gray-800 bg-gray-950/50 p-2">
            <div className="text-[10px] text-gray-500">Guidance</div>
            <div>{currentSample.guidance_scale}</div>
          </div>
          <div className="rounded border border-gray-800 bg-gray-950/50 p-2">
            <div className="text-[10px] text-gray-500">Seed</div>
            <div>{currentSample.seed === -1 ? 'random per run' : currentSample.seed}</div>
          </div>
        </div>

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
            onClick={build}
            disabled={busy}
            className="px-3 py-1.5 rounded-md bg-blue-700 hover:bg-blue-600 text-sm text-white disabled:opacity-40 flex items-center gap-2"
          >
            {busy && <Loader2 className="w-3.5 h-3.5 animate-spin" />} Add to queue
          </button>
        </div>
      </div>
    </Modal>
  );
}
