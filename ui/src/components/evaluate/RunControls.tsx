'use client';

import { Ban, Loader2, Pause, RotateCcw, Sparkles, Tags } from 'lucide-react';
import { NumberInput, TextAreaInput } from '@/components/formInputs';
import { aspectDrift, aspectLabel, type EvalSeedMode } from '@/helpers/evaluation';
import type { CheckpointChoice } from '@/helpers/previewJob';
import type { EvalSampleSettings, SizeMode, TriggerMode } from './types';

interface Props {
  checkpoints: CheckpointChoice[];
  checkpointPath: string;
  onCheckpointChange: (path: string) => void;
  prompt: string;
  onPromptChange: (prompt: string) => void;
  promptModified: boolean;
  editedSinceRun: boolean;
  loadedRunLabel: string | null;
  settingsDirtySinceRun: boolean;
  onResetPrompt: () => void;
  targetWidth: number | null;
  targetHeight: number | null;
  sample: EvalSampleSettings;
  onSampleChange: (next: Partial<EvalSampleSettings>) => void;
  sizeMode: SizeMode;
  onSizeModeChange: (mode: SizeMode) => void;
  megapixels: number;
  onMegapixelsChange: (value: number) => void;
  sizeMultiple: number;
  generatedSize: { width: number; height: number };
  seedMode: EvalSeedMode;
  onSeedModeChange: (mode: EvalSeedMode) => void;
  knownSeed: number | null;
  triggerWord: string | null;
  triggerMode: TriggerMode;
  onTriggerModeChange: (mode: TriggerMode) => void;
  onGenerate: () => void;
  onCancel: () => void;
  onPause: () => void;
  onQueue: () => void;
  running: boolean;
  queueRunning: boolean;
  ready: boolean;
  hasImage: boolean;
  warnings: string[];
  reason: string | null;
  onEditPrompt: () => void;
}

const ModeButton = ({
  active,
  onClick,
  children,
  title,
}: {
  active: boolean;
  onClick: () => void;
  children: React.ReactNode;
  title?: string;
}) => (
  <button
    type="button"
    onClick={onClick}
    title={title}
    className={`flex-1 px-1.5 py-1 rounded text-[10px] border ${
      active ? 'bg-blue-950/60 border-blue-700 text-blue-200' : 'bg-gray-900 border-gray-800 text-gray-500'
    }`}
  >
    {children}
  </button>
);

export default function RunControls({
  checkpoints,
  checkpointPath,
  onCheckpointChange,
  prompt,
  onPromptChange,
  promptModified,
  editedSinceRun,
  loadedRunLabel,
  settingsDirtySinceRun,
  onResetPrompt,
  targetWidth,
  targetHeight,
  sample,
  onSampleChange,
  sizeMode,
  onSizeModeChange,
  megapixels,
  onMegapixelsChange,
  sizeMultiple,
  generatedSize,
  seedMode,
  onSeedModeChange,
  knownSeed,
  triggerWord,
  triggerMode,
  onTriggerModeChange,
  onGenerate,
  onCancel,
  onPause,
  onQueue,
  running,
  queueRunning,
  ready,
  hasImage,
  warnings,
  reason,
  onEditPrompt,
}: Props) {
  const targetLabel =
    targetWidth && targetHeight
      ? `${targetWidth}×${targetHeight} · ${aspectLabel(targetWidth, targetHeight)}`
      : 'unknown';
  const drift =
    targetWidth && targetHeight ? aspectDrift(targetWidth, targetHeight, generatedSize.width, generatedSize.height) : 0;

  return (
    <div className="space-y-2">
      <div className="rounded-lg border border-gray-800 bg-gray-900/50 p-2 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-wide text-gray-400">Checkpoint</span>
          {checkpoints.length === 0 && <span className="text-[10px] text-amber-300">base model</span>}
        </div>
        <select
          value={checkpointPath}
          onChange={event => onCheckpointChange(event.target.value)}
          disabled={checkpoints.length === 0}
          className="w-full bg-gray-950 border border-gray-700 rounded px-2 py-1.5 text-xs text-gray-100 outline-none focus:border-blue-500 disabled:opacity-50"
        >
          <option value="">Base model (no checkpoint)</option>
          {checkpoints.map(checkpoint => (
            <option key={checkpoint.path} value={checkpoint.path}>
              {checkpoint.label}
            </option>
          ))}
        </select>
        <div className="truncate text-[10px] text-gray-600" title={checkpointPath}>
          {checkpointPath || 'No LoRA checkpoint'}
        </div>
      </div>

      <div
        className={`rounded-lg border bg-gray-900/50 p-2 space-y-1.5 ${
          promptModified || editedSinceRun ? 'border-amber-800/80 ring-1 ring-amber-800/30' : 'border-gray-800'
        }`}
      >
        <div className="flex items-center gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-wide text-gray-400 flex-1">Prompt</span>
          {editedSinceRun ? (
            <span
              className="rounded bg-amber-950/80 text-amber-200 px-1 py-0.5 text-[10px]"
              title="Your prompt differs from the run that was loaded"
            >
              edited since run
            </span>
          ) : promptModified ? (
            <span
              className="rounded bg-amber-950/80 text-amber-200 px-1 py-0.5 text-[10px]"
              title="The prompt differs from the target image caption"
            >
              modified from caption
            </span>
          ) : (
            <span className="text-[10px] text-emerald-400">caption</span>
          )}
          {settingsDirtySinceRun && (
            <span
              className="rounded bg-amber-950/60 text-amber-200 px-1 py-0.5 text-[10px]"
              title="Sampling settings differ from the loaded run"
            >
              settings edited
            </span>
          )}
          <button
            type="button"
            onClick={onResetPrompt}
            disabled={!hasImage}
            title="Reset the prompt to the image caption"
            className="text-gray-500 hover:text-gray-200 disabled:opacity-30"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={onEditPrompt}
            disabled={!hasImage}
            title="Open the prompt in the box editor (draft only — the dataset is not modified)"
            className="text-gray-500 hover:text-gray-200 disabled:opacity-30"
          >
            <Tags className="w-3.5 h-3.5" />
          </button>
        </div>
        <TextAreaInput
          value={prompt}
          onChange={onPromptChange}
          rows={7}
          placeholder="Prompt from the dataset caption"
        />
        {loadedRunLabel && (
          <div className="flex items-center gap-2 text-[10px] text-gray-500">
            <span
              className="rounded bg-gray-950/80 px-1 py-0.5 text-blue-300"
              title="Prompt and settings loaded from this run"
            >
              loaded from run
            </span>
            <span className="truncate flex-1" title={loadedRunLabel}>
              {loadedRunLabel}
            </span>
          </div>
        )}
        {triggerWord && (
          <div className="flex items-center gap-2 rounded border border-gray-800 bg-gray-950/60 px-2 py-1">
            <span className="text-[10px] text-gray-500 flex-1 truncate" title={triggerWord}>
              trigger <span className="text-gray-300">{triggerWord}</span>
            </span>
            <select
              value={triggerMode}
              onChange={event => onTriggerModeChange(event.target.value as TriggerMode)}
              className="bg-gray-900 border border-gray-700 rounded text-[10px] text-gray-200 px-1 py-0.5"
              title="How the trigger word is applied to the prompt"
            >
              <option value="aitk">AITK (add if missing)</option>
              <option value="tokens">Tokens only</option>
              <option value="off">Off</option>
            </select>
          </div>
        )}
      </div>

      <div className="rounded-lg border border-gray-800 bg-gray-900/50 p-2 space-y-1.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-wide text-gray-400">Size</span>
          <span className="text-[10px] text-gray-500">
            target {targetLabel} → {generatedSize.width}×{generatedSize.height} ·{' '}
            {aspectLabel(generatedSize.width, generatedSize.height)}
          </span>
        </div>
        <div className="flex gap-1">
          <ModeButton
            active={sizeMode === 'aspect'}
            onClick={() => onSizeModeChange('aspect')}
            title="Preserve aspect at the requested megapixels"
          >
            Aspect
          </ModeButton>
          <ModeButton
            active={sizeMode === 'exact'}
            onClick={() => onSizeModeChange('exact')}
            title="Use the target's own size, rounded down to the model multiple"
          >
            Exact
          </ModeButton>
          <ModeButton active={sizeMode === 'custom'} onClick={() => onSizeModeChange('custom')}>
            Custom
          </ModeButton>
        </div>
        <div className="flex items-end gap-2">
          <div className="flex-1">
            <NumberInput
              label="Megapixels"
              value={megapixels}
              onChange={value => onMegapixelsChange(Math.max(0.1, Math.min(16, value ?? 1)))}
              min={0.1}
              max={16}
              disabled={sizeMode !== 'aspect'}
            />
          </div>
          <div className="flex gap-1 pb-1">
            {[0.5, 1, 2, 4].map(value => (
              <button
                key={value}
                type="button"
                onClick={() => {
                  onSizeModeChange('aspect');
                  onMegapixelsChange(value);
                }}
                className={`px-1.5 py-0.5 rounded text-[10px] border ${
                  sizeMode === 'aspect' && megapixels === value
                    ? 'bg-blue-950/60 border-blue-700 text-blue-200'
                    : 'bg-gray-900 border-gray-800 text-gray-500'
                }`}
              >
                {value}
              </button>
            ))}
          </div>
        </div>
        <div className="grid grid-cols-2 gap-2">
          <NumberInput
            label="Width"
            value={sample.width}
            onChange={value => {
              onSizeModeChange('custom');
              onSampleChange({ width: Math.max(64, value || 64) });
            }}
            min={64}
            max={4096}
          />
          <NumberInput
            label="Height"
            value={sample.height}
            onChange={value => {
              onSizeModeChange('custom');
              onSampleChange({ height: Math.max(64, value || 64) });
            }}
            min={64}
            max={4096}
          />
        </div>
        <div className="flex items-center justify-between text-[10px] text-gray-600">
          <span>Model multiple: {sizeMultiple}px</span>
          {sizeMode !== 'aspect' && (
            <button
              type="button"
              onClick={() => onSizeModeChange('aspect')}
              className="text-blue-300 hover:text-blue-200"
            >
              Reset to target aspect
            </button>
          )}
          {sizeMode === 'aspect' && drift > 0.0075 && (
            <span className="text-amber-300" title="Closest size allowed by the model multiple">
              ratio adjusted {(drift * 100).toFixed(1)}%
            </span>
          )}
        </div>
      </div>

      <div className="rounded-lg border border-gray-800 bg-gray-900/50 p-2 space-y-2">
        <div className="grid grid-cols-2 gap-2">
          <NumberInput
            label="Steps"
            value={sample.num_inference_steps}
            onChange={value => onSampleChange({ num_inference_steps: Math.max(1, Math.min(200, value || 1)) })}
            min={1}
            max={200}
          />
          <NumberInput
            label="Guidance"
            value={sample.guidance_scale}
            onChange={value => onSampleChange({ guidance_scale: Math.max(1, Math.min(30, value || 1)) })}
            min={1}
            max={30}
          />
        </div>
        <div className="rounded border border-gray-800 bg-gray-950/50 p-2 space-y-1.5">
          <div className="flex items-center gap-2">
            <span className="text-[10px] uppercase tracking-wide text-gray-500 flex-1">Seed</span>
            <div className="flex rounded border border-gray-800 overflow-hidden">
              <button
                type="button"
                onClick={() => onSeedModeChange('random')}
                className={`px-2 py-0.5 text-[10px] ${
                  seedMode === 'random' ? 'bg-blue-950/60 text-blue-200' : 'text-gray-500 hover:bg-gray-900'
                }`}
                title="Use a fresh random seed for each run"
              >
                Random
              </button>
              <button
                type="button"
                onClick={() => onSeedModeChange('fixed')}
                className={`px-2 py-0.5 text-[10px] ${
                  seedMode === 'fixed' ? 'bg-blue-950/60 text-blue-200' : 'text-gray-500 hover:bg-gray-900'
                }`}
                title="Reuse the seed remembered for this image"
              >
                Fixed
              </button>
            </div>
          </div>
          {seedMode === 'fixed' ? (
            <NumberInput
              label=""
              value={sample.seed}
              onChange={value => onSampleChange({ seed: Math.min(4294967295, Math.max(0, value || 0)) })}
              min={0}
              max={4294967295}
            />
          ) : (
            <p
              className="text-[10px] text-gray-500"
              title="The last known seed is remembered so switching to Fixed reproduces it"
            >
              Fresh seed each run{knownSeed != null ? ` · last ${knownSeed}` : ''}
            </p>
          )}
        </div>
        <TextAreaInput
          label="Negative prompt"
          value={sample.negative_prompt}
          onChange={value => onSampleChange({ negative_prompt: value })}
          rows={2}
        />
      </div>

      {warnings.map(warning => (
        <div
          key={warning}
          className="rounded border border-amber-900 bg-amber-950/30 px-2 py-1 text-[10px] text-amber-200"
        >
          {warning}
        </div>
      ))}
      {reason && (
        <div className="rounded border border-rose-900 bg-rose-950/30 px-2 py-1 text-[10px] text-rose-200">
          {reason}
        </div>
      )}
      {!ready && (
        <div className="rounded border border-sky-900 bg-sky-950/30 px-2 py-1 text-[10px] text-sky-200">
          The engine is stopped. You can queue runs now; they start after the engine is running.
        </div>
      )}

      <div className="flex gap-2">
        <button
          type="button"
          onClick={onGenerate}
          disabled={!hasImage || !prompt.trim() || !!reason}
          className="flex-1 px-3 py-2 rounded-md text-sm flex items-center justify-center gap-2 disabled:opacity-40 bg-blue-700 hover:bg-blue-600 text-white"
          title="Add this prompt and settings to the queue"
        >
          <Sparkles className="w-4 h-4" />
          Generate
        </button>
        <button
          type="button"
          onClick={onQueue}
          disabled={!hasImage || !!reason}
          className="px-2.5 py-2 rounded-md text-xs bg-gray-800 hover:bg-gray-700 text-gray-200 disabled:opacity-40"
          title="Queue this image against one or more checkpoints"
        >
          Queue…
        </button>
      </div>
      {(running || queueRunning) && (
        <div className="flex gap-2">
          {running && (
            <button
              type="button"
              onClick={onCancel}
              className="flex-1 px-2 py-1.5 rounded-md text-[11px] bg-red-800 hover:bg-red-700 text-white flex items-center justify-center gap-1"
            >
              <Ban className="w-3.5 h-3.5" /> Cancel current
            </button>
          )}
          {queueRunning && (
            <button
              type="button"
              onClick={onPause}
              className="flex-1 px-2 py-1.5 rounded-md text-[11px] bg-amber-800 hover:bg-amber-700 text-white flex items-center justify-center gap-1"
            >
              <Pause className="w-3.5 h-3.5" /> Pause after current
            </button>
          )}
        </div>
      )}
      {running && <Loader2 className="w-3 h-3 animate-spin text-blue-300 mx-auto" />}
    </div>
  );
}
