'use client';

import { Loader2, RotateCcw, Sparkles, Tags } from 'lucide-react';
import { NumberInput, SelectInput, TextAreaInput } from '@/components/formInputs';
import { aspectLabel } from '@/helpers/evaluation';
import type { CheckpointChoice } from '@/helpers/previewJob';
import type { EvalSampleSettings, SizeMode } from './types';

interface Props {
  checkpoints: CheckpointChoice[];
  checkpointPath: string;
  onCheckpointChange: (path: string) => void;
  prompt: string;
  onPromptChange: (prompt: string) => void;
  promptModified: boolean;
  onResetPrompt: () => void;
  targetWidth: number | null;
  targetHeight: number | null;
  sample: EvalSampleSettings;
  onSampleChange: (next: Partial<EvalSampleSettings>) => void;
  sizeMode: SizeMode;
  onSizeModeChange: (mode: SizeMode) => void;
  generatedSize: { width: number; height: number };
  onGenerate: () => void;
  onCancel: () => void;
  onQueue: () => void;
  running: boolean;
  ready: boolean;
  hasImage: boolean;
  warnings: string[];
  reason: string | null;
  onEditCaption: () => void;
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
  onResetPrompt,
  targetWidth,
  targetHeight,
  sample,
  onSampleChange,
  sizeMode,
  onSizeModeChange,
  generatedSize,
  onGenerate,
  onCancel,
  onQueue,
  running,
  ready,
  hasImage,
  warnings,
  reason,
  onEditCaption,
}: Props) {
  const targetLabel =
    targetWidth && targetHeight ? `${targetWidth}×${targetHeight} · ${aspectLabel(targetWidth, targetHeight)}` : 'unknown';

  return (
    <div className="space-y-2">
      <div className="rounded-lg border border-gray-800 bg-gray-900/50 p-2 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-wide text-gray-400">Checkpoint</span>
          {checkpoints.length === 0 && <span className="text-[10px] text-amber-300">none saved</span>}
        </div>
        <select
          value={checkpointPath}
          onChange={event => onCheckpointChange(event.target.value)}
          disabled={running || checkpoints.length === 0}
          className="w-full bg-gray-950 border border-gray-700 rounded px-2 py-1.5 text-xs text-gray-100 outline-none focus:border-blue-500"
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

      <div className="rounded-lg border border-gray-800 bg-gray-900/50 p-2 space-y-1.5">
        <div className="flex items-center gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-wide text-gray-400 flex-1">Prompt</span>
          {promptModified ? (
            <span className="rounded bg-amber-950/80 text-amber-200 px-1 py-0.5 text-[10px]">modified</span>
          ) : (
            <span className="text-[10px] text-emerald-400">caption</span>
          )}
          <button
            type="button"
            onClick={onResetPrompt}
            disabled={!hasImage || running}
            title="Reset the prompt to the image caption"
            className="text-gray-500 hover:text-gray-200 disabled:opacity-30"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={onEditCaption}
            disabled={!hasImage || running}
            title="Edit the dataset caption and Ideogram boxes"
            className="text-gray-500 hover:text-gray-200 disabled:opacity-30"
          >
            <Tags className="w-3.5 h-3.5" />
          </button>
        </div>
        <TextAreaInput
          value={prompt}
          onChange={onPromptChange}
          rows={7}
          disabled={running}
          placeholder="Prompt from the dataset caption"
        />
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
          <ModeButton active={sizeMode === 'aspect'} onClick={() => onSizeModeChange('aspect')} title="Preserve aspect at about one megapixel">
            Aspect ~1MP
          </ModeButton>
          <ModeButton active={sizeMode === 'exact'} onClick={() => onSizeModeChange('exact')} title="Use the target's own size, rounded down to the model multiple">
            Exact
          </ModeButton>
          <ModeButton active={sizeMode === 'custom'} onClick={() => onSizeModeChange('custom')}>
            Custom
          </ModeButton>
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
            disabled={running}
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
            disabled={running}
          />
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
            disabled={running}
          />
          <NumberInput
            label="Guidance"
            value={sample.guidance_scale}
            onChange={value => onSampleChange({ guidance_scale: Math.max(1, Math.min(30, value || 1)) })}
            min={1}
            max={30}
            disabled={running}
          />
          <NumberInput
            label="Seed (-1 random)"
            value={sample.seed}
            onChange={value => onSampleChange({ seed: Math.min(4294967295, Math.max(-1, value || -1)) })}
            min={-1}
            max={4294967295}
            disabled={running}
          />
          <SelectInput
            label="Negative"
            value={sample.negative_prompt ? 'custom' : 'none'}
            onChange={value => {
              if (value === 'none') onSampleChange({ negative_prompt: '' });
            }}
            options={[
              { value: 'none', label: 'none' },
              ...(sample.negative_prompt ? [{ value: 'custom', label: 'custom' }] : []),
            ]}
            disabled={running}
          />
        </div>
        <TextAreaInput
          label="Negative prompt"
          value={sample.negative_prompt}
          onChange={value => onSampleChange({ negative_prompt: value })}
          rows={2}
          disabled={running}
        />
      </div>

      {warnings.map(warning => (
        <div key={warning} className="rounded border border-amber-900 bg-amber-950/30 px-2 py-1 text-[10px] text-amber-200">
          {warning}
        </div>
      ))}
      {reason && (
        <div className="rounded border border-rose-900 bg-rose-950/30 px-2 py-1 text-[10px] text-rose-200">
          {reason}
        </div>
      )}

      <div className="flex gap-2">
        <button
          type="button"
          onClick={running ? onCancel : onGenerate}
          disabled={!hasImage || (!running && (!ready || !prompt.trim()))}
          className={`flex-1 px-3 py-2 rounded-md text-sm flex items-center justify-center gap-2 disabled:opacity-40 ${
            running ? 'bg-red-800 hover:bg-red-700 text-white' : 'bg-blue-700 hover:bg-blue-600 text-white'
          }`}
          title={running ? 'Cancel the current generation' : 'Generate this prompt'}
        >
          {running ? <Loader2 className="w-4 h-4 animate-spin" /> : <Sparkles className="w-4 h-4" />}
          {running ? 'Cancel' : 'Generate'}
        </button>
        <button
          type="button"
          onClick={onQueue}
          disabled={!hasImage || running || !ready}
          className="px-2.5 py-2 rounded-md text-xs bg-gray-800 hover:bg-gray-700 text-gray-200 disabled:opacity-40"
          title="Queue this image against one or more checkpoints"
        >
          Queue…
        </button>
      </div>
    </div>
  );
}
