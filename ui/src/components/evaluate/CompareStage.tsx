'use client';

import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Columns2, Layers, Maximize2, Square, X } from 'lucide-react';
import { TransformComponent, TransformWrapper } from 'react-zoom-pan-pinch';
import BoundingBoxOverlay, { type OverlayBox } from '@/components/BoundingBoxOverlay';
import { aspectLabel } from '@/helpers/evaluation';

export type CompareMode = 'side' | 'overlay' | 'target' | 'result';

interface MediaInfo {
  url: string;
  label: string;
  width?: number | null;
  height?: number | null;
  filename?: string;
}

interface Props {
  target: MediaInfo;
  result: MediaInfo | null;
  boxes?: OverlayBox[] | null;
  prompt?: string;
  sourcePrompt?: string;
  promptModified?: boolean;
}

const dims = (media: MediaInfo) =>
  media.width && media.height
    ? `${media.width}×${media.height} · ${aspectLabel(media.width, media.height)}`
    : '';

function MediaPane({
  media,
  boxes,
  onExpand,
  empty,
}: {
  media: MediaInfo | null;
  boxes?: OverlayBox[] | null;
  onExpand: (media: MediaInfo) => void;
  empty: string;
}) {
  if (!media) {
    return (
      <div className="flex-1 min-w-0 flex items-center justify-center text-xs text-gray-600 border border-dashed border-gray-800 rounded-lg">
        {empty}
      </div>
    );
  }
  return (
    <div className="flex-1 min-w-0 flex flex-col bg-black/30 rounded-lg border border-gray-800 overflow-hidden">
      <div className="shrink-0 flex items-center gap-2 px-2 py-1 text-[11px] text-gray-400 border-b border-gray-800">
        <span className="truncate flex-1" title={media.label}>
          {media.label}
        </span>
        <span className="text-gray-500 hidden sm:inline">{dims(media)}</span>
        {media.filename && (
          <a
            href={media.url}
            target="_blank"
            rel="noreferrer"
            className="text-gray-500 hover:text-gray-200"
            title="Open original"
          >
            open
          </a>
        )}
        <button
          type="button"
          onClick={() => onExpand(media)}
          className="text-gray-500 hover:text-gray-200"
          title="Expand to full resolution"
        >
          <Maximize2 className="w-3.5 h-3.5" />
        </button>
      </div>
      <div className="flex-1 min-h-0 relative flex items-center justify-center p-2">
        <div className="relative inline-block max-w-full max-h-full">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src={media.url}
            alt={media.filename || media.label}
            className="block max-w-full max-h-full object-contain select-none"
            style={{ maxHeight: 'calc(100vh - 19rem)' }}
          />
          {boxes && boxes.length > 0 && <BoundingBoxOverlay boxes={boxes} />}
        </div>
      </div>
    </div>
  );
}

export default function CompareStage({ target, result, boxes, prompt, sourcePrompt, promptModified }: Props) {
  const [mode, setMode] = useState<CompareMode>('side');
  const [overlay, setOverlay] = useState(50);
  const [lightbox, setLightbox] = useState<MediaInfo | null>(null);
  const [mounted, setMounted] = useState(false);
  const [showBoxes, setShowBoxes] = useState(true);
  const lastResultRef = useRef<string | null>(null);

  useEffect(() => setMounted(true), []);
  useEffect(() => {
    if (!result) setMode('target');
    else if (lastResultRef.current !== result.url) setMode('side');
    lastResultRef.current = result?.url || null;
  }, [result?.url]);

  const modes: { value: CompareMode; label: string; icon: React.ReactNode; disabled?: boolean }[] = [
    { value: 'side', label: 'Side by side', icon: <Columns2 className="w-3.5 h-3.5" />, disabled: !result },
    { value: 'overlay', label: 'Overlay', icon: <Layers className="w-3.5 h-3.5" />, disabled: !result },
    { value: 'target', label: 'Target', icon: <Square className="w-3.5 h-3.5" /> },
    { value: 'result', label: 'Result', icon: <Square className="w-3.5 h-3.5" />, disabled: !result },
  ];

  return (
    <div className="flex-1 min-h-0 flex flex-col">
      <div className="shrink-0 flex items-center gap-1.5 px-2 py-1 border-b border-gray-800 bg-gray-950/40">
        <div className="flex rounded-md border border-gray-800 overflow-hidden">
          {modes.map(entry => (
            <button
              key={entry.value}
              type="button"
              disabled={entry.disabled}
              onClick={() => setMode(entry.value)}
              title={entry.label}
              className={`px-2 py-1 text-[11px] flex items-center gap-1 disabled:opacity-30 ${
                mode === entry.value ? 'bg-gray-700 text-gray-100' : 'text-gray-400 hover:bg-gray-800'
              }`}
            >
              {entry.icon}
              <span className="hidden lg:inline">{entry.label}</span>
            </button>
          ))}
        </div>
        {boxes && boxes.length > 0 && (
          <button
            type="button"
            onClick={() => setShowBoxes(value => !value)}
            className={`px-2 py-1 rounded text-[11px] border ${
              showBoxes ? 'border-blue-700 text-blue-200 bg-blue-950/40' : 'border-gray-800 text-gray-500'
            }`}
            title="Show the source caption's bounding boxes"
          >
            Boxes
          </button>
        )}
        <div className="flex-1" />
        {(prompt || sourcePrompt) && (
          <span className="text-[11px] text-gray-500 truncate max-w-[50%]" title={prompt || sourcePrompt}>
            {promptModified ? 'modified prompt' : 'caption prompt'}
          </span>
        )}
      </div>

      <div className="flex-1 min-h-0 flex gap-2 p-2">
        {mode === 'side' && (
          <>
            <MediaPane
              media={target}
              boxes={showBoxes ? boxes : null}
              onExpand={setLightbox}
              empty="Select an image"
            />
            <MediaPane media={result} onExpand={setLightbox} empty="No evaluation result yet" />
          </>
        )}

        {mode === 'target' && (
          <MediaPane
            media={target}
            boxes={showBoxes ? boxes : null}
            onExpand={setLightbox}
            empty="Select an image"
          />
        )}

        {mode === 'result' && <MediaPane media={result} onExpand={setLightbox} empty="No evaluation result yet" />}

        {mode === 'overlay' && result && (
          <div className="flex-1 min-w-0 flex flex-col bg-black/30 rounded-lg border border-gray-800 overflow-hidden">
            <div className="shrink-0 flex items-center gap-2 px-2 py-1 text-[11px] text-gray-400 border-b border-gray-800">
              <span className="truncate flex-1" title={`${target.label} ↔ ${result.label}`}>
                {target.label} ↔ {result.label}
              </span>
              <span className="text-gray-500">{overlay}%</span>
            </div>
            <div className="flex-1 min-h-0 relative flex items-center justify-center p-2">
              <div className="relative inline-block max-w-full max-h-full">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={target.url}
                  alt={target.label}
                  className="block max-w-full max-h-full object-contain select-none"
                  style={{ maxHeight: 'calc(100vh - 19rem)' }}
                />
                {showBoxes && boxes && boxes.length > 0 && <BoundingBoxOverlay boxes={boxes} />}
                <div
                  className="absolute inset-0 overflow-hidden"
                  style={{ clipPath: `inset(0 0 0 ${overlay}%)` }}
                >
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={result.url}
                    alt={result.label}
                    className="absolute inset-0 w-full h-full object-contain select-none"
                  />
                </div>
                <div
                  className="absolute top-0 bottom-0 w-px bg-white/80 pointer-events-none"
                  style={{ left: `${overlay}%` }}
                />
              </div>
            </div>
            <div className="shrink-0 px-3 pb-2">
              <input
                type="range"
                min={0}
                max={100}
                value={overlay}
                onChange={event => setOverlay(Number(event.target.value))}
                className="w-full accent-blue-500"
                aria-label="Overlay position"
              />
            </div>
          </div>
        )}
      </div>

      {(prompt || sourcePrompt) && (
        <div className="shrink-0 px-3 pb-2">
          <div className="rounded border border-gray-800 bg-gray-950/50 px-2 py-1.5">
            <div className="flex items-center gap-2 text-[10px] uppercase tracking-wide text-gray-500">
              <span>Prompt</span>
              {promptModified ? (
                <span className="normal-case tracking-normal rounded bg-amber-950/80 text-amber-200 px-1">
                  modified from caption
                </span>
              ) : (
                <span className="normal-case tracking-normal text-emerald-400">matches caption</span>
              )}
            </div>
            <div className="mt-0.5 line-clamp-2 text-[11px] text-gray-300" title={prompt || sourcePrompt}>
              {prompt || sourcePrompt}
            </div>
          </div>
        </div>
      )}

      {mounted &&
        lightbox &&
        createPortal(
          <div
            className="fixed inset-0 z-[70] bg-black/95 flex items-center justify-center"
            onClick={() => setLightbox(null)}
          >
            <button
              type="button"
              onClick={() => setLightbox(null)}
              className="absolute top-3 right-3 z-10 p-2 rounded-full bg-gray-900/80 text-gray-300 hover:text-white"
              title="Close"
            >
              <X className="w-5 h-5" />
            </button>
            <div className="absolute top-3 left-3 z-10 text-xs text-gray-400 bg-gray-950/80 rounded px-2 py-1">
              {lightbox.label} {dims(lightbox)}
            </div>
            <div className="w-full h-full p-4" onClick={event => event.stopPropagation()}>
              <TransformWrapper initialScale={1} minScale={1} maxScale={8} wheel={{ step: 0.2 }}>
                <TransformComponent wrapperClass="!w-full !h-full" contentClass="!w-full !h-full">
                  <div className="w-full h-full flex items-center justify-center">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={lightbox.url}
                      alt={lightbox.label}
                      className="max-w-full max-h-full object-contain"
                      draggable={false}
                    />
                  </div>
                </TransformComponent>
              </TransformWrapper>
            </div>
          </div>,
          document.body,
        )}
    </div>
  );
}
