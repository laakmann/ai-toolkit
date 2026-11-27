'use client';
import { useState, useEffect, useMemo, useCallback, useRef } from 'react';
import { createPortal } from 'react-dom';
import { Dialog, DialogBackdrop, DialogPanel } from '@headlessui/react';
import { SampleConfig, SampleItem } from '@/types';
import { Cog, SquareDashed } from 'lucide-react';
import classNames from 'classnames';
import { Menu, MenuButton, MenuItem, MenuItems } from '@headlessui/react';
import { openConfirm } from './ConfirmModal';
import { apiClient } from '@/utils/api';
import { isVideo, isAudio, isText, encodeFilePathForUrl } from '@/utils/basic';
import { withReadKey } from '@/utils/readKey';
import AudioPlayer from './AudioPlayer';
import { TransformWrapper, TransformComponent } from 'react-zoom-pan-pinch';
import BoundingBoxOverlay, { parseBoundingBoxes } from './BoundingBoxOverlay';
import { type SampleColumn, type SampleRound } from '@/utils/sampleRounds';

interface Props {
  imgPath: string | null; // current image path
  numSamples: number; // number of samples per row
  sampleImages: string[]; // all sample images
  sampleConfig: SampleConfig | null;
  /** Round/slot descriptors; absent for an older API, which keeps positional nav. */
  rounds?: SampleRound[];
  columns?: SampleColumn[];
  onChange: (nextPath: string | null) => void; // parent setter
  refreshSampleImages?: () => void;
}

export default function SampleImageViewer({
  imgPath,
  numSamples,
  sampleImages,
  sampleConfig,
  rounds,
  columns,
  onChange,
  refreshSampleImages,
}: Props) {
  const [mounted, setMounted] = useState(false);
  const [isOpen, setIsOpen] = useState(Boolean(imgPath));
  const [showingControlIdx, setShowingControlIdx] = useState<number | null>(null);
  const [showBoxes, setShowBoxes] = useState<boolean>(false);

  useEffect(() => setMounted(true), []);

  // open/close based on external value
  useEffect(() => {
    setIsOpen(Boolean(imgPath));
  }, [imgPath]);

  // after close, clear parent state post-transition
  useEffect(() => {
    if (!isOpen && imgPath) {
      const t = setTimeout(() => onChange(null), 300);
      return () => clearTimeout(t);
    }
  }, [isOpen, imgPath, onChange]);

  const onCancel = useCallback(() => {
    setShowingControlIdx(null);
    setIsOpen(false);
  }, []);

  const imgInfo = useMemo(() => {
    // handle windows C:\\Apps\\AI-Toolkit\\AI-Toolkit\\output\\LoRA-Name\\samples\\1763563000704__000004000_0.jpg
    const ii = { filename: '', step: 0, promptIdx: 0 };
    if (imgPath) {
      // handle windows
      let filename: string | null = null;
      if (imgPath.includes('\\')) {
        const parts = imgPath.split('\\');
        filename = parts[parts.length - 1];
      } else {
        filename = imgPath.split('/').pop() || null;
      }
      if (!filename) {
        console.error('Filename could not be determined from imgPath:', imgPath);
        return ii;
      }
      ii.filename = filename;
      const parts = filename
        .split('.')[0]
        .split('_')
        .filter(p => p !== '');
      if (parts.length === 3) {
        ii.step = parseInt(parts[1]);
        ii.promptIdx = parseInt(parts[2]);
      } else {
        console.error('Unexpected filename format for sample image:', filename);
      }
    }
    return ii;
  }, [imgPath]);

  // The round/slot this image belongs to. Null means an older API or a
  // filename that could not be grouped; navigation then stays positional.
  const slotInfo = useMemo(() => {
    if (!imgPath || !rounds?.length || !columns?.length) return null;
    for (let roundIndex = rounds.length - 1; roundIndex >= 0; roundIndex--) {
      const round = rounds[roundIndex];
      const slot = round.slots.find(candidate => candidate.path === imgPath);
      if (!slot) continue;
      return {
        roundIndex,
        round,
        slot,
        columnIndex: columns.findIndex(column => column.key === slot.key),
      };
    }
    return null;
  }, [imgPath, rounds, columns]);

  // Legacy configs can carry `prompts` only; normalize for lookups.
  const configSamples = useMemo<SampleItem[]>(() => {
    if (!sampleConfig) return [];
    if (Array.isArray(sampleConfig.samples)) return sampleConfig.samples;
    return (sampleConfig.prompts ?? []).map(prompt => ({ prompt }));
  }, [sampleConfig]);

  // Which slot is this in the *current* config? Used to spot "the prompt was
  // edited after this image was made".
  const currentSampleItem = useMemo<SampleItem | null>(() => {
    if (!sampleConfig) return null;
    if (slotInfo?.slot.id) {
      // an ID that no longer exists means the prompt was deleted; do not fall
      // back to a positional prompt and mislabel the image
      return configSamples.find(sample => sample.id === slotInfo.slot.id) ?? null;
    }
    const index = slotInfo?.slot.index ?? imgInfo.promptIdx;
    if (index < 0 || index >= configSamples.length) return null;
    return configSamples[index];
  }, [sampleConfig, configSamples, imgInfo.promptIdx, slotInfo]);

  // Prefer the prompt recorded when the image was generated; the editor may
  // long since have changed (or removed) the current one.
  const sampleItem = useMemo<SampleItem | null>(() => {
    if (slotInfo) return (slotInfo.slot.sample as unknown as SampleItem | null | undefined) ?? null;
    return currentSampleItem;
  }, [slotInfo, currentSampleItem]);

  const setImageAtIndex = useCallback(
    (idx: number) => {
      if (idx < 0 || idx >= sampleImages.length) return;
      setShowingControlIdx(null);
      onChange(sampleImages[idx]);
    },
    [sampleImages, numSamples, onChange],
  );

  const goToPath = useCallback(
    (next: string) => {
      setShowingControlIdx(null);
      onChange(next);
    },
    [onChange],
  );

  // Only slots that actually have a file: skipping blanks keeps left/right
  // moving between visible images, not into empty columns.
  const roundSlots = useMemo(() => {
    if (!slotInfo) return [];
    return slotInfo.round.slots
      .filter(slot => Boolean(slot.path))
      .sort((a, b) => a.index - b.index);
  }, [slotInfo]);

  const currentIndex = useMemo(() => {
    if (!imgPath) return -1;
    return sampleImages.findIndex(img => img === imgPath);
  }, [imgPath, sampleImages]);

  // Up/down follow the same prompt column into the adjacent sampling round.
  // Left/right walk the images of the current round.
  const handleArrowUp = useCallback(() => {
    if (slotInfo && rounds) {
      const target = rounds[slotInfo.roundIndex - 1]?.slots.find(slot => slot.key === slotInfo.slot.key);
      if (target?.path) goToPath(target.path);
      return;
    }
    if (currentIndex === -1) return;
    setImageAtIndex(currentIndex - numSamples);
  }, [slotInfo, rounds, goToPath, currentIndex, numSamples, setImageAtIndex]);

  const handleArrowDown = useCallback(() => {
    if (slotInfo && rounds) {
      const target = rounds[slotInfo.roundIndex + 1]?.slots.find(slot => slot.key === slotInfo.slot.key);
      if (target?.path) goToPath(target.path);
      return;
    }
    if (currentIndex === -1) return;
    setImageAtIndex(currentIndex + numSamples);
  }, [slotInfo, rounds, goToPath, currentIndex, numSamples, setImageAtIndex]);

  const handleArrowLeft = useCallback(() => {
    if (slotInfo) {
      const position = roundSlots.findIndex(slot => slot.path === imgPath);
      if (position > 0 && roundSlots[position - 1].path) goToPath(roundSlots[position - 1].path!);
      return;
    }
    if (currentIndex === -1) return;
    if (imgInfo.promptIdx === 0) return;
    const minIdx = currentIndex - imgInfo.promptIdx;
    const nextIdx = currentIndex - 1;
    if (nextIdx < minIdx) return;
    setImageAtIndex(nextIdx);
  }, [slotInfo, roundSlots, imgPath, goToPath, sampleImages, currentIndex, imgInfo.promptIdx, setImageAtIndex]);

  const handleArrowRight = useCallback(() => {
    if (slotInfo) {
      const position = roundSlots.findIndex(slot => slot.path === imgPath);
      if (position !== -1 && position + 1 < roundSlots.length && roundSlots[position + 1].path) {
        goToPath(roundSlots[position + 1].path!);
      }
      return;
    }
    if (currentIndex === -1) return;
    const stepMinIdx = currentIndex - imgInfo.promptIdx;
    const maxIdx = stepMinIdx + numSamples - 1;
    const nextIdx = currentIndex + 1;
    if (nextIdx > maxIdx) return;
    setImageAtIndex(nextIdx);
  }, [
    slotInfo,
    roundSlots,
    imgPath,
    goToPath,
    sampleImages,
    currentIndex,
    imgInfo.promptIdx,
    numSamples,
    setImageAtIndex,
  ]);

  const handleDelete = useCallback(() => {
    if (!imgPath) return;
    openConfirm({
      title: 'Delete Sample',
      message: `Are you sure you want to delete this sample? This action cannot be undone.`,
      type: 'warning',
      confirmText: 'Delete',
      onConfirm: () => {
        apiClient
          .post('/api/img/delete', { imgPath: imgPath })
          .then(() => {
            console.log('Image deleted:', imgPath);
            onChange(null);
            if (refreshSampleImages) {
              refreshSampleImages();
            }
          })
          .catch(error => {
            console.error('Error deleting image:', error);
          });
      },
    });
  }, [imgPath, onChange, refreshSampleImages]);

  const controlImages = useMemo<string[]>(() => {
    if (!imgPath) return [];
    let controlImageArr: string[] = [];
    if (sampleItem?.ctrl_img) {
      // can be a an array of paths, or a single path
      if (Array.isArray(sampleItem.ctrl_img)) {
        controlImageArr = sampleItem.ctrl_img;
      } else {
        controlImageArr = [sampleItem.ctrl_img];
      }
    } else if (sampleItem?.ctrl_img_1) {
      controlImageArr.push(sampleItem.ctrl_img_1);
    }
    if (sampleItem?.ctrl_img_2) {
      controlImageArr.push(sampleItem.ctrl_img_2);
    }
    if (sampleItem?.ctrl_img_3) {
      controlImageArr.push(sampleItem.ctrl_img_3);
    }
    // filter out nulls
    controlImageArr = controlImageArr.filter(ci => ci !== null && ci !== undefined && ci !== '');
    return controlImageArr;
  }, [sampleItem, imgPath]);

  const seed = useMemo(() => {
    if (!sampleItem) return '?';
    if (sampleItem.seed !== undefined && sampleItem.seed !== null) return sampleItem.seed;
    const slotIndex = slotInfo?.slot.index ?? imgInfo.promptIdx;
    if (sampleConfig?.walk_seed) {
      return (sampleConfig?.seed ?? 0) + slotIndex;
    }
    return sampleConfig?.seed ?? '?';
  }, [sampleItem, sampleConfig, slotInfo, imgInfo.promptIdx]);

  const displayedImgPath = useMemo(() => {
    if (showingControlIdx !== null && controlImages[showingControlIdx]) {
      return controlImages[showingControlIdx];
    }
    return imgPath;
  }, [showingControlIdx, controlImages, imgPath]);

  // text samples (LLM models): the file body is the sample
  const [sampleText, setSampleText] = useState<string | null>(null);
  useEffect(() => {
    if (!displayedImgPath || !isText(displayedImgPath)) {
      setSampleText(null);
      return;
    }
    const controller = new AbortController();
    fetch(`/api/img/${encodeFilePathForUrl(displayedImgPath)}`, { signal: controller.signal })
      .then(r => (r.ok ? r.text() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then(setSampleText)
      .catch(err => {
        if (err?.name !== 'AbortError') console.error('Sample text fetch failed:', err);
      });
    return () => controller.abort();
  }, [displayedImgPath]);

  // control thumbnails: audio has no image thumb, it gets its waveform art
  const thumbSrc = (p: string) =>
    isAudio(p)
      ? withReadKey(`/api/audio/art/${encodeURIComponent(p)}`)
      : `/api/img/${encodeFilePathForUrl(p, 'thumb=1')}`;

  // The sample's prompt is what generated it; if it's an Ideogram bbox-JSON we can
  // overlay the boxes on the generated image. Only on the main image (not controls).
  const boundingBoxes = useMemo(
    () => (sampleItem?.prompt ? parseBoundingBoxes(sampleItem.prompt) : null),
    [sampleItem],
  );
  const canShowBoxes = Boolean(
    boundingBoxes &&
      showingControlIdx === null &&
      displayedImgPath &&
      !isAudio(displayedImgPath) &&
      !isVideo(displayedImgPath),
  );

  const displayStep = slotInfo?.round.step ?? imgInfo.step;
  const displaySampleNumber = slotInfo
    ? slotInfo.columnIndex >= 0
      ? slotInfo.columnIndex + 1
      : slotInfo.slot.index + 1
    : imgInfo.promptIdx + 1;
  // Only when the current job config still names a different prompt for this
  // slot: deleting the prompt, or not resolving one, leaves the old label alone.
  const currentPromptDiffers = Boolean(
    slotInfo && currentSampleItem?.prompt && currentSampleItem.prompt !== sampleItem?.prompt,
  );

  // keyboard events while open
  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (!isOpen) return;
      switch (event.key) {
        case 'Escape':
          onCancel();
          break;
        case 'ArrowUp':
          handleArrowUp();
          break;
        case 'ArrowDown':
          handleArrowDown();
          break;
        case 'ArrowLeft':
          handleArrowLeft();
          break;
        case 'ArrowRight':
          handleArrowRight();
          break;
        case 'Delete':
        case 'Backspace':
          handleDelete();
          break;
        default:
          break;
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, onCancel, handleArrowUp, handleArrowDown, handleArrowLeft, handleArrowRight, handleDelete]);

  // Touch swipe navigation
  const touchStartRef = useRef<{ x: number; y: number } | null>(null);
  const multiTouchRef = useRef(false);
  const zoomedRef = useRef(false);
  const SWIPE_THRESHOLD = 40; // px before a swipe counts

  const onTouchStart = useCallback((e: React.TouchEvent) => {
    if (e.touches.length > 1) {
      multiTouchRef.current = true;
      touchStartRef.current = null;
      return;
    }
    multiTouchRef.current = false;
    const t = e.touches[0];
    if (!t) return;
    touchStartRef.current = { x: t.clientX, y: t.clientY };
  }, []);

  const onTouchEnd = useCallback(
    (e: React.TouchEvent) => {
      const start = touchStartRef.current;
      touchStartRef.current = null;
      // If a pinch happened or we're zoomed in, don't treat as a swipe.
      if (multiTouchRef.current || zoomedRef.current) {
        if (e.touches.length === 0) multiTouchRef.current = false;
        return;
      }
      if (!start) return;
      const t = e.changedTouches[0];
      if (!t) return;
      const dx = t.clientX - start.x;
      const dy = t.clientY - start.y;
      const absX = Math.abs(dx);
      const absY = Math.abs(dy);
      if (absX < SWIPE_THRESHOLD && absY < SWIPE_THRESHOLD) return;
      if (absX > absY) {
        // Horizontal swipe: left = next (ArrowRight), right = prev (ArrowLeft)
        if (dx < 0) handleArrowRight();
        else handleArrowLeft();
      } else {
        // Vertical swipe: up = next step (ArrowDown), down = prev step (ArrowUp)
        if (dy < 0) handleArrowDown();
        else handleArrowUp();
      }
    },
    [handleArrowLeft, handleArrowRight, handleArrowUp, handleArrowDown],
  );

  if (!mounted) return null;

  return createPortal(
    <Dialog open={isOpen} onClose={onCancel} className="relative z-10">
      <DialogBackdrop
        transition
        className="fixed inset-0 bg-gray-900/75 transition-opacity data-closed:opacity-0 data-enter:duration-300 data-enter:ease-out data-leave:duration-200 data-leave:ease-in"
      />
      <div className="fixed inset-0 z-10 w-screen overflow-y-auto">
        <div className="flex min-h-full items-center justify-center p-0 sm:p-4 text-center">
          <DialogPanel
            transition
            onTouchStart={onTouchStart}
            onTouchEnd={onTouchEnd}
            className="relative transform rounded-none sm:rounded-lg bg-gray-800 text-left shadow-xl transition-all data-closed:translate-y-4 data-closed:opacity-0 data-enter:duration-300 data-enter:ease-out data-leave:duration-200 data-leave:ease-in w-full sm:w-auto sm:max-w-[95%] sm:max-h-[95vh] data-closed:sm:translate-y-0 data-closed:sm:scale-95 flex flex-col overflow-hidden touch-pan-y"
          >
            <div className="overflow-hidden flex items-center justify-center">
              {displayedImgPath &&
                (isText(displayedImgPath) ? (
                  <div className="w-[640px] max-w-full sm:max-w-[95vw] max-h-[82vh] overflow-y-auto p-6 text-sm text-gray-100 whitespace-pre-wrap break-words text-left">
                    {sampleText ?? 'Loading…'}
                  </div>
                ) : isAudio(displayedImgPath) ? (
                  <div className="w-[500px] h-[500px] max-w-full sm:max-w-[95vw] max-h-[82vh]">
                    <AudioPlayer
                      src={`/api/img/${encodeFilePathForUrl(displayedImgPath)}`}
                      title={displayedImgPath.replace(/^.*[\\/]/, '')}
                      autoPlay
                    />
                  </div>
                ) : isVideo(displayedImgPath) ? (
                  <video
                    src={`/api/img/${encodeFilePathForUrl(displayedImgPath)}`}
                    className="w-auto h-auto max-w-full sm:max-w-[95vw] max-h-[82vh] object-contain"
                    preload="none"
                    playsInline
                    loop
                    autoPlay
                    controls={true}
                  />
                ) : (
                  <TransformWrapper
                    key={displayedImgPath}
                    initialScale={1}
                    minScale={1}
                    maxScale={6}
                    doubleClick={{ mode: 'toggle', step: 2 }}
                    wheel={{ step: 0.2 }}
                    panning={{ disabled: false, allowRightClickPan: false }}
                    onTransform={(_ref, state) => {
                      zoomedRef.current = state.scale > 1.01;
                    }}
                  >
                    <TransformComponent>
                      <div className="relative">
                        <img
                          src={`/api/img/${encodeFilePathForUrl(displayedImgPath)}`}
                          alt="Sample Image"
                          draggable={false}
                          className="w-auto h-auto max-w-full sm:max-w-[95vw] max-h-[82vh] object-contain select-none !pointer-events-auto"
                        />
                        {showBoxes && canShowBoxes && boundingBoxes && <BoundingBoxOverlay boxes={boundingBoxes} />}
                      </div>
                    </TransformComponent>
                  </TransformWrapper>
                ))}
            </div>
            {/* # make full width */}
            <div className="bg-gray-950 text-sm flex justify-between items-center px-4 py-2">
              <div className="flex-1 relative min-h-10 max-h-24 min-w-0">
                {(sampleItem?.prompt || currentPromptDiffers) && (
                  <div className="absolute inset-0 grid place-items-center overflow-auto mr-4">
                    <div className="w-full">
                      {sampleItem?.prompt && (
                        <div>
                          <span className="text-gray-400 mr-1">{slotInfo ? 'Prompt used:' : 'Prompt:'}</span>
                          <span className="whitespace-pre-wrap break-words">{sampleItem.prompt}</span>
                        </div>
                      )}
                      {currentPromptDiffers && (
                        <div className="text-xs text-amber-300/80 mt-0.5">
                          <span className="text-gray-400 mr-1">Current prompt:</span>
                          <span className="whitespace-pre-wrap break-words">{currentSampleItem?.prompt}</span>
                        </div>
                      )}
                    </div>
                  </div>
                )}
              </div>
              {controlImages.length > 0 && (
                <div key={imgPath} className="flex space-x-2 mr-4">
                  {showingControlIdx !== null &&
                    (isText(imgPath!) ? (
                      <div
                        className="h-12 w-12 flex items-center justify-center text-xs bg-black border-2 border-gray-700 hover:border-gray-500 rounded cursor-pointer"
                        onClick={() => setShowingControlIdx(null)}
                        title="Generated text"
                      >
                        Txt
                      </div>
                    ) : (
                      <img
                        src={thumbSrc(imgPath!)}
                        alt="Main"
                        className="max-h-12 max-w-12 object-contain bg-black border-2 border-gray-700 hover:border-gray-500 rounded cursor-pointer"
                        onClick={() => setShowingControlIdx(null)}
                        title="Main image"
                      />
                    ))}
                  {controlImages.map((ci, idx) => (
                    <img
                      key={idx}
                      src={thumbSrc(ci)}
                      alt={`Control ${idx + 1}`}
                      className={`max-h-12 max-w-12 object-contain bg-black border-2 rounded cursor-pointer ${
                        showingControlIdx === idx ? 'border-blue-500' : 'border-gray-700 hover:border-gray-500'
                      }`}
                      onClick={() => setShowingControlIdx(idx)}
                      title={`Control image ${idx + 1}`}
                    />
                  ))}
                </div>
              )}

              <div className="text-xs">
                <div>
                  <span className="text-gray-400">Step:</span> {displayStep.toLocaleString()}
                </div>
                <div>
                  <span className="text-gray-400">Sample #:</span> {displaySampleNumber}
                </div>
                <div>
                  <span className="text-gray-400">Seed:</span> {seed}
                </div>
              </div>
            </div>
            <div className="absolute top-2 right-2 flex items-center gap-2 z-20">
              {canShowBoxes && (
                <button
                  type="button"
                  onClick={() => setShowBoxes(v => !v)}
                  title={showBoxes ? 'Hide bounding boxes' : 'Show bounding boxes'}
                  className={classNames('bg-gray-900 rounded-full p-1 leading-[0px] hover:opacity-100', {
                    'opacity-100 text-blue-400': showBoxes,
                    'opacity-50': !showBoxes,
                  })}
                >
                  <SquareDashed />
                </button>
              )}
              <div className="bg-gray-900 rounded-full p-1 leading-[0px] opacity-50 hover:opacity-100">
                <Menu>
                  <MenuButton>
                    <Cog />
                  </MenuButton>
                  <MenuItems
                    anchor="bottom end"
                    className="bg-gray-900 border border-gray-700 rounded shadow-lg w-48 px-2 py-2 mt-1 z-50"
                  >
                    {imgPath && (isAudio(imgPath) || isText(imgPath)) && (
                      <MenuItem>
                        <a
                          className="cursor-pointer px-4 py-1 hover:bg-gray-800 rounded block"
                          href={`/api/img/${encodeFilePathForUrl(imgPath)}`}
                          download={imgPath.replace(/^.*[\\/]/, '')}
                        >
                          Download
                        </a>
                      </MenuItem>
                    )}
                    <MenuItem>
                      <div className="cursor-pointer px-4 py-1 hover:bg-gray-800 rounded" onClick={handleDelete}>
                        Delete Sample
                      </div>
                    </MenuItem>
                  </MenuItems>
                </Menu>
              </div>
            </div>
          </DialogPanel>
        </div>
      </div>
    </Dialog>,
    document.body,
  );
}
