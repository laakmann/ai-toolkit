'use client';

import { useEffect, useMemo, useState } from 'react';
import classNames from 'classnames';
import { Check, ChevronDown, X } from 'lucide-react';
import { seriesColor, withAlpha } from '@/utils/lossGraph';
import type { LossSeriesSection } from '@/utils/lossGraph';

interface Props {
  open: boolean;
  onClose: () => void;
  sections: LossSeriesSection[];
  isSeriesSelected: (key: string) => boolean;
  colorByKey: Record<string, string>;
  onToggleKey: (key: string) => void;
  onSetKeys: (keys: string[], value: boolean) => void;
  onOnlyKeys: (keys: string[]) => void;
  onAll: () => void;
  onNone: () => void;
  showRawSeries: boolean;
  showAuxSeries: boolean;
  onToggleRawSeries: () => void;
  onToggleAuxSeries: () => void;
  collapsedSections: Record<string, boolean>;
  onSetSectionOpen: (id: string, open: boolean) => void;
  activeCount: number;
  totalCount: number;
}

const sectionActionClass =
  'rounded border border-gray-700 px-1.5 py-0.5 text-[10px] text-gray-300 hover:bg-gray-800';

/**
 * Series selector drawer.
 *
 * On desktop it is a right-hand panel that leaves the chart visible; on a phone
 * it becomes a bottom sheet. Either way it owns its own scroll area, so a long
 * list can never be clipped by the graph card the way the old inline panel was.
 */
export default function LossSeriesPanel({
  open,
  onClose,
  sections,
  isSeriesSelected,
  colorByKey,
  onToggleKey,
  onSetKeys,
  onOnlyKeys,
  onAll,
  onNone,
  showRawSeries,
  showAuxSeries,
  onToggleRawSeries,
  onToggleAuxSeries,
  collapsedSections,
  onSetSectionOpen,
  activeCount,
  totalCount,
}: Props) {
  const [filter, setFilter] = useState('');

  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose();
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  // Reset the filter when the panel closes so reopening shows the full list.
  useEffect(() => {
    if (!open) setFilter('');
  }, [open]);

  const query = filter.trim().toLowerCase();
  const filteredSections = useMemo(() => {
    if (!query) return sections;
    return sections
      .map(section => ({
        ...section,
        entries: section.entries.filter(
          entry =>
            entry.label.toLowerCase().includes(query) || entry.key.toLowerCase().includes(query),
        ),
      }))
      .filter(section => section.entries.length > 0);
  }, [sections, query]);

  if (!open) return null;

  return (
    <>
      <div
        className="fixed inset-0 z-30 touch-none bg-black/50 md:bg-black/20"
        onClick={onClose}
        aria-hidden="true"
      />
      <aside
        role="dialog"
        aria-modal="true"
        aria-label="Loss series"
        className="fixed inset-x-0 bottom-0 z-40 flex max-h-[80vh] flex-col rounded-t-xl border-t border-gray-700 bg-gray-900 shadow-2xl md:inset-x-auto md:bottom-0 md:right-0 md:top-20 md:max-h-none md:w-[380px] md:rounded-none md:rounded-l-xl md:border-l md:border-t-0"
      >
        <div className="flex shrink-0 items-center justify-between gap-2 border-b border-gray-800 px-3 py-2">
          <div className="flex min-w-0 items-baseline gap-2">
            <h2 className="text-sm font-medium text-gray-100">Series</h2>
            <span className="truncate text-[11px] text-gray-400">
              {activeCount} of {totalCount} shown
            </span>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded p-1 text-gray-400 hover:bg-gray-800 hover:text-gray-200"
            aria-label="Close series panel"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="shrink-0 space-y-2 border-b border-gray-800 px-3 py-2">
          <div className="flex items-center gap-2">
            <input
              type="search"
              value={filter}
              onChange={event => setFilter(event.target.value)}
              placeholder="Filter series"
              aria-label="Filter series"
              className="min-w-0 flex-1 rounded border border-gray-700 bg-gray-950 px-2 py-1 text-xs text-gray-200 placeholder:text-gray-600 focus:border-transparent focus:ring-2 focus:ring-gray-600"
            />
            <button type="button" onClick={onAll} className={sectionActionClass}>
              All
            </button>
            <button type="button" onClick={onNone} className={sectionActionClass}>
              None
            </button>
          </div>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
            <label className="flex cursor-pointer items-center gap-1.5 text-[11px] text-gray-400">
              <input
                type="checkbox"
                checked={showRawSeries}
                onChange={onToggleRawSeries}
                className="accent-blue-500"
              />
              Raw series
            </label>
            <label className="flex cursor-pointer items-center gap-1.5 text-[11px] text-gray-400">
              <input
                type="checkbox"
                checked={showAuxSeries}
                onChange={onToggleAuxSeries}
                className="accent-blue-500"
              />
              Aux series
            </label>
            <span className="text-[11px] text-gray-600">Click a series to show or hide it.</span>
          </div>
        </div>

        <div className="min-h-0 flex-1 space-y-2 overflow-y-auto overscroll-contain p-3">
          {filteredSections.length === 0 ? (
            <div className="text-sm text-gray-400">
              {sections.length === 0 ? 'No loss keys found yet.' : 'No series match that filter.'}
            </div>
          ) : (
            filteredSections.map(section => {
              const selectedCount = section.entries.filter(entry =>
                isSeriesSelected(entry.key),
              ).length;
              // A filter turns the section into a flat result list: keep it
              // open so matches are visible without another click.
              const collapsed = collapsedSections[section.id] ?? !section.defaultOpen;
              const isOpen = query ? true : !collapsed;
              const keys = section.entries.map(entry => entry.key);

              return (
                <div
                  key={section.id}
                  className="rounded border border-gray-800 bg-gray-950/40"
                >
                  <div className="flex items-center gap-1 pr-1">
                    <button
                      type="button"
                      onClick={() => onSetSectionOpen(section.id, !isOpen)}
                      aria-expanded={isOpen}
                      className="flex min-w-0 flex-1 items-center gap-2 px-2 py-1.5 text-left"
                    >
                      <ChevronDown
                        className={classNames(
                          'h-3.5 w-3.5 shrink-0 text-gray-500 transition-transform',
                          isOpen ? '' : '-rotate-90',
                        )}
                      />
                      <span className="truncate text-xs text-gray-200">{section.label}</span>
                      <span className="shrink-0 text-[10px] text-gray-500">
                        {selectedCount}/{section.entries.length}
                      </span>
                    </button>
                    <button
                      type="button"
                      onClick={() => onSetKeys(keys, true)}
                      className={sectionActionClass}
                      title={`Show every ${section.label} series`}
                    >
                      All
                    </button>
                    <button
                      type="button"
                      onClick={() => onSetKeys(keys, false)}
                      className={sectionActionClass}
                      title={`Hide every ${section.label} series`}
                    >
                      None
                    </button>
                    <button
                      type="button"
                      onClick={() => onOnlyKeys(keys)}
                      className={sectionActionClass}
                      title={`Show only ${section.label}`}
                    >
                      Only
                    </button>
                  </div>

                  {isOpen && (
                    <div className="grid grid-cols-1 gap-1.5 border-t border-gray-800 p-2 sm:grid-cols-2 md:grid-cols-1">
                      {section.entries.map(entry => {
                        const selected = isSeriesSelected(entry.key);
                        const color = colorByKey[entry.key] ?? seriesColor(0);
                        return (
                          <button
                            key={entry.key}
                            type="button"
                            onClick={() => onToggleKey(entry.key)}
                            className={classNames(
                              'flex min-w-0 items-center gap-2 rounded-md border px-2.5 py-1.5 text-left text-xs transition-colors',
                              selected
                                ? 'border-gray-600 bg-gray-800/70 text-gray-100'
                                : 'border-gray-800 bg-gray-900/40 text-gray-500 hover:border-gray-700 hover:text-gray-300',
                            )}
                            style={
                              selected
                                ? {
                                    borderColor: withAlpha(color, 0.65),
                                    backgroundColor: withAlpha(color, 0.12),
                                  }
                                : undefined
                            }
                            aria-pressed={selected}
                            title={entry.key}
                          >
                            <span
                              className={classNames(
                                'h-2.5 w-2.5 shrink-0 rounded-full border',
                                selected ? 'border-transparent' : 'bg-transparent',
                              )}
                              style={{
                                backgroundColor: selected ? color : 'transparent',
                                borderColor: color,
                              }}
                            />
                            <span className="min-w-0 flex-1 truncate">{entry.shortLabel}</span>
                            {selected && (
                              <Check className="h-3.5 w-3.5 shrink-0" style={{ color }} />
                            )}
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>
      </aside>
    </>
  );
}
