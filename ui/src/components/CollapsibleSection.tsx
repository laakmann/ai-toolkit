'use client';

import { useState } from 'react';
import classNames from 'classnames';
import { ChevronDown, CircleHelp } from 'lucide-react';
import { getDoc } from '@/docs';
import { openDoc } from '@/components/DocModal';

export type CollapsibleTone = 'off' | 'active' | 'warn';

export type CollapsibleStatus = {
  text: string;
  tone?: CollapsibleTone;
};

/**
 * Collapsed-by-default section header used inside a dataset card.
 *
 * The header carries a one-line status so a collapsed group still says what it
 * is doing ("inherit · linear", "custom · 2", "off"), which is what makes it
 * safe to hide the fields: the summary is the reason a group can stay closed.
 *
 * Works controlled (`open` + `onOpenChange`) or uncontrolled (`defaultOpen`).
 * The dataset groups are controlled because their open state also depends on
 * whether an override exists and whether the audit has something to say.
 */
export default function CollapsibleSection({
  title,
  status,
  docKey,
  children,
  open,
  defaultOpen = false,
  onOpenChange,
  disabled,
  className,
  panelClassName,
  dataAuditTarget,
}: {
  title: string;
  status?: CollapsibleStatus;
  docKey?: string | null;
  children: React.ReactNode;
  open?: boolean;
  defaultOpen?: boolean;
  onOpenChange?: (open: boolean) => void;
  disabled?: boolean;
  className?: string;
  panelClassName?: string;
  dataAuditTarget?: string;
}) {
  const [internalOpen, setInternalOpen] = useState(defaultOpen);
  const isOpen = open ?? internalOpen;
  const doc = docKey ? getDoc(docKey) : null;

  const toggle = () => {
    const next = !isOpen;
    if (open === undefined) setInternalOpen(next);
    onOpenChange?.(next);
  };

  const tone = status?.tone ?? 'off';
  const toneClass =
    tone === 'active' ? 'text-emerald-400' : tone === 'warn' ? 'text-amber-400' : 'text-gray-600';

  return (
    <div
      className={classNames('rounded border border-gray-800 bg-gray-950/40', className)}
      data-audit-target={dataAuditTarget}
    >
      <div className="flex items-center justify-between gap-2 pr-2">
        <button
          type="button"
          onClick={toggle}
          disabled={disabled}
          aria-expanded={isOpen}
          className="flex min-w-0 flex-1 items-center gap-2 px-2 py-1.5 text-left disabled:opacity-40"
        >
          <ChevronDown
            className={classNames('h-3.5 w-3.5 shrink-0 text-gray-500 transition-transform', {
              '-rotate-90': !isOpen,
            })}
          />
          <span className="truncate text-xs text-gray-300">{title}</span>
        </button>
        {doc && (
          <button
            type="button"
            onClick={() => openDoc(doc)}
            className="shrink-0 text-gray-500 hover:text-gray-300"
            title={`About ${title}`}
          >
            <CircleHelp className="h-3.5 w-3.5" />
          </button>
        )}
        {status && <span className={classNames('shrink-0 text-[10px]', toneClass)}>{status.text}</span>}
      </div>

      {isOpen && (
        <div className={classNames('border-t border-gray-800 px-2 pb-2 pt-2', panelClassName)}>{children}</div>
      )}
    </div>
  );
}
