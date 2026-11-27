'use client';

import React, { useEffect, useRef, useState } from 'react';
import {
  LORA_STRENGTH_STEP,
  formatStrength,
  isStrengthDraft,
  normalizeStrength,
  parseStrengthDraft,
} from './loraStrength';

interface LoraStrengthInputProps {
  value: number;
  onChange: (value: number) => void;
  step?: number;
  className?: string;
  ariaLabel?: string;
}

/**
 * A text input rather than `type="number"`: browsers sanitize a lone "-" out
 * of number inputs, which made negative LoRA strengths impossible to type.
 * The draft string is kept locally so partial values survive, while complete
 * numbers are committed to the model immediately.
 */
export default function LoraStrengthInput({
  value,
  onChange,
  step = LORA_STRENGTH_STEP,
  className,
  ariaLabel,
}: LoraStrengthInputProps) {
  const [draft, setDraft] = useState(() => formatStrength(value));
  const focusedRef = useRef(false);

  // Follow changes from outside (Reuse settings, reset) unless the user is
  // actively editing; otherwise the value prop would overwrite their cursor.
  useEffect(() => {
    if (!focusedRef.current) setDraft(formatStrength(value));
  }, [value]);

  const nudge = (delta: number) => {
    const base = parseStrengthDraft(draft) ?? value;
    const next = Number((base + delta).toFixed(6));
    setDraft(formatStrength(next));
    onChange(next);
  };

  const commit = () => {
    const next = normalizeStrength(draft, value);
    setDraft(formatStrength(next));
    if (next !== value) onChange(next);
  };

  return (
    <input
      type="text"
      inputMode="decimal"
      autoComplete="off"
      spellCheck={false}
      aria-label={ariaLabel}
      value={draft}
      onFocus={() => {
        focusedRef.current = true;
      }}
      onChange={e => {
        const raw = e.target.value;
        if (!isStrengthDraft(raw)) return;
        setDraft(raw);
        const parsed = parseStrengthDraft(raw);
        if (parsed !== null) onChange(parsed);
      }}
      onBlur={() => {
        focusedRef.current = false;
        commit();
      }}
      onKeyDown={e => {
        if (e.key === 'Enter') {
          e.preventDefault();
          commit();
        } else if (e.key === 'Escape') {
          e.preventDefault();
          setDraft(formatStrength(value));
        } else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
          e.preventDefault();
          nudge(e.key === 'ArrowUp' ? step : -step);
        }
      }}
      className={className}
    />
  );
}
