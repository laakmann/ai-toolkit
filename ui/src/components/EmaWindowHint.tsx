import type { EmaWindowInfo } from '@/utils/emaWindow';

function formatSteps(value: number): string {
  return Math.round(value).toLocaleString();
}

function formatShare(share: number): string {
  const percent = share * 100;
  if (percent > 0 && percent < 0.1) return '<0.1%';
  if (percent < 10) return `${percent.toFixed(1)}%`;
  return `${Math.round(percent)}%`;
}

function formatImages(value: number): string {
  const rounded = value >= 1000 ? Math.round(value / 10) * 10 : Math.round(value);
  return rounded.toLocaleString();
}

/**
 * One line of arithmetic under the EMA decay field.
 *
 * The window is `1 / (1 - decay)` optimizer steps, and the saved file trails
 * the live weights by roughly the same number of steps. Expressing it as a
 * share of the run is what makes the lag judgeable; the epoch figure is the
 * same window seen against the data, so it depends on items x repeats and is
 * labelled approximate.
 */
export default function EmaWindowHint({
  info,
  onUseRecommended,
}: {
  info: EmaWindowInfo;
  onUseRecommended?: (decay: number) => void;
}) {
  if (info.warnings.includes('invalid-decay') || info.windowSteps === null) {
    return <div className="pt-1 text-[11px] text-amber-400">EMA decay must be between 0 and 1.</div>;
  }

  const suggested = info.recommendedDecay;
  const showSuggestion = suggested !== null && Math.abs(suggested - info.decay) > 1e-9;
  const useSuggestion =
    showSuggestion && onUseRecommended ? (
      <button
        type="button"
        onClick={() => onUseRecommended(suggested as number)}
        className="underline underline-offset-2 hover:text-amber-200"
      >
        Use {suggested}
      </button>
    ) : null;

  const tooltip =
    `Window = 1 / (1 - decay) = ${formatSteps(info.windowSteps)} optimizer steps; ` +
    `the saved file trails the live weights by about ${formatSteps(info.lagSteps ?? info.windowSteps)} steps.` +
    (info.stepsPerEpoch !== null
      ? ` An epoch is ~${formatSteps(info.stepsPerEpoch)} steps for these datasets and repeats.`
      : '');

  return (
    <div className="pt-1">
      <div className="text-[11px] leading-relaxed text-gray-500" title={tooltip}>
        ≈{formatSteps(info.windowSteps)}-step window
        {info.runShare !== null && <> · {formatShare(info.runShare)} of the run</>}
        {info.imagesInWindow !== null && <> · ~{formatImages(info.imagesInWindow)} images</>}
        {info.epochShare !== null && <> · ≈{formatShare(info.epochShare)} of an epoch</>}
      </div>

      {info.warnings.includes('too-long') && info.runShare !== null && (
        <div className="pt-1 text-[11px] leading-relaxed text-amber-400">
          The artifact lags about {formatSteps(info.lagSteps ?? info.windowSteps)} steps —{' '}
          {formatShare(info.runShare)} of this run. {useSuggestion ?? 'Aim for ~1% of the run.'}
        </div>
      )}

      {!info.warnings.includes('too-long') && info.warnings.includes('too-short') && (
        <div className="pt-1 text-[11px] leading-relaxed text-gray-500">
          Only {formatSteps(info.windowSteps)} steps of averaging — barely smoother than the last step.{' '}
          {useSuggestion ?? 'A much longer window smooths more.'}
        </div>
      )}
    </div>
  );
}
