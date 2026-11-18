'use client';

import classNames from 'classnames';
import useDatasetMix from '@/hooks/useDatasetMix';
import type { DatasetStats } from '@/hooks/useDatasetStats';
import type { DatasetConfig } from '@/types';

const formatInt = (value: number) => Math.round(value).toLocaleString();

const formatShare = (share: number) => {
  const percent = share * 100;
  if (percent > 0 && percent < 0.1) return '<0.1%';
  return `${percent.toFixed(1)}%`;
};

/**
 * The job's dataset mix at a glance.
 *
 * Shows the two numbers that are hard to read off the per-dataset cards once
 * there are several: what fraction of the samples each dataset supplies, and
 * how far that is from its share of the files. Resolutions are summed into one
 * row per dataset; the per-dataset card is where that split stays visible.
 *
 * Regularization datasets are listed in the same table but scored within their
 * own stream, because the trainer draws them from a separate loader on
 * alternating steps.
 */
export default function DatasetMixTable({
  datasets,
  statsByPath,
}: {
  datasets: DatasetConfig[];
  statsByPath?: Record<string, DatasetStats>;
}) {
  const rows = useDatasetMix(datasets, statsByPath);

  if (datasets.length < 2) return null;

  const known = rows.filter(row => row.mix !== null);
  const anyUnknown = known.length !== rows.length;
  const hasReg = rows.some(row => row.isReg);
  const batchSizes = new Set(datasets.map(dataset => dataset.batch_size ?? null));
  const mixedBatchSizes = batchSizes.size > 1;

  const total = (isReg: boolean) => {
    const stream = known.filter(row => row.isReg === isReg);
    if (stream.length === 0) return null;
    return stream.reduce(
      (acc, row) => ({
        items: acc.items + (row.mix?.items ?? 0),
        effective: acc.effective + (row.mix?.effective ?? 0),
      }),
      { items: 0, effective: 0 },
    );
  };
  const mainTotal = total(false);
  const regTotal = total(true);
  // With a folder that has no stats, the sums only cover the datasets we know
  // about, so the totals must not claim to be the whole stream.
  const totalLabel = anyUnknown ? 'Known total' : 'Total';
  const totalShare = anyUnknown ? '—' : '100%';
  const totalOver = anyUnknown ? '—' : '1.00×';

  return (
    <div className="mt-4 overflow-hidden rounded-lg border border-gray-700 bg-gray-900/60">
      <div className="flex items-center justify-between gap-2 border-b border-gray-800 px-3 py-2">
        <span className="text-xs font-semibold uppercase tracking-wide text-gray-400">Dataset mix</span>
        <span className="text-[10px] text-gray-500">share of samples per epoch</span>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead className="text-[10px] uppercase tracking-wide text-gray-500">
            <tr>
              <th className="px-3 py-1.5 font-medium">#</th>
              <th className="px-3 py-1.5 font-medium">Dataset</th>
              <th className="px-3 py-1.5 text-right font-medium">Items</th>
              <th className="px-3 py-1.5 text-right font-medium">Eff. samples</th>
              <th className="px-3 py-1.5 text-right font-medium">Share</th>
              <th
                className="px-3 py-1.5 text-right font-medium"
                title="Effective repeats (repeats x resolutions) relative to the average for this stream. 1.00x means this dataset contributes exactly as much as its item count implies."
              >
                vs. items
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-gray-800/70">
            {rows.map(row => (
              <tr key={row.index} className="text-gray-300">
                <td className="px-3 py-1.5 text-gray-500">{row.index + 1}</td>
                <td className="px-3 py-1.5">
                  <span className="truncate">{row.name}</span>
                  {row.isReg && (
                    <span className="ml-1.5 rounded bg-sky-900/60 px-1 py-0.5 text-[9px] uppercase tracking-wide text-sky-300">
                      reg
                    </span>
                  )}
                </td>
                <td className="px-3 py-1.5 text-right">{row.mix ? formatInt(row.mix.items) : '—'}</td>
                <td className="px-3 py-1.5 text-right">{row.mix ? formatInt(row.mix.effective) : '—'}</td>
                <td className="px-3 py-1.5 text-right">{row.mix ? formatShare(row.mix.share) : '—'}</td>
                <td
                  className={classNames(
                    'px-3 py-1.5 text-right',
                    row.mix && row.mix.overRepresentation >= 1.5 ? 'text-amber-300' : 'text-gray-300',
                  )}
                >
                  {row.mix ? `${row.mix.overRepresentation.toFixed(2)}×` : '—'}
                </td>
              </tr>
            ))}
          </tbody>
          <tfoot className="border-t border-gray-700 text-gray-400">
            {mainTotal && (
              <tr>
                <td />
                <td className="px-3 py-1.5 text-[10px] uppercase tracking-wide text-gray-500">
                  {hasReg && !anyUnknown ? 'Training total' : totalLabel}
                </td>
                <td className="px-3 py-1.5 text-right">{formatInt(mainTotal.items)}</td>
                <td className="px-3 py-1.5 text-right">{formatInt(mainTotal.effective)}</td>
                <td className="px-3 py-1.5 text-right">{totalShare}</td>
                <td className="px-3 py-1.5 text-right">{totalOver}</td>
              </tr>
            )}
            {regTotal && (
              <tr>
                <td />
                <td className="px-3 py-1.5 text-[10px] uppercase tracking-wide text-gray-500">
                  {anyUnknown ? 'Known reg total' : 'Regularization total'}
                </td>
                <td className="px-3 py-1.5 text-right">{formatInt(regTotal.items)}</td>
                <td className="px-3 py-1.5 text-right">{formatInt(regTotal.effective)}</td>
                <td className="px-3 py-1.5 text-right">{totalShare}</td>
                <td className="px-3 py-1.5 text-right">{totalOver}</td>
              </tr>
            )}
          </tfoot>
        </table>
      </div>
      {(hasReg || mixedBatchSizes || anyUnknown) && (
        <div className="space-y-1 border-t border-gray-800 px-3 py-2 text-[10px] leading-relaxed text-gray-500">
          {hasReg && (
            <div>
              Regularization datasets train on alternating steps from their own loader, so their share is within
              that stream rather than against the training datasets.
            </div>
          )}
          {mixedBatchSizes && (
            <div>
              Share counts samples, not steps: a per-dataset batch size changes how many items one step consumes.
            </div>
          )}
          {anyUnknown && <div>— means the folder has no dataset stats yet (scan it from the Datasets page).</div>}
        </div>
      )}
    </div>
  );
}
