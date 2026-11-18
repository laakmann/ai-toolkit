'use client';

import { useMemo } from 'react';
import { datasetMix, type DatasetMixEntry } from '@/utils/datasetRepeats';
import type { DatasetStats } from '@/hooks/useDatasetStats';
import type { DatasetConfig } from '@/types';

export type DatasetMixRow = {
  index: number;
  name: string;
  isReg: boolean;
  mix: DatasetMixEntry | null;
};

/** Items the trainer will sample: one per image, video, or audio file. */
export const datasetItemCount = (stats?: DatasetStats | null): number | null => {
  if (!stats) return null;
  const items = (stats.image_count || 0) + (stats.video_count || 0) + (stats.audio_count || 0);
  return items > 0 ? items : null;
};

export const datasetDisplayName = (dataset: DatasetConfig, index: number): string => {
  const raw = dataset.folder_path || (dataset as any).dataset_path;
  if (!raw) return `Dataset ${index + 1}`;
  const parts = String(raw).replace(/\\/g, '/').split('/').filter(Boolean);
  return parts[parts.length - 1] || String(raw);
};

/**
 * Sample share and over-representation per dataset, in list order.
 *
 * One place so the number next to a dataset and the number in the summary
 * table cannot disagree.
 */
export default function useDatasetMix(
  datasets: DatasetConfig[],
  statsByPath?: Record<string, DatasetStats>,
): DatasetMixRow[] {
  return useMemo(() => {
    const mix = datasetMix(
      datasets.map(dataset => ({
        items: itemsOf(dataset, statsByPath),
        resolution: dataset.resolution,
        numRepeats: dataset.num_repeats,
        isReg: dataset.is_reg,
      })),
    );
    return datasets.map((dataset, index) => ({
      index,
      name: datasetDisplayName(dataset, index),
      isReg: Boolean(dataset.is_reg),
      mix: mix[index],
    }));
  }, [datasets, statsByPath]);
}

function itemsOf(dataset: DatasetConfig, statsByPath?: Record<string, DatasetStats>) {
  const path = dataset.folder_path || (dataset as any).dataset_path;
  return datasetItemCount(path ? statsByPath?.[path] : null);
}
