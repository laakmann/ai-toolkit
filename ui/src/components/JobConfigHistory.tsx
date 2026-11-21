'use client';

import { useEffect, useMemo, useState } from 'react';
import { Job } from '@prisma/client';
import Editor, { DiffEditor } from '@monaco-editor/react';
import { AlertCircle, FileCode2, History, Loader2, RefreshCw } from 'lucide-react';

import { apiClient } from '@/utils/api';
import { toYaml } from '@/utils/configYaml';
import { formatRepeats } from '@/utils/datasetRepeats';
import {
  diffConfigs,
  formatConfigPath,
  formatConfigValue,
  getAtPath,
  type ConfigChange,
  type ConfigPath,
} from '@/utils/configDiff';
import type { ConfigHistory, ConfigRevision } from '@/utils/configHistory';

interface Props {
  job: Job;
}

type BaselineMode = 'previous' | 'initial';
type Status = 'loading' | 'success' | 'error';
type SelectedId = string | 'draft' | null;
type ViewMode = 'summary' | 'yaml-diff';

const SECTION_ORDER = ['datasets', 'network', 'model', 'train', 'save', 'sample', 'logging'];

const SECTION_LABELS: Record<string, string> = {
  datasets: 'Datasets',
  network: 'Network',
  model: 'Model',
  train: 'Training',
  save: 'Saving',
  sample: 'Sampling',
  logging: 'Logging',
  optimizer: 'Optimizer',
  device: 'Device',
  trigger_word: 'Trigger word',
};

const SOURCE_LABELS: Record<string, string> = {
  archive: 'run snapshot',
  log: 'run log',
  'config-yaml': 'config.yaml',
};

function formatDate(value: string | null): string {
  if (!value) return 'unknown date';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

function formatStep(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '?';
  return value.toLocaleString();
}

function changeSection(path: ConfigPath): string {
  if (path[0] === 'config' && path[1] === 'process' && typeof path[2] === 'number') {
    return String(path[3] ?? 'process');
  }
  if (path[0] === 'config') return String(path[1] ?? 'config');
  return String(path[0] ?? 'other');
}

function sectionLabel(section: string): string {
  if (SECTION_LABELS[section]) return SECTION_LABELS[section];
  return section.charAt(0).toUpperCase() + section.slice(1).replace(/_/g, ' ');
}

function sectionRank(section: string): number {
  const index = SECTION_ORDER.indexOf(section);
  return index === -1 ? SECTION_ORDER.length : index;
}

function stripProcessPrefix(path: ConfigPath): string {
  return formatConfigPath(path).replace(/^config\.process\[\d+\]\.?/, '');
}

function isDatasetPath(path: ConfigPath): boolean {
  return path[0] === 'config' && path[1] === 'process' && path[3] === 'datasets';
}

function asRecord(value: unknown): Record<string, any> | null {
  return value && typeof value === 'object' && !Array.isArray(value) ? (value as Record<string, any>) : null;
}

function datasetName(dataset: Record<string, any> | null): string {
  if (!dataset) return 'dataset';
  const folder = typeof dataset.folder_path === 'string' ? dataset.folder_path : '';
  if (!folder) return 'dataset';
  return folder.replace(/\\/g, '/').split('/').filter(Boolean).pop() ?? folder;
}

function resolutionLabel(value: unknown): string | null {
  if (typeof value === 'number') return `${value}`;
  if (Array.isArray(value) && value.length > 0) return value.join('/');
  return null;
}

function datasetDetail(dataset: Record<string, any> | null): string {
  if (!dataset) return '';
  const parts: string[] = [];
  if (typeof dataset.folder_path === 'string' && dataset.folder_path) parts.push(dataset.folder_path);
  const repeats = formatRepeats(dataset.resolution, dataset.num_repeats);
  if (Array.isArray(dataset.num_repeats)) {
    // The paired label already contains the resolutions, e.g. 512×4 / 768×2.
    if (repeats) parts.push(repeats);
  } else {
    if (repeats) parts.push(repeats);
    const resolution = resolutionLabel(dataset.resolution);
    if (resolution) parts.push(resolution);
  }
  if (typeof dataset.caption_ext === 'string' && dataset.caption_ext) {
    parts.push(`.${dataset.caption_ext}`);
  }
  return parts.join(' · ');
}

function changeKey(change: ConfigChange, index: number): string {
  return `${change.kind}:${formatConfigPath(change.path)}:${index}`;
}

type DatasetStatus = 'added' | 'removed' | 'edited';

interface DatasetGroup {
  index: number;
  status: DatasetStatus;
  changes: ConfigChange[];
  before: Record<string, any> | null;
  after: Record<string, any> | null;
}

function changeProcessIndex(change: ConfigChange): number {
  return typeof change.path[2] === 'number' ? change.path[2] : 0;
}

function changeDatasetIndex(change: ConfigChange): number | null {
  if (typeof change.itemIndex === 'number') return change.itemIndex;
  const index = change.path[4];
  return typeof index === 'number' ? index : null;
}

function datasetAtIndex(config: unknown, processIndex: number, index: number): Record<string, any> | null {
  return asRecord(getAtPath(config, ['config', 'process', processIndex, 'datasets', index]));
}

function buildDatasetGroups(changes: ConfigChange[], beforeConfig: unknown, afterConfig: unknown): DatasetGroup[] {
  const groups = new Map<number, DatasetGroup>();

  for (const change of changes) {
    if (!isDatasetPath(change.path)) continue;
    const index = changeDatasetIndex(change);
    if (index === null) continue;

    const processIndex = changeProcessIndex(change);
    let group = groups.get(index);
    if (!group) {
      group = {
        index,
        status: 'edited',
        changes: [],
        before: datasetAtIndex(beforeConfig, processIndex, index),
        after: datasetAtIndex(afterConfig, processIndex, index),
      };
      groups.set(index, group);
    }

    group.changes.push(change);
    const isWholeDataset = change.path.length <= 5;
    if (isWholeDataset && change.kind === 'added') {
      group.status = 'added';
      group.after = asRecord(change.after) ?? group.after;
    } else if (isWholeDataset && change.kind === 'removed') {
      group.status = 'removed';
      group.before = asRecord(change.before) ?? group.before;
    }
  }

  return [...groups.values()].sort((a, b) => a.index - b.index);
}

function meaningfulDatasetValue(value: unknown): boolean {
  if (value === undefined || value === null || value === '' || value === false) return false;
  if (Array.isArray(value) && value.length === 0) return false;
  if (asRecord(value) && Object.keys(value as Record<string, unknown>).length === 0) return false;
  return true;
}

function datasetSettings(dataset: Record<string, any> | null): [string, unknown][] {
  if (!dataset) return [];
  return Object.entries(dataset).filter(
    ([key, value]) => key !== 'folder_path' && key !== 'dataset_path' && meaningfulDatasetValue(value),
  );
}

function isNumRepeatsChange(change: ConfigChange): boolean {
  return change.path[change.path.length - 1] === 'num_repeats';
}

function datasetRepeatsSummary(group: DatasetGroup): { before: string; after: string } | null {
  if (group.status !== 'edited' || !group.changes.some(isNumRepeatsChange)) return null;
  const before = formatRepeats(group.before?.resolution, group.before?.num_repeats);
  const after = formatRepeats(group.after?.resolution, group.after?.num_repeats);
  if (!before || !after || before === after) return null;
  return { before, after };
}

function datasetSettingRow(change: ConfigChange, keyIndex: number) {
  const suffix =
    change.path.length > 5 ? formatConfigPath(change.path.slice(5)) : (change.itemKey ?? change.label ?? 'dataset');

  if (change.kind === 'changed') {
    return (
      <li key={changeKey(change, keyIndex)} className="flex flex-col gap-0.5">
        <span className="flex items-start gap-2">
          <span className="mt-0.5 font-mono text-amber-400">~</span>
          <span className="text-gray-300 break-all">{suffix}</span>
        </span>
        <span className="pl-4 font-mono text-xs text-gray-400 break-all">
          {formatConfigValue(change.before)} → {formatConfigValue(change.after)}
        </span>
      </li>
    );
  }

  const added = change.kind === 'added';
  return (
    <li key={changeKey(change, keyIndex)} className="flex items-start gap-2">
      <span className={`mt-0.5 font-mono ${added ? 'text-emerald-400' : 'text-rose-400'}`}>{added ? '+' : '−'}</span>
      <span className="text-gray-300 break-all">{suffix}</span>
      <span className="font-mono text-xs text-gray-500 break-all">
        {formatConfigValue(added ? change.after : change.before)}
      </span>
    </li>
  );
}

function datasetGroupRow(group: DatasetGroup, keyIndex: number) {
  const dataset = group.after ?? group.before;
  const name = datasetName(dataset);
  const detail = datasetDetail(dataset);
  const settings = datasetSettings(dataset);
  const repeatsSummary = datasetRepeatsSummary(group);
  const settingChanges = repeatsSummary ? group.changes.filter(change => !isNumRepeatsChange(change)) : group.changes;

  const sign = group.status === 'added' ? '+' : group.status === 'removed' ? '−' : '~';
  const signColor =
    group.status === 'added' ? 'text-emerald-400' : group.status === 'removed' ? 'text-rose-400' : 'text-amber-400';
  const badgeColor =
    group.status === 'added'
      ? 'bg-emerald-500/10 text-emerald-400'
      : group.status === 'removed'
        ? 'bg-rose-500/10 text-rose-400'
        : 'bg-amber-500/10 text-amber-400';

  return (
    <li key={`dataset:${group.index}:${keyIndex}`} className="flex flex-col gap-1 py-2">
      <div className="flex flex-wrap items-center gap-2">
        <span className={`font-mono ${signColor}`}>{sign}</span>
        <span className="text-[11px] uppercase tracking-wide text-gray-500">Dataset {group.index + 1}</span>
        <span
          className={`break-all text-sm font-medium ${
            group.status === 'removed' ? 'text-gray-400 line-through' : 'text-gray-100'
          }`}
        >
          {name}
        </span>
        <span className={`rounded px-1.5 py-0.5 text-[10px] uppercase tracking-wide ${badgeColor}`}>
          {group.status}
        </span>
      </div>

      {group.status === 'edited' ? (
        <ul className="space-y-1 pl-5">
          {repeatsSummary && (
            <li key="repeats-summary" className="flex flex-wrap items-baseline gap-2">
              <span className="font-mono text-amber-400">~</span>
              <span className="text-gray-300">num_repeats</span>
              <span className="font-mono text-xs text-gray-400 break-all">
                {repeatsSummary.before} → {repeatsSummary.after}
              </span>
            </li>
          )}
          {settingChanges.map((change, index) => datasetSettingRow(change, index))}
        </ul>
      ) : (
        <div className="space-y-1 pl-5">
          {detail && <div className="text-xs text-gray-500 break-all">{detail}</div>}
          {settings.length > 0 && (
            <div>
              <div className="text-[10px] uppercase tracking-wide text-gray-600">Settings</div>
              <ul className="mt-0.5 space-y-0.5">
                {settings.map(([key, value]) => (
                  <li key={key} className="flex flex-wrap items-baseline gap-x-2 text-xs">
                    <span className="text-gray-400">{key}</span>
                    <span className="font-mono text-gray-500 break-all">{formatConfigValue(value)}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </li>
  );
}

function genericChangeRow(change: ConfigChange, keyIndex: number) {
  const path = stripProcessPrefix(change.path);

  if (change.kind === 'changed') {
    return (
      <li key={changeKey(change, keyIndex)} className="flex flex-col gap-0.5 py-1">
        <span className="flex items-start gap-2">
          <span className="mt-0.5 font-mono text-amber-400">~</span>
          <span className="text-gray-200 break-all">{path}</span>
        </span>
        <span className="pl-4 font-mono text-xs text-gray-400 break-all">
          {formatConfigValue(change.before)} → {formatConfigValue(change.after)}
        </span>
      </li>
    );
  }

  const added = change.kind === 'added';
  const value = added ? change.after : change.before;
  const label = change.label ?? (isDatasetPath(change.path) ? change.itemKey : undefined);

  return (
    <li key={changeKey(change, keyIndex)} className="flex flex-col gap-0.5 py-1">
      <span className="flex items-start gap-2">
        <span className={`mt-0.5 font-mono ${added ? 'text-emerald-400' : 'text-rose-400'}`}>{added ? '+' : '−'}</span>
        <span className={added ? 'text-gray-100 break-all' : 'text-gray-400 break-all'}>{path}</span>
        {label && <span className="text-xs text-gray-500">{label}</span>}
      </span>
      <span className="pl-4 font-mono text-xs text-gray-500 break-all">{formatConfigValue(value)}</span>
    </li>
  );
}

function SnapshotSummary({ config }: { config: unknown }) {
  const processConfig = asRecord(getAtPath(config, ['config', 'process', 0]));
  if (!processConfig) {
    return <p className="text-sm text-gray-400">This revision has no readable process config.</p>;
  }

  const model = asRecord(processConfig.model) ?? {};
  const network = asRecord(processConfig.network) ?? {};
  const train = asRecord(processConfig.train) ?? {};
  const save = asRecord(processConfig.save) ?? {};
  const sample = asRecord(processConfig.sample) ?? {};
  const datasets = Array.isArray(processConfig.datasets) ? processConfig.datasets : [];

  const rows: { label: string; value: string }[] = [];
  if (model.name_or_path) rows.push({ label: 'Base model', value: String(model.name_or_path) });

  const networkBits: string[] = [];
  if (network.type) networkBits.push(String(network.type));
  if (network.linear !== undefined) {
    networkBits.push(
      network.linear_alpha !== undefined
        ? `linear ${network.linear}/${network.linear_alpha}`
        : `linear ${network.linear}`,
    );
  }
  if (network.conv !== undefined) {
    networkBits.push(
      network.conv_alpha !== undefined ? `conv ${network.conv}/${network.conv_alpha}` : `conv ${network.conv}`,
    );
  }
  if (networkBits.length > 0) rows.push({ label: 'Network', value: networkBits.join(' · ') });

  const trainBits: string[] = [];
  if (train.steps !== undefined) trainBits.push(`${Number(train.steps).toLocaleString()} steps`);
  if (train.lr !== undefined) trainBits.push(`lr ${train.lr}`);
  if (train.batch_size !== undefined) trainBits.push(`batch ${train.batch_size}`);
  if (train.optimizer) trainBits.push(String(train.optimizer));
  if (train.gradient_accumulation !== undefined) {
    trainBits.push(`grad accum ${train.gradient_accumulation}`);
  }
  if (trainBits.length > 0) rows.push({ label: 'Training', value: trainBits.join(' · ') });

  const saveBits: string[] = [];
  if (save.save_every !== undefined) saveBits.push(`every ${save.save_every}`);
  if (save.dtype) saveBits.push(String(save.dtype));
  if (save.save_format) saveBits.push(String(save.save_format));
  if (saveBits.length > 0) rows.push({ label: 'Saving', value: saveBits.join(' · ') });

  if (sample.sample_every !== undefined) {
    rows.push({ label: 'Sampling', value: `every ${sample.sample_every}` });
  }

  return (
    <div className="space-y-4">
      <div className="rounded-lg border border-gray-800 bg-gray-900/60 p-3 sm:p-4">
        <h3 className="mb-3 text-sm font-semibold text-gray-100">Configuration at this run</h3>
        <dl className="grid grid-cols-1 gap-x-4 gap-y-2 text-sm sm:grid-cols-[9rem_1fr]">
          {rows.map(row => (
            <div key={row.label} className="contents">
              <dt className="text-gray-500">{row.label}</dt>
              <dd className="text-gray-200 break-all">{row.value}</dd>
            </div>
          ))}
        </dl>
      </div>

      <div className="rounded-lg border border-gray-800 bg-gray-900/60 p-3 sm:p-4">
        <h3 className="mb-2 text-sm font-semibold text-gray-100">
          Datasets <span className="text-gray-500">({datasets.length})</span>
        </h3>
        {datasets.length === 0 ? (
          <p className="text-sm text-gray-500">No datasets configured.</p>
        ) : (
          <ul className="space-y-2">
            {datasets.map((item, index) => {
              const dataset = asRecord(item);
              return (
                <li key={`${dataset?.folder_path ?? 'dataset'}-${index}`} className="text-sm">
                  <div className="text-gray-200 break-all">{datasetName(dataset)}</div>
                  <div className="text-xs text-gray-500 break-all">{datasetDetail(dataset)}</div>
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </div>
  );
}

function revisionToTarget(revision: ConfigRevision) {
  return {
    id: revision.id,
    label: `Run ${revision.runIndex}`,
    config: revision.config,
    startStep: revision.startStep,
    endStep: revision.endStep,
    createdAt: revision.createdAt,
    source: revision.source,
    warnings: revision.warnings,
  };
}

export default function JobConfigHistory({ job }: Props) {
  const [history, setHistory] = useState<ConfigHistory | null>(null);
  const [status, setStatus] = useState<Status>('loading');
  const [reloadKey, setReloadKey] = useState(0);
  const [selectedId, setSelectedId] = useState<SelectedId>(null);
  const [baselineMode, setBaselineMode] = useState<BaselineMode>('previous');
  const [showYaml, setShowYaml] = useState(false);
  const [viewMode, setViewMode] = useState<ViewMode>('summary');

  useEffect(() => {
    let cancelled = false;
    setStatus('loading');
    apiClient
      .get(`/api/jobs/${job.id}/config-history`)
      .then(res => {
        if (cancelled) return;
        const data = res.data as ConfigHistory;
        setHistory(data);
        const latest = data.revisions[data.revisions.length - 1];
        setSelectedId(data.draft ? 'draft' : (latest?.id ?? null));
        setStatus('success');
      })
      .catch(error => {
        if (cancelled) return;
        console.error('Error loading config history:', error);
        setStatus('error');
      });
    return () => {
      cancelled = true;
    };
  }, [job.id, reloadKey]);

  const revisions = history?.revisions ?? [];
  const draft = history?.draft ?? null;

  const selectedIndex = revisions.findIndex(revision => revision.id === selectedId);
  const selectedRevision = selectedIndex >= 0 ? revisions[selectedIndex] : null;

  const target =
    selectedId === 'draft' && draft
      ? {
          id: 'draft' as const,
          label: 'Saved — not yet run',
          config: draft.config,
          startStep: null,
          endStep: null,
          createdAt: draft.createdAt,
          source: 'saved',
          warnings: [] as string[],
        }
      : selectedRevision
        ? revisionToTarget(selectedRevision)
        : revisions.length > 0
          ? revisionToTarget(revisions[revisions.length - 1])
          : null;

  const baseline = useMemo(() => {
    if (!target) return null;
    if (target.id === 'draft') return revisions[revisions.length - 1] ?? null;
    if (selectedIndex < 0) return null;
    if (baselineMode === 'initial') return selectedIndex > 0 ? revisions[0] : null;
    return selectedIndex > 0 ? revisions[selectedIndex - 1] : null;
  }, [baselineMode, revisions, selectedIndex, target]);

  const changes = useMemo(() => {
    if (!target || !baseline) return [];
    return diffConfigs(baseline.config, target.config);
  }, [baseline, target]);

  const groups = useMemo(() => {
    const grouped = new Map<string, ConfigChange[]>();
    for (const change of changes) {
      const section = changeSection(change.path);
      const list = grouped.get(section) ?? [];
      list.push(change);
      grouped.set(section, list);
    }
    return [...grouped.entries()]
      .sort((a, b) => sectionRank(a[0]) - sectionRank(b[0]) || a[0].localeCompare(b[0]))
      .map(([section, list]) => ({ section, label: sectionLabel(section), changes: list }));
  }, [changes]);

  const datasetGroups = useMemo(
    () => buildDatasetGroups(changes, baseline?.config, target?.config),
    [baseline, changes, target],
  );

  const otherGroups = useMemo(() => groups.filter(group => group.section !== 'datasets'), [groups]);

  const counts = useMemo(
    () => ({
      added: changes.filter(change => change.kind === 'added').length,
      removed: changes.filter(change => change.kind === 'removed').length,
      changed: changes.filter(change => change.kind === 'changed').length,
    }),
    [changes],
  );

  const yamlText = useMemo(() => {
    if (!target) return '';
    try {
      return toYaml(target.config);
    } catch (error) {
      console.error('Error rendering YAML:', error);
      return '';
    }
  }, [target]);

  const baselineYaml = useMemo(() => {
    if (!baseline) return '';
    try {
      return toYaml(baseline.config);
    } catch (error) {
      console.error('Error rendering baseline YAML:', error);
      return '';
    }
  }, [baseline]);

  if (status === 'loading') {
    return (
      <div className="flex h-full items-center justify-center text-gray-400">
        <Loader2 className="mr-2 h-5 w-5 animate-spin" />
        <span className="text-sm">Loading configuration history…</span>
      </div>
    );
  }

  if (status === 'error' || !history) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-3 text-gray-400">
        <div className="flex items-center gap-2 text-rose-400">
          <AlertCircle className="h-5 w-5" />
          <span className="text-sm">Could not load configuration history.</span>
        </div>
        <button
          type="button"
          className="rounded border border-gray-700 px-3 py-1 text-sm hover:bg-gray-800"
          onClick={() => setReloadKey(key => key + 1)}
        >
          Retry
        </button>
      </div>
    );
  }

  const hasBaseline = baseline !== null;

  return (
    <div className="relative flex h-full min-h-0 flex-col md:flex-row">
      <aside className="w-full shrink-0 overflow-y-auto border-b border-gray-800 bg-gray-900/40 md:w-72 md:border-b-0 md:border-r">
        <div className="flex items-center justify-between border-b border-gray-800 px-3 py-2 text-sm font-semibold text-gray-200">
          <span className="flex items-center gap-2">
            <History className="h-4 w-4 text-gray-500" />
            Runs
          </span>
          <button
            type="button"
            title="Refresh history"
            onClick={() => setReloadKey(key => key + 1)}
            className="rounded p-1 text-gray-500 hover:bg-gray-800 hover:text-gray-200"
          >
            <RefreshCw className="h-3.5 w-3.5" />
          </button>
        </div>

        {history.warnings.length > 0 && (
          <div className="border-b border-gray-800 px-3 py-2 text-xs text-amber-400">
            {history.warnings.map(warning => (
              <div key={warning} className="flex items-start gap-1.5">
                <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                <span>{warning}</span>
              </div>
            ))}
          </div>
        )}

        <div className="space-y-1 p-2">
          {revisions.map(revision => {
            const active = revision.id === selectedId;
            const stepRange =
              revision.startStep !== null
                ? revision.endStep !== null
                  ? `steps ${formatStep(revision.startStep)}–${formatStep(revision.endStep)}`
                  : `from step ${formatStep(revision.startStep)}`
                : 'step unknown';
            return (
              <button
                key={revision.id}
                type="button"
                onClick={() => {
                  setSelectedId(revision.id);
                  setShowYaml(false);
                }}
                className={`w-full rounded-lg border px-3 py-2 text-left transition ${
                  active
                    ? 'border-sky-500/60 bg-sky-500/10'
                    : 'border-transparent hover:border-gray-700 hover:bg-gray-800/60'
                }`}
              >
                <div className="flex items-baseline justify-between gap-2">
                  <span className="text-sm font-medium text-gray-100">Run {revision.runIndex}</span>
                  <span className="text-[11px] text-gray-500">{formatDate(revision.createdAt)}</span>
                </div>
                <div className="text-xs text-gray-400">{stepRange}</div>
                <div className="mt-0.5 text-[11px] text-gray-600">
                  {SOURCE_LABELS[revision.source] ?? revision.source}
                </div>
                {revision.warnings.map(warning => (
                  <div key={warning} className="mt-1 flex items-start gap-1 text-[11px] text-amber-400">
                    <AlertCircle className="mt-0.5 h-3 w-3 shrink-0" />
                    <span>{warning}</span>
                  </div>
                ))}
              </button>
            );
          })}

          {draft && (
            <button
              type="button"
              onClick={() => {
                setSelectedId('draft');
                setShowYaml(false);
              }}
              className={`w-full rounded-lg border px-3 py-2 text-left transition ${
                selectedId === 'draft'
                  ? 'border-amber-500/60 bg-amber-500/10'
                  : 'border-transparent hover:border-gray-700 hover:bg-gray-800/60'
              }`}
            >
              <div className="flex items-baseline justify-between gap-2">
                <span className="text-sm font-medium text-amber-200">Saved — not yet run</span>
                <span className="text-[11px] text-gray-500">updated {formatDate(draft.createdAt)}</span>
              </div>
              <div className="text-xs text-gray-400">
                {draft.reason === 'no-runs' ? 'No run has used this config yet' : 'Edited after the last run'}
              </div>
            </button>
          )}

          {revisions.length === 0 && !draft && (
            <p className="px-1 py-3 text-sm text-gray-500">No configuration history is available for this job yet.</p>
          )}
        </div>
      </aside>

      <section className="flex min-h-0 flex-1 flex-col">
        <header className="flex flex-wrap items-center justify-between gap-2 border-b border-gray-800 px-3 py-2 sm:px-4">
          <div className="min-w-0">
            <div className="truncate text-sm font-semibold text-gray-100">
              {target ? target.label : 'No revision selected'}
            </div>
            {target && (
              <div className="text-xs text-gray-500">
                {target.startStep !== null ? `started at step ${formatStep(target.startStep)}` : 'resume step unknown'}
                {' · '}
                {formatDate(target.createdAt)}
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {target && (
              <div className="flex overflow-hidden rounded border border-gray-700 text-xs">
                <button
                  type="button"
                  onClick={() => setViewMode('summary')}
                  className={`px-2 py-1 ${viewMode === 'summary' ? 'bg-gray-700 text-white' : 'text-gray-400 hover:bg-gray-800'}`}
                >
                  Summary
                </button>
                <button
                  type="button"
                  onClick={() => setViewMode('yaml-diff')}
                  className={`px-2 py-1 ${viewMode === 'yaml-diff' ? 'bg-gray-700 text-white' : 'text-gray-400 hover:bg-gray-800'}`}
                >
                  YAML diff
                </button>
              </div>
            )}

            {target && selectedIndex > 0 && (
              <div className="flex overflow-hidden rounded border border-gray-700 text-xs">
                <button
                  type="button"
                  onClick={() => setBaselineMode('previous')}
                  className={`px-2 py-1 ${baselineMode === 'previous' ? 'bg-gray-700 text-white' : 'text-gray-400 hover:bg-gray-800'}`}
                >
                  Since previous
                </button>
                <button
                  type="button"
                  onClick={() => setBaselineMode('initial')}
                  className={`px-2 py-1 ${baselineMode === 'initial' ? 'bg-gray-700 text-white' : 'text-gray-400 hover:bg-gray-800'}`}
                >
                  Since initial
                </button>
              </div>
            )}

            {target && (
              <button
                type="button"
                onClick={() => setShowYaml(true)}
                className="flex items-center gap-1.5 rounded border border-gray-700 px-2 py-1 text-xs text-gray-300 hover:bg-gray-800"
              >
                <FileCode2 className="h-3.5 w-3.5" />
                Full YAML
              </button>
            )}
          </div>
        </header>

        <div className={viewMode === 'yaml-diff' ? 'min-h-0 flex-1' : 'min-h-0 flex-1 overflow-y-auto p-3 sm:p-4'}>
          {viewMode === 'yaml-diff' && target ? (
            <div className="flex h-full flex-col">
              {!baseline && (
                <div className="border-b border-gray-800 px-3 py-1 text-xs text-gray-500 sm:px-4">
                  No earlier revision to compare against — the full config is shown as added.
                </div>
              )}
              <div className="min-h-0 flex-1">
                <DiffEditor
                  height="100%"
                  width="100%"
                  language="yaml"
                  original={baselineYaml}
                  modified={yamlText}
                  theme="vs-dark"
                  options={{
                    readOnly: true,
                    minimap: { enabled: false },
                    scrollBeyondLastLine: false,
                    automaticLayout: true,
                    renderSideBySide: true,
                    ignoreTrimWhitespace: false,
                  }}
                />
              </div>
            </div>
          ) : !target ? (
            <p className="text-sm text-gray-500">Select a run to see its changes.</p>
          ) : !hasBaseline ? (
            <SnapshotSummary config={target.config} />
          ) : changes.length === 0 ? (
            <div className="rounded-lg border border-gray-800 bg-gray-900/60 p-4 text-sm text-gray-400">
              {target.id === 'draft'
                ? 'No changes since the last run. This config is ready to run as-is.'
                : 'No configuration changes for this run — it resumed with the same setup.'}
            </div>
          ) : (
            <div className="space-y-5">
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span className="rounded bg-emerald-500/10 px-2 py-0.5 text-emerald-400">+{counts.added} added</span>
                <span className="rounded bg-rose-500/10 px-2 py-0.5 text-rose-400">−{counts.removed} removed</span>
                <span className="rounded bg-amber-500/10 px-2 py-0.5 text-amber-400">~{counts.changed} changed</span>
                <span className="text-gray-500">
                  compared with {baseline ? `Run ${baseline.runIndex}` : 'the initial run'}
                  {baselineMode === 'initial' && selectedIndex > 0 ? ' (initial)' : ''}
                </span>
              </div>

              {datasetGroups.length > 0 && (
                <div>
                  <h3 className="mb-1 flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-gray-500">
                    Datasets
                    <span className="rounded bg-gray-800 px-1.5 py-0.5 text-[10px] text-gray-400">
                      {datasetGroups.length}
                    </span>
                  </h3>
                  <ul className="divide-y divide-gray-800/60 rounded-lg border border-gray-800 bg-gray-900/60 px-3 py-1">
                    {datasetGroups.map((group, index) => datasetGroupRow(group, index))}
                  </ul>
                </div>
              )}

              {otherGroups.map(group => (
                <div key={group.section}>
                  <h3 className="mb-1 flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-gray-500">
                    {group.label}
                    <span className="rounded bg-gray-800 px-1.5 py-0.5 text-[10px] text-gray-400">
                      {group.changes.length}
                    </span>
                  </h3>
                  <ul className="divide-y divide-gray-800/60 rounded-lg border border-gray-800 bg-gray-900/60 px-3 py-1">
                    {group.changes.map((change, index) => genericChangeRow(change, index))}
                  </ul>
                </div>
              ))}
            </div>
          )}
        </div>
      </section>

      {showYaml && target && (
        <div className="absolute inset-0 z-30 flex flex-col bg-gray-950">
          <div className="flex items-center justify-between border-b border-gray-800 px-3 py-2 sm:px-4">
            <div className="text-sm text-gray-200">
              Full config — {target.label}
              {target.startStep !== null && (
                <span className="ml-2 text-xs text-gray-500">started at step {formatStep(target.startStep)}</span>
              )}
            </div>
            <button
              type="button"
              onClick={() => setShowYaml(false)}
              className="rounded border border-gray-700 px-2 py-1 text-xs text-gray-300 hover:bg-gray-800"
            >
              Close
            </button>
          </div>
          <div className="min-h-0 flex-1">
            <Editor
              height="100%"
              width="100%"
              defaultLanguage="yaml"
              value={yamlText}
              theme="vs-dark"
              options={{
                minimap: { enabled: true },
                scrollBeyondLastLine: false,
                automaticLayout: true,
                readOnly: true,
              }}
            />
          </div>
        </div>
      )}
    </div>
  );
}
