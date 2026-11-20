import fs from 'fs/promises';
import type { FileHandle } from 'fs/promises';
import path from 'path';
import { parse as parseYaml } from 'yaml';

import {
  assembleConfigHistory,
  type ArchiveSource,
  type ConfigHistory,
  type LogSource,
  type YamlSource,
} from '@/utils/configHistory';

// The config dump is at the very top of every run log. We only need the head;
// training logs themselves can be hundreds of megabytes. The tail is kept so
// the last saved checkpoint step can be recovered even after cleanup.
const LOG_HEAD_BYTES = 4 * 1024 * 1024;
const LOG_TAIL_BYTES = 256 * 1024;

export interface ReadConfigHistoryInput {
  jobFolder: string;
  jobName: string;
  jobConfig: unknown;
  jobStep: number | null;
  jobUpdatedAt: string | null;
}

async function isDirectory(candidate: string): Promise<boolean> {
  try {
    return (await fs.stat(candidate)).isDirectory();
  } catch {
    return false;
  }
}

async function readLogText(filePath: string): Promise<string> {
  let handle: FileHandle | null = null;
  try {
    handle = await fs.open(filePath, 'r');
    const stat = await handle.stat();
    const size = stat.size;
    if (size === 0) return '';

    const headLength = Math.min(size, LOG_HEAD_BYTES);
    const head = Buffer.alloc(headLength);
    await handle.read(head, 0, headLength, 0);

    if (size <= LOG_HEAD_BYTES) return head.toString('utf8');

    const tailLength = Math.min(size - headLength, LOG_TAIL_BYTES);
    const tail = Buffer.alloc(tailLength);
    await handle.read(tail, 0, tailLength, size - tailLength);

    return `${head.toString('utf8')}\n\n[... log tail ...]\n\n${tail.toString('utf8')}`;
  } catch {
    return '';
  } finally {
    if (handle) await handle.close().catch(() => undefined);
  }
}

async function listLogs(jobFolder: string): Promise<LogSource[]> {
  const logs: { name: string; filePath: string; mtime: string }[] = [];
  const logsDir = path.join(jobFolder, 'logs');

  try {
    const entries = await fs.readdir(logsDir);
    const rotated = entries
      .map(name => ({ name, match: /^(\d+)_log\.txt$/.exec(name) }))
      .filter(entry => entry.match !== null)
      .sort((a, b) => Number(a.match?.[1] ?? 0) - Number(b.match?.[1] ?? 0));

    for (const entry of rotated) {
      const filePath = path.join(logsDir, entry.name);
      try {
        const stat = await fs.stat(filePath);
        logs.push({ name: `logs/${entry.name}`, filePath, mtime: stat.mtime.toISOString() });
      } catch {
        // a rotation can race this read; just skip the missing file
      }
    }
  } catch {
    // no rotated logs yet
  }

  const currentLog = path.join(jobFolder, 'log.txt');
  try {
    const stat = await fs.stat(currentLog);
    logs.push({ name: 'log.txt', filePath: currentLog, mtime: stat.mtime.toISOString() });
  } catch {
    // the job has never been started
  }

  const sources: LogSource[] = [];
  for (const log of logs) {
    sources.push({
      name: log.name,
      mtime: log.mtime,
      text: await readLogText(log.filePath),
    });
  }
  return sources;
}

export function configSaveRoots(jobFolder: string, jobName: string, jobConfig: unknown): string[] {
  const roots = new Set<string>([path.resolve(jobFolder)]);
  const job = jobConfig && typeof jobConfig === 'object' ? (jobConfig as Record<string, any>) : null;
  const processConfig = job?.config?.process?.[0];
  if (!processConfig || typeof processConfig !== 'object') return [...roots];

  const processName = typeof processConfig.name === 'string' && processConfig.name ? processConfig.name : jobName;
  if (processName !== jobName) {
    roots.add(path.resolve(path.dirname(jobFolder), processName));
  }

  // The trainer interprets a relative training_folder against its cwd (the
  // toolkit root), which is the training folder's parent for the default layout.
  if (typeof processConfig.training_folder === 'string' && processConfig.training_folder) {
    const trainingFolder = processConfig.training_folder;
    if (path.isAbsolute(trainingFolder)) {
      roots.add(path.resolve(trainingFolder, processName));
    } else {
      roots.add(path.resolve(path.dirname(jobFolder), '..', trainingFolder, processName));
    }
  }

  return [...roots];
}

async function listArchives(jobFolder: string, jobName: string, jobConfig: unknown): Promise<ArchiveSource[]> {
  const archives: ArchiveSource[] = [];
  const seen = new Set<string>();

  for (const saveRoot of configSaveRoots(jobFolder, jobName, jobConfig)) {
    if (!(await isDirectory(saveRoot))) continue;
    const configsDir = path.join(saveRoot, 'configs');

    let entries: string[];
    try {
      entries = await fs.readdir(configsDir);
    } catch {
      continue;
    }

    for (const entry of entries) {
      if (!entry.endsWith('.json')) continue;
      const filePath = path.join(configsDir, entry);
      if (seen.has(filePath)) continue;
      seen.add(filePath);
      try {
        const [text, stat] = await Promise.all([fs.readFile(filePath, 'utf8'), fs.stat(filePath)]);
        archives.push({
          file: `configs/${entry}`,
          mtime: stat.mtime.toISOString(),
          data: JSON.parse(text),
        });
      } catch (error) {
        console.warn(`Skipping unreadable config archive ${filePath}:`, error);
      }
    }
  }

  return archives;
}

async function readYamlConfig(jobFolder: string, jobName: string, jobConfig: unknown): Promise<YamlSource | null> {
  let newest: YamlSource | null = null;
  let newestMtime = -Infinity;

  for (const saveRoot of configSaveRoots(jobFolder, jobName, jobConfig)) {
    const filePath = path.join(saveRoot, 'config.yaml');
    try {
      const [text, stat] = await Promise.all([fs.readFile(filePath, 'utf8'), fs.stat(filePath)]);
      if (stat.mtimeMs > newestMtime) {
        newestMtime = stat.mtimeMs;
        newest = { config: parseYaml(text), mtime: stat.mtime.toISOString() };
      }
    } catch {
      // try the next candidate
    }
  }
  return newest;
}

export async function readConfigHistory(input: ReadConfigHistoryInput): Promise<ConfigHistory> {
  const [logs, archives, yamlConfig] = await Promise.all([
    listLogs(input.jobFolder),
    listArchives(input.jobFolder, input.jobName, input.jobConfig),
    readYamlConfig(input.jobFolder, input.jobName, input.jobConfig),
  ]);

  return assembleConfigHistory({
    jobName: input.jobName,
    jobUpdatedAt: input.jobUpdatedAt,
    jobStep: input.jobStep,
    jobConfig: input.jobConfig,
    logs,
    archives,
    yamlConfig,
  });
}
