import test from "node:test";
import assert from "node:assert/strict";
import {
  assembleConfigHistory,
  extractConfigDump,
  extractFoundStep,
  extractLastSavedStep,
  extractRunMarker,
  normalizeHistoryConfig,
  startStepFromConfig,
  wrapProcessConfig,
  type ArchiveSource,
  type LogSource,
} from "../ui/src/utils/configHistory.ts";

const dataset = (folder: string, repeats = 1) => ({
  folder_path: folder,
  num_repeats: repeats,
  resolution: [512, 768],
  caption_ext: "txt",
});

const makeProcess = (
  datasets: unknown[],
  train: Record<string, unknown> = {},
) => ({
  type: "diffusion_trainer",
  training_folder: "output",
  sqlite_db_path: "./aitk_db.db",
  network: { type: "lora", linear: 32, linear_alpha: 32 },
  datasets,
  train: { steps: 3000, lr: 0.0001, ...train },
  save: { save_every: 250 },
});

const makeJob = (processConfig: unknown) => ({
  job: "extension",
  config: { name: "my_lora", process: [processConfig] },
  meta: { name: "[name]", version: "1.0" },
});

interface LogOptions {
  foundStep?: number;
  lastStep?: number;
  marker?: { start_step?: number; archive?: string };
}

function logText(processConfig: unknown, options: LogOptions = {}): string {
  const lines = ["Running 1 job", JSON.stringify(processConfig, null, 4)];
  if (options.foundStep !== undefined) {
    lines.push(
      `Found step ${options.foundStep} in metadata, starting from there`,
    );
  }
  if (options.lastStep !== undefined) {
    lines.push(
      `Saved checkpoint to my_lora_${String(options.lastStep).padStart(9, "0")}.safetensors`,
    );
  }
  if (options.marker) {
    lines.push(`[AITK_RUN] ${JSON.stringify(options.marker)}`);
  }
  return `${lines.join("\n")}\n`;
}

test("extracts the config dump without confusing the run marker", () => {
  const processConfig = makeProcess([dataset("/data/a")]);
  const text = logText(processConfig, {
    marker: { start_step: 2000, archive: "configs/r2.json" },
  });

  assert.deepEqual(extractConfigDump(text), processConfig);
  assert.deepEqual(extractRunMarker(text), {
    start_step: 2000,
    archive: "configs/r2.json",
  });
  assert.equal(extractFoundStep(text), null);
});

test("reads the resume step from the trainer message", () => {
  assert.equal(
    extractFoundStep("Found step 12500 in metadata, starting from there\n"),
    12500,
  );
  assert.equal(extractFoundStep("nothing to see here"), null);
});

test("reads the highest saved step from save lines", () => {
  const text = [
    "Saving at step 250",
    "Saved checkpoint to /out/my_lora_000000500.safetensors",
    "Saving at step 750",
    "Saved checkpoint to /out/my_lora_000000500.safetensors",
  ].join("\n");

  assert.equal(extractLastSavedStep(text), 750);
  assert.equal(extractLastSavedStep("no saves here"), null);
});

test("normalizes away runtime-only keys", () => {
  const config = makeJob(makeProcess([dataset("/data/a")]));
  (config.config.process[0] as Record<string, unknown>).engine = {
    job_folder: "/tmp/job",
    endpoint: "http://localhost",
  };

  const normalized = normalizeHistoryConfig(config) as Record<string, any>;

  assert.equal(normalized.meta, undefined);
  assert.equal(normalized.config.process[0].sqlite_db_path, undefined);
  assert.equal(normalized.config.process[0].engine.job_folder, undefined);
  assert.equal(
    normalized.config.process[0].engine.endpoint,
    "http://localhost",
  );
});

test("drops an engine object that only held the injected job folder", () => {
  const config = makeJob(makeProcess([dataset("/data/a")]));
  (config.config.process[0] as Record<string, unknown>).engine = {
    job_folder: "/tmp/job",
  };

  const normalized = normalizeHistoryConfig(config) as Record<string, any>;
  assert.equal(normalized.config.process[0].engine, undefined);
});

test("startStepFromConfig reads an explicit start_step", () => {
  const config = wrapProcessConfig(
    makeProcess([], { start_step: 1000 }),
    "my_lora",
  );
  assert.equal(startStepFromConfig(config), 1000);
  assert.equal(startStepFromConfig(makeJob(makeProcess([]))), null);
});

test("assembles runs, step ranges, and no draft when saved config matches", () => {
  const first = makeProcess([dataset("/data/a")]);
  const second = makeProcess([dataset("/data/a"), dataset("/data/b", 4)]);

  const logs: LogSource[] = [
    {
      name: "logs/0_log.txt",
      mtime: "2026-11-10T10:00:00Z",
      text: logText(first),
    },
    {
      name: "log.txt",
      mtime: "2026-11-11T10:00:00Z",
      text: logText(second, { foundStep: 2000 }),
    },
  ];

  const history = assembleConfigHistory({
    jobName: "my_lora",
    jobUpdatedAt: "2026-11-10T09:00:00Z",
    jobStep: 5000,
    jobConfig: makeJob(second),
    logs,
    archives: [],
  });

  assert.equal(history.revisions.length, 2);
  assert.equal(history.revisions[0].startStep, 0);
  assert.equal(history.revisions[0].endStep, 2000);
  assert.equal(history.revisions[0].source, "log");
  assert.equal(history.revisions[1].startStep, 2000);
  assert.equal(history.revisions[1].endStep, 5000);
  assert.equal(history.revisions[1].source, "log");
  assert.equal(history.draft, null);
  assert.deepEqual(history.warnings, []);
});

test("returns a draft when the saved config differs from the latest run", () => {
  const runOne = makeProcess([dataset("/data/a")]);
  const runTwo = makeProcess([dataset("/data/a"), dataset("/data/b", 4)]);
  const edited = makeProcess([dataset("/data/a"), dataset("/data/b", 12)]);

  const history = assembleConfigHistory({
    jobName: "my_lora",
    jobUpdatedAt: "2026-11-10T09:00:00Z",
    jobStep: 4000,
    jobConfig: makeJob(edited),
    logs: [
      {
        name: "logs/0_log.txt",
        mtime: "2026-11-10T10:00:00Z",
        text: logText(runOne),
      },
      {
        name: "log.txt",
        mtime: "2026-11-11T10:00:00Z",
        text: logText(runTwo, { foundStep: 2000 }),
      },
    ],
    archives: [],
  });

  assert.equal(history.revisions.length, 2);
  assert.equal(history.draft?.reason, "edited");
  assert.ok(history.draft?.config);
});

test("a marker pairs a log with its archive and avoids a duplicate run", () => {
  const processConfig = makeProcess([
    dataset("/data/a"),
    dataset("/data/b", 4),
  ]);
  const archivedJob = makeJob(processConfig);
  const archive: ArchiveSource = {
    file: "configs/r2.json",
    mtime: "2026-11-11T10:00:00Z",
    data: {
      created_at: "2026-11-11T10:00:00Z",
      start_step: 2000,
      config: archivedJob,
    },
  };

  const history = assembleConfigHistory({
    jobName: "my_lora",
    jobUpdatedAt: "2026-11-10T09:00:00Z",
    jobStep: 5000,
    jobConfig: archivedJob,
    logs: [
      {
        name: "log.txt",
        mtime: "2026-11-11T10:00:00Z",
        text: logText(processConfig, {
          foundStep: 2000,
          marker: { start_step: 2000, archive: "configs/r2.json" },
        }),
      },
    ],
    archives: [archive],
  });

  assert.equal(history.revisions.length, 1);
  assert.equal(history.revisions[0].source, "archive");
  assert.equal(history.revisions[0].startStep, 2000);
  assert.equal(history.revisions[0].archive, "configs/r2.json");
  assert.equal(history.draft, null);
});

test("identical log and archive runs are deduped without a marker", () => {
  const processConfig = makeProcess([
    dataset("/data/a"),
    dataset("/data/b", 4),
  ]);
  const archivedJob = makeJob(processConfig);
  const archive: ArchiveSource = {
    file: "configs/r2.json",
    mtime: "2026-11-11T10:00:00Z",
    data: {
      created_at: "2026-11-11T10:00:00Z",
      start_step: 2000,
      config: archivedJob,
    },
  };

  const history = assembleConfigHistory({
    jobName: "my_lora",
    jobUpdatedAt: "2026-11-10T09:00:00Z",
    jobStep: 5000,
    jobConfig: archivedJob,
    logs: [
      {
        name: "log.txt",
        mtime: "2026-11-11T10:00:00Z",
        text: logText(processConfig, { foundStep: 2000, lastStep: 4500 }),
      },
    ],
    archives: [archive],
  });

  assert.equal(history.revisions.length, 1);
  assert.equal(history.revisions[0].source, "archive");
  assert.equal(history.revisions[0].lastSavedStep, 4500);
});

test("a run that resumes below the previous start is flagged", () => {
  const runOne = makeProcess([dataset("/data/a")]);
  const runTwo = makeProcess([dataset("/data/a"), dataset("/data/b")], {
    lr: 0.0002,
  });
  const runThree = makeProcess([dataset("/data/a"), dataset("/data/c")], {
    lr: 0.0003,
  });

  const history = assembleConfigHistory({
    jobName: "my_lora",
    jobUpdatedAt: "2026-11-10T09:00:00Z",
    jobStep: 6000,
    jobConfig: makeJob(runThree),
    logs: [
      {
        name: "logs/0_log.txt",
        mtime: "2026-11-10T10:00:00Z",
        text: logText(runOne),
      },
      {
        name: "logs/1_log.txt",
        mtime: "2026-11-11T10:00:00Z",
        text: logText(runTwo, { foundStep: 5000 }),
      },
      {
        name: "log.txt",
        mtime: "2026-11-12T10:00:00Z",
        text: logText(runThree, { foundStep: 2000 }),
      },
    ],
    archives: [],
  });

  assert.equal(history.revisions.length, 3);
  assert.equal(history.revisions[1].startStep, 5000);
  assert.equal(history.revisions[1].endStep, null);
  assert.equal(history.revisions[2].startStep, 2000);
  assert.ok(
    history.revisions[2].warnings.some((warning) =>
      warning.includes("Step moved backwards"),
    ),
  );
});

test("a deleted newest checkpoint is detected from the previous run's saves", () => {
  const runOne = makeProcess([dataset("/data/a")]);
  const runTwo = makeProcess([dataset("/data/a")], { lr: 0.0002 });

  const history = assembleConfigHistory({
    jobName: "my_lora",
    jobUpdatedAt: "2026-11-11T09:00:00Z",
    jobStep: 1500,
    jobConfig: makeJob(runTwo),
    logs: [
      {
        name: "logs/0_log.txt",
        mtime: "2026-11-10T10:00:00Z",
        text: logText(runOne, { lastStep: 2000 }),
      },
      {
        name: "log.txt",
        mtime: "2026-11-11T10:00:00Z",
        text: logText(runTwo, { foundStep: 1000 }),
      },
    ],
    archives: [],
  });

  assert.equal(history.revisions[0].lastSavedStep, 2000);
  assert.equal(history.revisions[0].endStep, 2000);
  assert.equal(history.revisions[1].startStep, 1000);
  assert.ok(
    history.revisions[1].warnings.some((warning) =>
      warning.includes("Step moved backwards"),
    ),
  );
});

test("config.yaml is a fallback when no logs or archives exist", () => {
  const processConfig = makeProcess([dataset("/data/a")]);

  const history = assembleConfigHistory({
    jobName: "my_lora",
    jobUpdatedAt: "2026-11-10T09:00:00Z",
    jobStep: 1000,
    jobConfig: makeJob(processConfig),
    logs: [],
    archives: [],
    yamlConfig: {
      mtime: "2026-11-10T10:00:00Z",
      config: makeJob(processConfig),
    },
  });

  assert.equal(history.revisions.length, 1);
  assert.equal(history.revisions[0].source, "config-yaml");
  assert.equal(history.revisions[0].startStep, null);
  assert.equal(history.draft, null);
});

test("no sources falls back to the saved config as a draft", () => {
  const processConfig = makeProcess([dataset("/data/a")]);

  const history = assembleConfigHistory({
    jobName: "my_lora",
    jobUpdatedAt: "2026-11-10T09:00:00Z",
    jobStep: 0,
    jobConfig: makeJob(processConfig),
    logs: [],
    archives: [],
  });

  assert.equal(history.revisions.length, 0);
  assert.equal(history.draft?.reason, "no-runs");
  assert.ok(
    history.warnings.some((warning) =>
      warning.includes("No run history found"),
    ),
  );
});
