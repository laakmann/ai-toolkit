import test from "node:test";
import assert from "node:assert/strict";
import {
  configsEqual,
  diffConfigs,
  formatConfigPath,
  getAtPath,
} from "../ui/src/utils/configDiff.ts";

const jobConfig = (
  datasets: unknown[],
  extra: Record<string, unknown> = {},
) => ({
  job: "extension",
  config: {
    name: "my_lora",
    process: [
      {
        type: "diffusion_trainer",
        datasets,
        network: { type: "lora", linear: 32, linear_alpha: 32 },
        train: { steps: 3000, lr: 0.0001 },
        ...extra,
      },
    ],
  },
});

const dataset = (folder: string, repeats = 1) => ({
  folder_path: folder,
  num_repeats: repeats,
  resolution: [512, 768],
  caption_ext: "txt",
});

test("added datasets are reported once per new folder", () => {
  const before = jobConfig([dataset("/data/a")]);
  const after = jobConfig([dataset("/data/a"), dataset("/data/b", 4)]);

  const changes = diffConfigs(before, after);

  assert.equal(changes.length, 1);
  assert.equal(changes[0].kind, "added");
  assert.equal(changes[0].itemKey, "/data/b");
  assert.deepEqual(changes[0].path, ["config", "process", 0, "datasets"]);
  assert.equal((changes[0].after as { num_repeats?: number }).num_repeats, 4);
});

test("removed datasets are reported once per removed folder", () => {
  const before = jobConfig([dataset("/data/a"), dataset("/data/b")]);
  const after = jobConfig([dataset("/data/a")]);

  const changes = diffConfigs(before, after);

  assert.equal(changes.length, 1);
  assert.equal(changes[0].kind, "removed");
  assert.equal(changes[0].itemKey, "/data/b");
  assert.deepEqual(changes[0].path, ["config", "process", 0, "datasets"]);
});

test("dataset reordering is ignored", () => {
  const a = dataset("/data/a");
  const b = dataset("/data/b", 4);

  assert.deepEqual(diffConfigs(jobConfig([a, b]), jobConfig([b, a])), []);
});

test("changed dataset fields point at the dataset and field", () => {
  const before = jobConfig([dataset("/data/a", 1)]);
  const after = jobConfig([dataset("/data/a", 12)]);

  const changes = diffConfigs(before, after);

  assert.equal(changes.length, 1);
  assert.equal(changes[0].kind, "changed");
  assert.deepEqual(changes[0].path, [
    "config",
    "process",
    0,
    "datasets",
    0,
    "num_repeats",
  ]);
  assert.equal(changes[0].before, 1);
  assert.equal(changes[0].after, 12);
});

test("scalar changes keep their full path", () => {
  const before = jobConfig([dataset("/data/a")]);
  const after = jobConfig([dataset("/data/a")], {
    train: { steps: 5000, lr: 0.0001 },
  });

  const changes = diffConfigs(before, after);

  assert.equal(changes.length, 1);
  assert.equal(changes[0].kind, "changed");
  assert.equal(
    formatConfigPath(changes[0].path),
    "config.process[0].train.steps",
  );
  assert.equal(changes[0].before, 3000);
  assert.equal(changes[0].after, 5000);
});

test("primitive array reordering is ignored but additions are reported", () => {
  const before = jobConfig([], {
    network: {
      type: "lora",
      network_kwargs: { ignore_if_contains: ["x", "y"] },
    },
  });
  const reordered = jobConfig([], {
    network: {
      type: "lora",
      network_kwargs: { ignore_if_contains: ["y", "x"] },
    },
  });
  const added = jobConfig([], {
    network: {
      type: "lora",
      network_kwargs: { ignore_if_contains: ["x", "y", "z"] },
    },
  });

  assert.deepEqual(diffConfigs(before, reordered), []);

  const changes = diffConfigs(before, added);
  assert.equal(changes.length, 1);
  assert.equal(changes[0].kind, "added");
  assert.equal(changes[0].label, "z");
});

test("object key additions and removals are reported at their path", () => {
  const before = jobConfig([], { save: { save_every: 250 } });
  const after = jobConfig([], { save: { save_every: 250, dtype: "bf16" } });

  const changes = diffConfigs(before, after);
  assert.equal(changes.length, 1);
  assert.equal(changes[0].kind, "added");
  assert.deepEqual(changes[0].path, ["config", "process", 0, "save", "dtype"]);
});

test("configsEqual ignores object key order", () => {
  assert.equal(
    configsEqual(
      { a: 1, b: { c: 2, d: [3, 4] } },
      { b: { d: [3, 4], c: 2 }, a: 1 },
    ),
    true,
  );
  assert.equal(configsEqual({ a: 1 }, { a: 2 }), false);
});

test("getAtPath reads through arrays and objects", () => {
  const config = jobConfig([dataset("/data/a")]);
  assert.equal(
    getAtPath(config, ["config", "process", 0, "datasets", 0, "folder_path"]),
    "/data/a",
  );
  assert.equal(getAtPath(config, ["config", "process", 1]), undefined);
});
