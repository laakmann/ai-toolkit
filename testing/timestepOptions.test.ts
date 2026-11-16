import test from "node:test";
import assert from "node:assert/strict";
import { auditJobConfig } from "../ui/src/app/jobs/new/audit.ts";
import {
  FIXED_STEP_TIMESTEP_TYPES,
  RANGE_IGNORING_TIMESTEP_TYPES,
  TIMESTEP_TYPE_OPTIONS,
  TIMESTEP_TYPES,
} from "../ui/src/app/jobs/new/audit.ts";

const configFor = (timestepType: string, datasetType?: string) => ({
  job: "extension",
  config: {
    name: "test",
    process: [
      {
        type: "diffusion_trainer",
        training_folder: "output",
        device: "cuda",
        save: {},
        model: { arch: "ideogram4", name_or_path: "x" },
        sample: {},
        logging: {},
        train: {
          batch_size: 1,
          noise_scheduler: "flowmatch",
          timestep_type: timestepType,
          content_or_style: "balanced",
          num_train_timesteps: 1000,
          steps: 1000,
        },
        datasets: [
          {
            folder_path: "/data/a",
            resolution: [512],
            num_frames: 1,
            ...(datasetType ? { timestep_type: datasetType } : {}),
          },
        ],
      },
    ],
  },
  meta: { name: "[name]", version: "1.0" },
});

const arch = { name: "ideogram4", group: "image", additionalSections: [] };

test("every selectable timestep type is accepted at the global level", () => {
  for (const option of TIMESTEP_TYPE_OPTIONS) {
    const issues = auditJobConfig({
      config: configFor(option.value) as any,
      arch,
    });
    assert.ok(
      !issues.some((issue) => issue.id === "train.timestep_type.invalid"),
      `audit rejects selectable timestep type "${option.value}"`,
    );
  }
});

test("every selectable timestep type is accepted as a dataset override", () => {
  for (const option of TIMESTEP_TYPE_OPTIONS) {
    const issues = auditJobConfig({
      config: configFor("sigmoid", option.value) as any,
      arch,
    });
    assert.ok(
      !issues.some((issue) => issue.id === "dataset.0.timestep_type.invalid"),
      `audit rejects selectable dataset timestep type "${option.value}"`,
    );
  }
});

test("timestep options are unique and non-empty", () => {
  assert.equal(new Set(TIMESTEP_TYPES).size, TIMESTEP_TYPES.length);
  for (const option of TIMESTEP_TYPE_OPTIONS) {
    assert.ok(option.value.length > 0);
    assert.ok(option.label.length > 0);
  }
  assert.deepEqual(
    [...TIMESTEP_TYPES].sort(),
    [...TIMESTEP_TYPE_OPTIONS.map((option) => option.value)].sort(),
  );
});

test("fixed-step types are exactly the *_step schedules", () => {
  assert.deepEqual([...FIXED_STEP_TIMESTEP_TYPES].sort(), [
    "eight_step",
    "four_step",
    "one_step",
    "two_step",
  ]);
  for (const type of FIXED_STEP_TIMESTEP_TYPES) {
    assert.ok(TIMESTEP_TYPES.includes(type));
    assert.ok(RANGE_IGNORING_TIMESTEP_TYPES.has(type));
  }
});

test("next_sample ignores the denoising range but is not fixed-step", () => {
  assert.ok(TIMESTEP_TYPES.includes("next_sample"));
  assert.ok(RANGE_IGNORING_TIMESTEP_TYPES.has("next_sample"));
  assert.ok(!FIXED_STEP_TIMESTEP_TYPES.has("next_sample"));
});

test("the schedules the global UI previously exposed are still offered", () => {
  for (const type of ["sigmoid", "linear", "shift", "weighted"]) {
    assert.ok(TIMESTEP_TYPES.includes(type), `missing ${type}`);
  }
});
