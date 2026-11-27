import test from "node:test";
import assert from "node:assert/strict";
import {
  GENERATE_QUEUE_KEY,
  MAX_QUEUE_ITEMS,
  appendQueueItem,
  createQueueItem,
  dropQueueItem,
  loadQueue,
  nextPendingQueueItem,
  parseQueue,
  patchQueueItem,
  queueCounts,
  saveQueue,
} from "../ui/src/components/generate/generateQueue.ts";

const snapshot = () => ({
  arch: "zimage",
  prompt: "a red fox",
  model: {
    name_or_path: "model.safetensors",
    loras: [{ path: "a.safetensors", strength: 0.5 }],
  },
  sample: { prompt: "a red fox", width: 1024, height: 1024, seed: -1 },
});

const item = (
  id: string,
  status: "pending" | "running" | "error" | "interrupted" = "pending",
) => ({
  ...createQueueItem(snapshot(), { id, now: 1 }),
  status,
});

test("queue snapshots are independent of later form edits", () => {
  const source = snapshot();
  const queued = createQueueItem(source, { id: "one", now: 123 });
  source.model.loras[0].strength = -1;
  source.sample.prompt = "changed";
  assert.equal(queued.model.loras[0].strength, 0.5);
  assert.equal(queued.sample.prompt, "a red fox");
  assert.equal(queued.createdAt, 123);
  assert.equal(queued.status, "pending");
});

test("reloading marks an in-flight run interrupted instead of duplicating it", () => {
  const stored = JSON.stringify([
    item("a"),
    item("b", "running"),
    item("c", "error"),
  ]);
  const loaded = parseQueue(stored);
  assert.deepEqual(
    loaded.map((entry) => [entry.id, entry.status]),
    [
      ["a", "pending"],
      ["b", "interrupted"],
      ["c", "error"],
    ],
  );
});

test("malformed entries are dropped and the queue is capped", () => {
  const many = Array.from({ length: MAX_QUEUE_ITEMS + 5 }, (_, i) =>
    item(`id-${i}`),
  );
  const loaded = parseQueue(JSON.stringify([{ nope: true }, ...many, null]));
  assert.equal(loaded.length, MAX_QUEUE_ITEMS);
  assert.equal(loaded[0].id, `id-${5}`);
  assert.equal(parseQueue("not json").length, 0);
  assert.equal(parseQueue('{"a":1}').length, 0);
});

test("append, patch and drop preserve order and do not mutate the input", () => {
  const initial = [item("a"), item("b")];
  const appended = appendQueueItem(initial, item("c"));
  assert.equal(initial.length, 2);
  assert.deepEqual(
    appended.map((entry) => entry.id),
    ["a", "b", "c"],
  );
  const patched = patchQueueItem(appended, "b", {
    status: "error",
    error: "boom",
  });
  assert.equal(appended[1].status, "pending");
  assert.equal(patched[1].status, "error");
  assert.equal(patched[1].error, "boom");
  assert.deepEqual(
    dropQueueItem(appended, "b").map((entry) => entry.id),
    ["a", "c"],
  );
});

test("only pending items are selected for the worker", () => {
  const queue = [
    item("running", "running"),
    item("failed", "error"),
    item("next"),
    item("later"),
  ];
  assert.equal(nextPendingQueueItem(queue)?.id, "next");
  assert.equal(
    nextPendingQueueItem([item("interrupted", "interrupted")]),
    null,
  );
});

test("counts separate waiting, active, failed and interrupted work", () => {
  const counts = queueCounts([
    item("a"),
    item("b"),
    item("c", "running"),
    item("d", "error"),
    item("e", "interrupted"),
  ]);
  assert.deepEqual(counts, {
    pending: 2,
    running: 1,
    error: 1,
    interrupted: 1,
    active: 3,
    total: 5,
  });
});

test("storage round trip uses the versioned key and tolerates unavailable storage", () => {
  const store = new Map<string, string>();
  const storage = {
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => void store.set(key, value),
  };
  saveQueue([item("a"), item("b")], storage);
  assert.ok(store.has(GENERATE_QUEUE_KEY));
  assert.deepEqual(
    loadQueue(storage).map((entry) => entry.id),
    ["a", "b"],
  );
  assert.deepEqual(loadQueue(null), []);
  assert.doesNotThrow(() => saveQueue([item("a")], null));
});
