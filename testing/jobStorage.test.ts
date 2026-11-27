import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { collectJobStorage } from '../ui/src/server/jobStorage.ts';

async function writeFile(filePath: string, bytes: number) {
  await fs.mkdir(path.dirname(filePath), { recursive: true });
  await fs.writeFile(filePath, Buffer.alloc(bytes, 1));
}

async function makeJobFolder() {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'aitk-job-storage-'));
  const jobFolder = path.join(root, 'my-job');

  await writeFile(path.join(jobFolder, 'my-job.safetensors'), 100);
  await writeFile(path.join(jobFolder, 'optimizer.pt'), 50);
  await writeFile(path.join(jobFolder, 'CRITIC_my-job.safetensors'), 25);
  await writeFile(path.join(jobFolder, 'README.md'), 10);
  await writeFile(path.join(jobFolder, 'config.yaml'), 7);
  await writeFile(path.join(jobFolder, 'loss.csv'), 9);

  await writeFile(path.join(jobFolder, 'samples', 'step_10_0.jpg'), 20);
  await writeFile(path.join(jobFolder, 'samples', '.thumbs', 'step_10_0.webp'), 5);
  await writeFile(path.join(jobFolder, 'samples', '.rounds', 'step_10.json'), 3);
  await writeFile(path.join(jobFolder, 'samples_batch', 'batch_0.jpg'), 7);
  await writeFile(path.join(jobFolder, 'previews', 'preview-1', 'image.png'), 4);
  await writeFile(path.join(jobFolder, 'outputs', 'request-1', 'image.png'), 6);

  await writeFile(path.join(jobFolder, 'nested', 'extra.pth'), 11);
  await writeFile(path.join(jobFolder, 'nested', 'notes.txt'), 13);

  await writeFile(path.join(jobFolder, 'my-job_diffusers', 'model.safetensors'), 12);
  await writeFile(path.join(jobFolder, 'my-job_diffusers', 'config.json'), 8);

  return { root, jobFolder };
}

test('splits job folders into checkpoints and sample output', async () => {
  const { root, jobFolder } = await makeJobFolder();
  try {
    const storage = await collectJobStorage(jobFolder);

    assert.equal(storage.exists, true);
    assert.equal(storage.checkpoints_bytes, 206);
    assert.equal(storage.samples_bytes, 45);
    assert.equal(storage.total_bytes, 251);
  } finally {
    await fs.rm(root, { recursive: true, force: true });
  }
});

test('missing job folders report no storage', async () => {
  const missing = path.join(os.tmpdir(), `aitk-job-storage-missing-${Date.now()}`);
  const storage = await collectJobStorage(missing);

  assert.deepEqual(storage, {
    exists: false,
    checkpoints_bytes: 0,
    samples_bytes: 0,
    total_bytes: 0,
  });
});

test('files outside both categories are not counted', async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'aitk-job-storage-other-'));
  const jobFolder = path.join(root, 'logs-only');
  try {
    await writeFile(path.join(jobFolder, 'README.md'), 100);
    await writeFile(path.join(jobFolder, 'configs', 'config.yaml'), 200);

    const storage = await collectJobStorage(jobFolder);

    assert.equal(storage.exists, true);
    assert.equal(storage.checkpoints_bytes, 0);
    assert.equal(storage.samples_bytes, 0);
    assert.equal(storage.total_bytes, 0);
  } finally {
    await fs.rm(root, { recursive: true, force: true });
  }
});
