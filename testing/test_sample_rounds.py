#!/usr/bin/env python3
"""Tests for stable sample IDs and round manifests.

Run: .venv/bin/python testing/test_sample_rounds.py
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess
from toolkit.config_modules import SampleConfig


class FakeJob:
    name = 'my_lora'


class FakeProcess:
    def __init__(self, save_root):
        self.save_root = save_root
        self.job = FakeJob()


class FakeGenConfig:
    def __init__(self, stem, prompt='rendered prompt'):
        self.stem = stem
        self.prompt = prompt
        self.seed = 42
        self.width = 1024
        self.height = 768
        self.negative_prompt = ''
        self.guidance_scale = 4.0
        self.num_inference_steps = 30
        self.sigmas = None
        self.network_multiplier = 1.0
        self.num_frames = 1
        self.fps = 16
        self.duration = None
        self.ctrl_img = None
        self.ctrl_img_1 = None
        self.ctrl_img_2 = None
        self.ctrl_img_3 = None

    def _get_path_no_ext(self, count=0, max_count=0):
        return self.stem.replace('[count]', str(count))


def unique_dir():
    return tempfile.mkdtemp(prefix='aitk_sample_test_')


def write_manifest(process, step, gens, items):
    BaseSDTrainProcess._write_sample_round_manifest(
        process, step, gens, items)


def read_manifests(save_root):
    rounds_dir = os.path.join(save_root, 'samples', '.rounds')
    if not os.path.isdir(rounds_dir):
        return []
    out = []
    for name in sorted(os.listdir(rounds_dir)):
        path = os.path.join(rounds_dir, name)
        with open(path) as f:
            out.append((name, json.load(f)))
    return out


def touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(b'x')


def test_sample_item_parses_id_and_keeps_legacy_prompts():
    config = SampleConfig(samples=[
        {'id': 'smp_7f3a1c2d', 'prompt': 'a'},
        {'prompt': 'b'},
    ])
    assert config.samples[0].id == 'smp_7f3a1c2d'
    assert config.samples[1].id is None
    assert config.prompts == ['a', 'b']

    # an old config still works, and unknown new keys are ignored
    legacy = SampleConfig(prompts=['x', 'y'])
    assert legacy.prompts == ['x', 'y']
    assert len(legacy.samples) == 2

    tolerant = SampleConfig(samples=[{'id': 'smp_aaaaaaaa', 'prompt': 'z'}],
                           legacy_order=['smp_aaaaaaaa'])
    assert tolerant.prompts == ['z']
    print('  PASS test_sample_item_parses_id_and_keeps_legacy_prompts')


def test_manifest_records_prompt_id_and_media_file():
    save_root = unique_dir()
    samples_dir = os.path.join(save_root, 'samples')
    touch(os.path.join(samples_dir, '1700__000000100_0.jpg'))
    # prompt sidecar next to the image must not become the sample file
    touch(os.path.join(samples_dir, '1700__000000100_0.txt'))
    # alpha promotion changes the extension; matching is by stem
    touch(os.path.join(samples_dir, '1700__000000100_1.png'))
    os.makedirs(os.path.join(samples_dir, '.thumbs'), exist_ok=True)

    gens = [
        FakeGenConfig('1700__000000100_[count]', prompt='rendered a'),
        FakeGenConfig('1700__000000100_[count]', prompt='rendered b'),
    ]
    items = [
        {'index': 0, 'id': 'smp_aaaaaaaa', 'prompt': 'raw a'},
        {'index': 1, 'id': 'smp_bbbbbbbb', 'prompt': 'raw b'},
    ]
    write_manifest(FakeProcess(save_root), 100, gens, items)

    manifests = read_manifests(save_root)
    assert len(manifests) == 1, manifests
    name, payload = manifests[0]
    assert not name.endswith('.tmp')
    assert payload['version'] == 1
    assert payload['step'] == 100
    assert payload['job_name'] == 'my_lora'
    assert payload['round_id'] == os.path.splitext(name)[0]
    assert len(payload['samples']) == 2

    first, second = payload['samples']
    assert first['file'] == '1700__000000100_0.jpg'
    assert first['id'] == 'smp_aaaaaaaa'
    assert first['prompt'] == 'raw a'
    assert first['rendered_prompt'] == 'rendered a'
    assert first['seed'] == 42
    assert first['width'] == 1024
    assert second['file'] == '1700__000000100_1.png'
    print('  PASS test_manifest_records_prompt_id_and_media_file')


def test_manifest_records_a_partial_round():
    save_root = unique_dir()
    touch(os.path.join(save_root, 'samples', '1700__000000100_0.jpg'))
    gens = [
        FakeGenConfig('1700__000000100_[count]'),
        FakeGenConfig('1700__000000100_[count]'),
    ]
    items = [
        {'index': 0, 'id': 'smp_aaaaaaaa', 'prompt': 'a'},
        {'index': 1, 'id': 'smp_bbbbbbbb', 'prompt': 'b'},
    ]
    write_manifest(FakeProcess(save_root), 100, gens, items)

    payload = read_manifests(save_root)[0][1]
    assert payload['samples'][0]['file'] == '1700__000000100_0.jpg'
    assert payload['samples'][1]['file'] is None
    print('  PASS test_manifest_records_a_partial_round')


def test_no_manifest_when_nothing_was_written():
    save_root = unique_dir()
    os.makedirs(os.path.join(save_root, 'samples'), exist_ok=True)
    gens = [FakeGenConfig('1700__000000100_[count]')]
    items = [{'index': 0, 'id': 'smp_aaaaaaaa', 'prompt': 'a'}]
    write_manifest(FakeProcess(save_root), 100, gens, items)
    assert read_manifests(save_root) == []
    print('  PASS test_no_manifest_when_nothing_was_written')


def test_two_rounds_at_the_same_step_get_distinct_ids():
    save_root = unique_dir()
    touch(os.path.join(save_root, 'samples', '1700__000000100_0.jpg'))
    gens = [FakeGenConfig('1700__000000100_[count]')]
    items = [{'index': 0, 'id': 'smp_aaaaaaaa', 'prompt': 'a'}]
    write_manifest(FakeProcess(save_root), 100, gens, items)
    write_manifest(FakeProcess(save_root), 100, gens, items)

    manifests = read_manifests(save_root)
    assert len(manifests) == 2
    assert manifests[0][1]['round_id'] != manifests[1][1]['round_id']
    print('  PASS test_two_rounds_at_the_same_step_get_distinct_ids')


def test_readme_maps_final_round_prompts_from_the_manifest():
    from types import SimpleNamespace

    save_root = unique_dir()
    samples_dir = os.path.join(save_root, 'samples')
    os.makedirs(os.path.join(samples_dir, '.rounds'))
    for name in ('1700__000000100_0.jpg', '1700__000000100_1.jpg'):
        touch(os.path.join(samples_dir, name))

    def write_round(name, step, created_at, prompts):
        payload = {
            'version': 1,
            'round_id': name,
            'step': step,
            'created_at': created_at,
            'samples': [
                {'file': f'1700__000000{step}_{i}.jpg',
                 'index': i, 'prompt': prompt}
                for i, prompt in enumerate(prompts)
            ],
        }
        with open(os.path.join(samples_dir, '.rounds', f'{name}.json'), 'w') as f:
            json.dump(payload, f)

    # an older final-step round and a newer one: the newest wins
    write_round('old', 100, '2026-01-01T00:00:00Z', ['old A', 'old B'])
    write_round('new', 100, '2026-01-02T00:00:00Z', ['new A', 'new B'])
    # a different step must be ignored even when it is newer
    write_round('other', 200, '2026-01-03T00:00:00Z', ['other A'])

    process = FakeProcess(save_root)
    process.train_config = SimpleNamespace(steps=100)
    prompts = BaseSDTrainProcess._read_final_sample_prompts(process, samples_dir)
    assert prompts == {
        '1700__000000100_0.jpg': 'new A',
        '1700__000000100_1.jpg': 'new B',
    }, prompts
    print('  PASS test_readme_maps_final_round_prompts_from_the_manifest')


def main():
    tests = [
        test_sample_item_parses_id_and_keeps_legacy_prompts,
        test_manifest_records_prompt_id_and_media_file,
        test_manifest_records_a_partial_round,
        test_no_manifest_when_nothing_was_written,
        test_two_rounds_at_the_same_step_get_distinct_ids,
        test_readme_maps_final_round_prompts_from_the_manifest,
    ]
    for test in tests:
        test()
    print(f'\nAll {len(tests)} sample round tests passed.')


if __name__ == '__main__':
    main()
