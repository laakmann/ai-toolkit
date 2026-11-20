#!/usr/bin/env python3
"""Rollback / backwards-compatibility fixture for sample identity.

What a revert must still handle:

* a job config with ``samples[].id`` and ``legacy_order`` (old code ignores both)
* a legacy ``prompts`` array (still the only source older jobs have)
* a stale ``.sample_config_reload`` flag file
* a ``samples/.rounds`` manifest folder that must never be listed as a sample
* no new Prisma column

Run: .venv/bin/python testing/test_rollback_compat.py
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from toolkit.config_modules import SampleConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRISMA_SCHEMA = os.path.join(ROOT, 'ui', 'prisma', 'schema.prisma')


def test_new_config_parses_with_ids_and_legacy_order():
    config = SampleConfig(
        samples=[
            {'id': 'smp_aaaaaaaa', 'prompt': 'first'},
            {'id': 'smp_bbbbbbbb', 'prompt': 'second', 'seed': 7},
        ],
        legacy_order=['smp_bbbbbbbb', 'smp_aaaaaaaa'],
    )
    # old and new code share the same prompt view
    assert config.prompts == ['first', 'second']
    assert [sample.id for sample in config.samples] == ['smp_aaaaaaaa', 'smp_bbbbbbbb']
    assert config.samples[1].seed == 7
    print('  PASS test_new_config_parses_with_ids_and_legacy_order')


def test_legacy_prompts_only_config_still_works():
    config = SampleConfig(prompts=['x', 'y'])
    assert config.prompts == ['x', 'y']
    assert len(config.samples) == 2
    assert all(sample.id is None for sample in config.samples)
    print('  PASS test_legacy_prompts_only_config_still_works')


def test_old_sample_walker_ignores_rounds_and_flags():
    save_root = tempfile.mkdtemp(prefix='aitk_rollback_')
    samples = os.path.join(save_root, 'samples')
    os.makedirs(os.path.join(samples, '.rounds'))
    os.makedirs(os.path.join(samples, '.thumbs'))
    for name in ('1700__000000100_0.jpg', '1700__000000100_1.png'):
        with open(os.path.join(samples, name), 'wb') as f:
            f.write(b'x')
    with open(os.path.join(samples, '.rounds', '1700_100.json'), 'w') as f:
        json.dump({'version': 1, 'step': 100, 'samples': []}, f)
    with open(os.path.join(save_root, '.sample_config_reload'), 'w') as f:
        f.write('stale')

    # the pre-change listing loop: media extensions over a flat folder read
    listed = [
        name for name in os.listdir(samples)
        if os.path.isfile(os.path.join(samples, name))
        and name.lower().endswith(('.jpg', '.jpeg', '.png'))
    ]
    assert sorted(listed) == ['1700__000000100_0.jpg', '1700__000000100_1.png'], listed
    # hidden files/folders are just files on disk to an old build; the flag is inert
    assert os.path.exists(os.path.join(save_root, '.sample_config_reload'))
    print('  PASS test_old_sample_walker_ignores_rounds_and_flags')


def test_no_database_schema_change():
    with open(PRISMA_SCHEMA, encoding='utf-8') as f:
        schema = f.read()
    assert 'sample_config_reload' not in schema
    assert 'legacy_order' not in schema
    assert 'sample_id' not in schema
    print('  PASS test_no_database_schema_change')


def test_manifest_round_trip_is_additive():
    save_root = tempfile.mkdtemp(prefix='aitk_rollback_')
    samples = os.path.join(save_root, 'samples')
    os.makedirs(os.path.join(samples, '.rounds'))
    manifest = {
        'version': 1,
        'round_id': '1700_100',
        'job_name': 'my_lora',
        'step': 100,
        'samples': [
            {'file': '1700__000000100_0.jpg', 'index': 0, 'id': 'smp_aaaaaaaa', 'prompt': 'a'},
        ],
    }
    path = os.path.join(samples, '.rounds', '1700_100.json')
    with open(path, 'w') as f:
        json.dump(manifest, f)
    with open(path) as f:
        loaded = json.load(f)
    assert loaded['samples'][0]['id'] == 'smp_aaaaaaaa'
    assert loaded['step'] == 100
    print('  PASS test_manifest_round_trip_is_additive')


def main():
    tests = [
        test_new_config_parses_with_ids_and_legacy_order,
        test_legacy_prompts_only_config_still_works,
        test_old_sample_walker_ignores_rounds_and_flags,
        test_no_database_schema_change,
        test_manifest_round_trip_is_additive,
    ]
    for test in tests:
        test()
    print(f'\nAll {len(tests)} rollback compatibility tests passed.')


if __name__ == '__main__':
    main()
