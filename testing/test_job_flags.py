#!/usr/bin/env python3
"""Tests for the UI job flags used by "Save / Sample Next Step".

Run: .venv/bin/python testing/test_job_flags.py

The flag plumbing is what makes the job gear menu work: the UI writes
`save_now` / `sample_now` to the job row and the trainer reads them at the end
of a step. These tests cover the read path, the missing-column repair for old
databases, and the forced-sample branch itself.
"""
import os
import json
import sqlite3
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from extensions_built_in.sd_trainer.DiffusionTrainer import DiffusionTrainer
from extensions_built_in.sd_trainer.UITrainer import UITrainer
from jobs.BaseJob import normalize_ui_process_type
from toolkit.config_modules import SampleConfig

import asyncio
import concurrent.futures

JOB_ID = 'job-1'


def make_db(columns=('stop', 'save_now', 'sample_now')):
    tmp = tempfile.NamedTemporaryFile(suffix='.db', delete=False)
    tmp.close()
    conn = sqlite3.connect(tmp.name)
    conn.execute('CREATE TABLE Job (id TEXT PRIMARY KEY)')
    for column in columns:
        conn.execute(f'ALTER TABLE Job ADD COLUMN {column} BOOLEAN NOT NULL DEFAULT 0')
    conn.execute('INSERT INTO Job (id) VALUES (?)', (JOB_ID,))
    conn.commit()
    conn.close()
    return tmp.name


def set_flag(db_path, column, value):
    conn = sqlite3.connect(db_path)
    conn.execute(f'UPDATE Job SET {column} = ? WHERE id = ?', (1 if value else 0, JOB_ID))
    conn.commit()
    conn.close()


def get_flag(db_path, column):
    conn = sqlite3.connect(db_path)
    row = conn.execute(f'SELECT {column} FROM Job WHERE id = ?', (JOB_ID,)).fetchone()
    conn.close()
    return None if row is None else row[0]


def make_status_db(status='running', stop=0, with_stop_column=True):
    """A Job table with the columns status writes touch."""
    tmp = tempfile.NamedTemporaryFile(suffix='.db', delete=False)
    tmp.close()
    conn = sqlite3.connect(tmp.name)
    columns = 'id TEXT PRIMARY KEY, status TEXT, info TEXT'
    if with_stop_column:
        columns += ', stop BOOLEAN NOT NULL DEFAULT 0'
    conn.execute(f'CREATE TABLE Job ({columns})')
    if with_stop_column:
        conn.execute(
            'INSERT INTO Job (id, status, stop) VALUES (?, ?, ?)',
            (JOB_ID, status, 1 if stop else 0),
        )
    else:
        conn.execute('INSERT INTO Job (id, status) VALUES (?, ?)', (JOB_ID, status))
    conn.commit()
    conn.close()
    return tmp.name


def get_job_row(db_path):
    conn = sqlite3.connect(db_path)
    row = conn.execute('SELECT status, info FROM Job WHERE id = ?', (JOB_ID,)).fetchone()
    conn.close()
    return row


def run_status_update(trainer, status, info=None):
    """Drive the async status write the way the trainer does."""
    trainer.accelerator = SimpleNamespace(is_main_process=True)
    trainer.thread_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        asyncio.run(trainer._update_status(status, info))
    finally:
        trainer.thread_pool.shutdown(wait=True)


def columns(db_path):
    conn = sqlite3.connect(db_path)
    names = [row[1] for row in conn.execute('PRAGMA table_info(Job)')]
    conn.close()
    return names


def make_trainer(db_path):
    """Build a trainer without running the heavy __init__ (no model, no autocast)."""
    trainer = object.__new__(DiffusionTrainer)
    trainer.sqlite_db_path = db_path
    trainer.job_id = JOB_ID
    trainer.is_ui_trainer = True
    trainer._missing_db_columns = set()
    return trainer


def make_trainer_for_saving(db_path):
    trainer = make_trainer(db_path)
    trainer.accelerator = SimpleNamespace(is_main_process=True)
    trainer.step_num = 12
    trainer.progress_bar = None
    trainer.optimizer = SimpleNamespace(zero_grad=lambda: None)
    trainer.ensure_params_requires_grad = lambda: None
    trainer.saved_steps = []
    trainer.save = lambda step: trainer.saved_steps.append(step)

    def update_db_key(key, value):
        set_flag(db_path, key, value)

    trainer.update_db_key = update_db_key
    return trainer


def make_trainer_for_sampling(db_path, prompts=None):
    trainer = make_trainer(db_path)
    trainer.accelerator = SimpleNamespace(is_main_process=True)
    trainer.step_num = 7
    trainer.progress_bar = None
    trainer.train_config = SimpleNamespace(free_u=False, unload_text_encoder=False)
    trainer.optimizer = SimpleNamespace(zero_grad=lambda: None)
    trainer.ensure_params_requires_grad = lambda: None
    trainer.sd = SimpleNamespace(pipeline=SimpleNamespace(disable_freeu=lambda: None))
    trainer.sample_config = SimpleNamespace(prompts=[] if prompts is None else prompts)
    trainer.sampled_steps = []
    trainer.sample = lambda step: trainer.sampled_steps.append(step)

    def update_db_key(key, value):
        set_flag(db_path, key, value)

    trainer.update_db_key = update_db_key
    return trainer


def test_reads_sample_flag():
    db_path = make_db()
    trainer = make_trainer(db_path)
    assert trainer.should_sample() is False
    set_flag(db_path, 'sample_now', True)
    assert trainer.should_sample() is True
    set_flag(db_path, 'sample_now', False)
    assert trainer.should_sample() is False
    os.unlink(db_path)
    print('  PASS test_reads_sample_flag')


def test_reads_save_flag():
    db_path = make_db()
    trainer = make_trainer(db_path)
    assert trainer.should_save() is False
    set_flag(db_path, 'save_now', True)
    assert trainer.should_save() is True
    os.unlink(db_path)
    print('  PASS test_reads_save_flag')


def test_missing_flag_column_is_added():
    db_path = make_db(columns=('stop', 'save_now'))
    trainer = make_trainer(db_path)
    assert 'sample_now' not in columns(db_path)
    assert trainer.should_sample() is False
    assert 'sample_now' in columns(db_path), 'missing flag column should be added in place'
    set_flag(db_path, 'sample_now', True)
    assert trainer.should_sample() is True
    os.unlink(db_path)
    print('  PASS test_missing_flag_column_is_added')


def test_unknown_row_returns_false():
    db_path = make_db()
    trainer = make_trainer(db_path)
    trainer.job_id = 'does-not-exist'
    assert trainer.should_sample() is False
    os.unlink(db_path)
    print('  PASS test_unknown_row_returns_false')


def test_forced_sample_runs_and_clears_flag():
    db_path = make_db()
    trainer = make_trainer_for_sampling(db_path, prompts=['a prompt'])
    set_flag(db_path, 'sample_now', True)
    trainer.maybe_sample()
    assert trainer.sampled_steps == [7], trainer.sampled_steps
    assert get_flag(db_path, 'sample_now') == 0, 'flag should be cleared after the sample'
    os.unlink(db_path)
    print('  PASS test_forced_sample_runs_and_clears_flag')


def test_forced_sample_without_prompts_clears_flag():
    db_path = make_db()
    trainer = make_trainer_for_sampling(db_path, prompts=[])
    set_flag(db_path, 'sample_now', True)
    trainer.maybe_sample()
    assert trainer.sampled_steps == [], 'nothing to sample without prompts'
    assert get_flag(db_path, 'sample_now') == 0
    os.unlink(db_path)
    print('  PASS test_forced_sample_without_prompts_clears_flag')


def test_forced_sample_ignored_without_ui_job():
    db_path = make_db()
    trainer = make_trainer_for_sampling(db_path, prompts=['a prompt'])
    trainer.is_ui_trainer = False
    set_flag(db_path, 'sample_now', True)
    trainer.maybe_sample()
    assert trainer.sampled_steps == []
    assert get_flag(db_path, 'sample_now') == 1, 'flag is left for the UI trainer'
    os.unlink(db_path)
    print('  PASS test_forced_sample_ignored_without_ui_job')


def test_forced_save_runs_and_clears_flag():
    db_path = make_db()
    trainer = make_trainer_for_saving(db_path)
    set_flag(db_path, 'save_now', True)
    trainer.maybe_save()
    assert trainer.saved_steps == [12], trainer.saved_steps
    assert get_flag(db_path, 'save_now') == 0, 'flag should be cleared after the save'
    os.unlink(db_path)
    print('  PASS test_forced_save_runs_and_clears_flag')


def test_failed_save_keeps_the_request():
    db_path = make_db()
    trainer = make_trainer_for_saving(db_path)
    set_flag(db_path, 'save_now', True)

    def boom(step):
        raise RuntimeError('disk full')

    trainer.save = boom
    try:
        trainer.maybe_save()
        raise AssertionError('save failure should propagate')
    except RuntimeError:
        pass
    assert get_flag(db_path, 'save_now') == 1, 'a failed save must not consume the request'
    os.unlink(db_path)
    print('  PASS test_failed_save_keeps_the_request')


def test_running_status_write_is_blocked_after_stop():
    # A stop request must win the race with the trainer's fire-and-forget
    # "Training" writes, or the row is left running with no process behind it
    # (the UI stop route says stopped, a queued running write lands later).
    db_path = make_status_db(status='stopped', stop=1)
    trainer = make_trainer(db_path)
    run_status_update(trainer, 'running', 'Training')
    assert get_job_row(db_path)[0] == 'stopped', 'a stopped job must not be marked running again'

    # ...and a real resume (start route clears the flag) still works.
    set_flag(db_path, 'stop', False)
    run_status_update(trainer, 'running', 'Training')
    assert get_job_row(db_path)[0] == 'running'
    os.unlink(db_path)
    print('  PASS test_running_status_write_is_blocked_after_stop')


def test_terminal_status_write_survives_stop_flag():
    # The guard only covers 'running' (and friends); the job has to be able to
    # write its own ending while stop is still set.
    db_path = make_status_db(status='running', stop=1)
    trainer = make_trainer(db_path)
    run_status_update(trainer, 'stopped', 'Job stopped')
    status, info = get_job_row(db_path)
    assert status == 'stopped', status
    assert info == 'Job stopped', info
    os.unlink(db_path)
    print('  PASS test_terminal_status_write_survives_stop_flag')


def test_running_status_write_survives_a_missing_stop_column():
    # An old database without Job.stop cannot enforce the guard; the write has
    # to land anyway instead of losing the status update.
    db_path = make_status_db(status='stopped', with_stop_column=False)
    trainer = make_trainer(db_path)
    run_status_update(trainer, 'running', 'Training')
    assert get_job_row(db_path)[0] == 'running'
    assert 'stop' in trainer._missing_db_columns
    os.unlink(db_path)
    print('  PASS test_running_status_write_survives_a_missing_stop_column')


def test_end_step_hook_calls_flag_hooks():
    trainer = object.__new__(DiffusionTrainer)
    trainer.is_ui_trainer = True
    calls = []
    trainer.update_step = lambda: calls.append('step')
    trainer.maybe_stop = lambda: calls.append('stop')
    trainer.maybe_reload_sample_config = lambda: calls.append('reload')
    trainer.maybe_save = lambda: calls.append('save')
    trainer.maybe_sample = lambda: calls.append('sample')
    DiffusionTrainer.end_step_hook(trainer)
    assert calls == ['step', 'stop', 'reload', 'save', 'sample'], calls
    print('  PASS test_end_step_hook_calls_flag_hooks')


def make_reload_db(job_config):
    """A Job table with just the column the prompt reload reads."""
    tmp = tempfile.NamedTemporaryFile(suffix='.db', delete=False)
    tmp.close()
    conn = sqlite3.connect(tmp.name)
    conn.execute('CREATE TABLE Job (id TEXT PRIMARY KEY, job_config TEXT)')
    conn.execute(
        'INSERT INTO Job (id, job_config) VALUES (?, ?)',
        (JOB_ID, None if job_config is None else json.dumps(job_config)),
    )
    conn.commit()
    conn.close()
    return tmp.name


def make_reload_trainer(db_path, save_root, prompts=('old',)):
    trainer = object.__new__(DiffusionTrainer)
    trainer.is_ui_trainer = True
    trainer.job_id = JOB_ID
    trainer.sqlite_db_path = db_path
    trainer.save_root = save_root
    trainer.sample_config = SampleConfig(samples=[{'prompt': p} for p in prompts])
    trainer.has_first_sample_requested = False
    trainer.first_sample_config = trainer.sample_config
    trainer._missing_db_columns = set()
    trainer.sd = SimpleNamespace(sample_prompts_cache=None)
    return trainer


def write_reload_flag(save_root):
    flag_path = os.path.join(save_root, '.sample_config_reload')
    with open(flag_path, 'w') as f:
        f.write('requested')
    return flag_path


def test_reload_flag_applies_new_sample_config():
    config = {
        'config': {
            'process': [
                {
                    'sample': {
                        'sampler': 'flowmatch',
                        'samples': [
                            {'id': 'smp_aaaaaaaa', 'prompt': 'new prompt'},
                            {'id': 'smp_bbbbbbbb', 'prompt': 'second prompt'},
                        ],
                    }
                }
            ]
        }
    }
    db_path = make_reload_db(config)
    save_root = tempfile.mkdtemp()
    flag_path = write_reload_flag(save_root)
    trainer = make_reload_trainer(db_path, save_root)

    trainer.maybe_reload_sample_config()

    assert trainer.sample_config.prompts == ['new prompt', 'second prompt']
    assert trainer.sample_config.samples[0].id == 'smp_aaaaaaaa'
    assert trainer.first_sample_config is trainer.sample_config
    assert not os.path.exists(flag_path), 'flag should be cleared after a successful reload'
    os.unlink(db_path)
    print('  PASS test_reload_flag_applies_new_sample_config')


def test_reload_flag_survives_a_failed_read():
    # no job_config column: the read raises, so the request must not be consumed
    tmp = tempfile.NamedTemporaryFile(suffix='.db', delete=False)
    tmp.close()
    conn = sqlite3.connect(tmp.name)
    conn.execute('CREATE TABLE Job (id TEXT PRIMARY KEY)')
    conn.execute('INSERT INTO Job (id) VALUES (?)', (JOB_ID,))
    conn.commit()
    conn.close()

    save_root = tempfile.mkdtemp()
    flag_path = write_reload_flag(save_root)
    trainer = make_reload_trainer(tmp.name, save_root)

    trainer.maybe_reload_sample_config()

    assert trainer.sample_config.prompts == ['old']
    assert os.path.exists(flag_path), 'a failed reload must keep the flag for a retry'
    os.unlink(tmp.name)
    print('  PASS test_reload_flag_survives_a_failed_read')


def test_reload_flag_ignored_without_ui_job():
    save_root = tempfile.mkdtemp()
    flag_path = write_reload_flag(save_root)
    trainer = object.__new__(DiffusionTrainer)
    trainer.is_ui_trainer = False
    trainer.save_root = save_root

    trainer.maybe_reload_sample_config()

    assert os.path.exists(flag_path), 'a CLI run must not consume the UI flag'
    print('  PASS test_reload_flag_ignored_without_ui_job')


def test_ui_legacy_process_types_are_normalized():
    for legacy in ('ui_trainer', 'sd_trainer'):
        assert normalize_ui_process_type(legacy, True) == 'diffusion_trainer'
    assert normalize_ui_process_type('diffusion_trainer', True) == 'diffusion_trainer'
    print('  PASS test_ui_legacy_process_types_are_normalized')


def test_cli_process_types_are_left_alone():
    # A CLI run has no AITK_JOB_ID, so the UI plumbing is inert; keep its type.
    for process_type in ('ui_trainer', 'sd_trainer', 'diffusion_trainer'):
        assert normalize_ui_process_type(process_type, False) == process_type
    print('  PASS test_cli_process_types_are_left_alone')


def test_legacy_ui_trainer_inherits_flag_support():
    assert issubclass(UITrainer, DiffusionTrainer)
    for method in ('should_sample', 'maybe_sample', 'should_save', 'maybe_save'):
        assert hasattr(UITrainer, method), f'UITrainer should inherit {method}'
    print('  PASS test_legacy_ui_trainer_inherits_flag_support')


def main():
    tests = [
        test_reads_sample_flag,
        test_reads_save_flag,
        test_missing_flag_column_is_added,
        test_unknown_row_returns_false,
        test_forced_sample_runs_and_clears_flag,
        test_forced_sample_without_prompts_clears_flag,
        test_forced_sample_ignored_without_ui_job,
        test_forced_save_runs_and_clears_flag,
        test_failed_save_keeps_the_request,
        test_running_status_write_is_blocked_after_stop,
        test_terminal_status_write_survives_stop_flag,
        test_running_status_write_survives_a_missing_stop_column,
        test_end_step_hook_calls_flag_hooks,
        test_reload_flag_applies_new_sample_config,
        test_reload_flag_survives_a_failed_read,
        test_reload_flag_ignored_without_ui_job,
        test_ui_legacy_process_types_are_normalized,
        test_cli_process_types_are_left_alone,
        test_legacy_ui_trainer_inherits_flag_support,
    ]
    for test in tests:
        test()
    print(f'\nAll {len(tests)} job-flag tests passed.')


if __name__ == '__main__':
    main()
