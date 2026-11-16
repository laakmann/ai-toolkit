#!/usr/bin/env python3
"""Tests for the UI job flags used by "Save / Sample Next Step".

Run: .venv/bin/python testing/test_job_flags.py

The flag plumbing is what makes the job gear menu work: the UI writes
`save_now` / `sample_now` to the job row and the trainer reads them at the end
of a step. These tests cover the read path, the missing-column repair for old
databases, and the forced-sample branch itself.
"""
import os
import sqlite3
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from extensions_built_in.sd_trainer.DiffusionTrainer import DiffusionTrainer
from extensions_built_in.sd_trainer.UITrainer import UITrainer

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
        test_legacy_ui_trainer_inherits_flag_support,
    ]
    for test in tests:
        test()
    print(f'\nAll {len(tests)} job-flag tests passed.')


if __name__ == '__main__':
    main()
