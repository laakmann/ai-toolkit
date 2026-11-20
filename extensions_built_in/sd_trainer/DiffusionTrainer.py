from collections import OrderedDict
import json
import os
import sqlite3
import asyncio
import concurrent.futures
from extensions_built_in.sd_trainer.SDTrainer import SDTrainer
from typing import Literal, Optional
import threading
import time
import signal
from toolkit.basic import flush
from toolkit.config_modules import SampleConfig
from toolkit.print import print_acc

AITK_Status = Literal["running", "stopped", "error", "completed"]


class DiffusionTrainer(SDTrainer):
    def __init__(self, process_id: int, job, config: OrderedDict, **kwargs):
        super(DiffusionTrainer, self).__init__(process_id, job, config, **kwargs)
        self.sqlite_db_path = self.config.get("sqlite_db_path", "./aitk_db.db")
        self.job_id = os.environ.get("AITK_JOB_ID", None)
        self.job_id = self.job_id.strip() if self.job_id is not None else None
        db_exists = os.path.exists(self.sqlite_db_path)
        if db_exists:
            print(f"Using SQLite database at {self.sqlite_db_path}")
        if self.job_id is None:
            print('Job ID: "None"')
        else:
            print(f"Job ID: \"{self.job_id}\"")
        self.is_ui_trainer = db_exists and self.job_id is not None
        # One explicit line so a log can distinguish "worked" from "the
        # trainer is not in UI mode and ignored the request".
        if self.is_ui_trainer:
            print(
                f"[AITK] Job flags: enabled (job {self.job_id}, "
                f"db {os.path.abspath(self.sqlite_db_path)})"
            )
        else:
            reasons = []
            if not db_exists:
                reasons.append(
                    f"database not found at {os.path.abspath(self.sqlite_db_path)}"
                )
            if self.job_id is None:
                reasons.append("AITK_JOB_ID is not set")
            print(
                f"[AITK] Job flags: disabled ({'; '.join(reasons)}); "
                "Save/Sample Next Step will be ignored."
            )
        # Optional Job columns we already found missing in the database. A
        # database created by an older version won't have newer columns until
        # `npm run update_db` migrates it; that must not abort a long run.
        self._missing_db_columns = set()
        
        if self.is_ui_trainer:
            self.is_stopping = False
            # Create a thread pool for database operations
            self.thread_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            # Track all async tasks
            self._async_tasks = []
            # Initialize the status
            self._run_async_operation(self._update_status("running", "Starting"))
            self._stop_watcher_started = False
            if os.name == "nt":
                # On Windows the stop route cannot send us SIGINT from outside
                # (no console to deliver a Ctrl+C to), so watch the stop flag
                # and raise the interrupt from inside. On Linux the route
                # sends a real SIGINT to the pid and this is unnecessary.
                self.start_stop_watcher(interval_sec=2.0)
    
    def start_stop_watcher(self, interval_sec: float = 5.0):
        """
        Start a daemon thread that periodically checks should_stop()
        and terminates the process immediately when triggered.
        """
        if not self.is_ui_trainer:
            return
        if getattr(self, "_stop_watcher_started", False):
            return
        self._stop_watcher_started = True
        t = threading.Thread(
            target=self._stop_watcher_thread, args=(interval_sec,), daemon=True
        )
        t.start()

    def _stop_watcher_thread(self, interval_sec: float):
        while True:
            try:
                if self.should_stop():
                    if self.is_stopping:
                        # maybe_stop() already started the graceful shutdown;
                        # a second interrupt would only break its cleanup.
                        return
                    print("")
                    print("****************************************************")
                    print("    Stop signal received; terminating process.      ")
                    print("****************************************************")
                    # Deliver a real KeyboardInterrupt to the main thread so
                    # on_error runs the normal shutdown (final DB write, last
                    # log). os.kill(pid, SIGINT) must not be used here: on
                    # Windows it is TerminateProcess and kills us instantly.
                    # Leave the thread pool alone -- on_error still needs it.
                    signal.raise_signal(signal.SIGINT)
                    return
                time.sleep(interval_sec)
            except Exception:
                time.sleep(interval_sec)

    def _run_async_operation(self, coro):
        """Helper method to run an async coroutine and track the task."""
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            # No event loop exists, create a new one
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        # Create a task and track it
        if loop.is_running():
            task = asyncio.run_coroutine_threadsafe(coro, loop)
            self._async_tasks.append(asyncio.wrap_future(task))
        else:
            task = loop.create_task(coro)
            self._async_tasks.append(task)
            loop.run_until_complete(task)

    async def _execute_db_operation(self, operation_func):
        """Execute a database operation in a separate thread with retry on lock."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self.thread_pool, lambda: self._retry_db_operation(operation_func)
        )

    def _db_connect(self):
        """Create a new connection for each operation to avoid locking."""
        conn = sqlite3.connect(self.sqlite_db_path, timeout=30.0)
        conn.isolation_level = None  # Enable autocommit mode
        return conn

    def _retry_db_operation(self, operation_func, max_retries=3, base_delay=2.0):
        """Retry a database operation with exponential backoff on lock errors."""
        last_error = None
        for attempt in range(max_retries + 1):
            try:
                return operation_func()
            except sqlite3.OperationalError as e:
                if "database is locked" in str(e):
                    last_error = e
                    if attempt < max_retries:
                        delay = base_delay * (2 ** attempt)  # 2s, 4s, 8s
                        print(f"[AITK] Database locked (attempt {attempt + 1}/{max_retries + 1}), retrying in {delay:.1f}s...")
                        time.sleep(delay)
                    else:
                        print(f"[AITK] Database locked after {max_retries + 1} attempts, giving up.")
                else:
                    raise
        raise last_error

    # Optional Job flag columns and the SQLite type each one needs. These are
    # only used to repair a database volume that predates the current schema
    # (normally `npm run update_db` does this through Prisma).
    _OPTIONAL_JOB_COLUMNS = {
        "return_to_queue": "BOOLEAN NOT NULL DEFAULT 0",
        "save_now": "BOOLEAN NOT NULL DEFAULT 0",
        "sample_now": "BOOLEAN NOT NULL DEFAULT 0",
    }

    def _add_missing_job_column(self, column: str) -> bool:
        """Add one missing optional Job flag column to the database.

        A bind-mounted `aitk_db.db` can be older than the code and the image,
        and Prisma's migration only touches the DB it is pointed at. Rather
        than abort a long training run, add the flag with the same shape
        Prisma uses. The durable fix is still `npm run update_db`.
        """
        ddl = self._OPTIONAL_JOB_COLUMNS.get(column)
        if ddl is None:
            return False
        try:
            with self._db_connect() as conn:
                conn.execute(f"ALTER TABLE Job ADD COLUMN {column} {ddl}")
        except sqlite3.OperationalError as e:
            print(
                f"[AITK] Warning: could not add Job.{column} to "
                f"{os.path.abspath(self.sqlite_db_path)}: {e}"
            )
            return False
        print(
            f"[AITK] Added missing Job.{column} column to "
            f"{os.path.abspath(self.sqlite_db_path)}."
        )
        return True

    def _read_job_flag(self, column: str) -> bool:
        """Read a boolean flag from the Job row for this job.

        Flags are looked up by column name from our own code, never user input.
        If the database predates a column (for example, a DB created before
        `sample_now` was added), the column is added and the run keeps going
        instead of dying. ``npm run update_db`` in ``ui/`` is the durable fix.
        """
        if not self.is_ui_trainer or column in self._missing_db_columns:
            return False

        def _check_flag():
            with self._db_connect() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    f"SELECT {column} FROM Job WHERE id = ?", (self.job_id,))
                row = cursor.fetchone()
                return False if row is None else row[0] == 1

        try:
            return self._retry_db_operation(_check_flag)
        except sqlite3.OperationalError as e:
            if "no such column" not in str(e):
                raise
            if self._add_missing_job_column(column):
                return self._retry_db_operation(_check_flag)
            self._missing_db_columns.add(column)
            print(
                f"[AITK] Warning: Job.{column} is missing from "
                f"{os.path.abspath(self.sqlite_db_path)}; ignoring it for this run."
            )
            print(
                "[AITK]          Run `npm run update_db` in ui/ "
                "(or restart with ./run_linux.sh) to migrate the database."
            )
            return False

    def should_stop(self):
        return self._read_job_flag("stop")

    def should_return_to_queue(self):
        return self._read_job_flag("return_to_queue")

    def maybe_stop(self):
        if not self.is_ui_trainer:
            return
        if self.should_stop():
            self._run_async_operation(
                self._update_status("stopped", "Job stopped"))
            self.is_stopping = True
            raise Exception("Job stopped")
        if self.should_return_to_queue():
            self._run_async_operation(
                self._update_status("queued", "Job queued"))
            self.is_stopping = True
            raise Exception("Job returning to queue")

    def should_save(self):
        return self._read_job_flag("save_now")

    def maybe_save(self):
        if not self.is_ui_trainer:
            return
        if self.should_save():
            if self.progress_bar is not None:
                self.progress_bar.pause()
            try:
                print_acc(f"\nSaving at step {self.step_num}")
                # clear any grads
                self.optimizer.zero_grad()
                self.save(self.step_num)
                self.ensure_params_requires_grad()
                flush()
                # Clear only after the file is on disk. If save() raises, the
                # request survives so a resumed job still honours it.
                self.update_db_key("save_now", 0)
            finally:
                if self.progress_bar is not None:
                    self.progress_bar.unpause()

    def should_sample(self):
        return self._read_job_flag("sample_now")

    def maybe_sample(self):
        if not self.is_ui_trainer:
            return
        if self.should_sample():
            sample_config = getattr(self, "sample_config", None)
            if not getattr(sample_config, "prompts", None):
                # "Sample Next Step" does not go through the scheduled-sampling
                # path, so an empty prompt list would otherwise look like the
                # request was ignored.
                self.update_db_key("sample_now", 0)
                print_acc(
                    "\nSample requested, but this job has no sample prompts. "
                    "Add a prompt under Samples to generate preview images."
                )
                return
            if self.progress_bar is not None:
                self.progress_bar.pause()
            try:
                print_acc(f"\nSampling at step {self.step_num} (requested)")
                # clear any grads
                self.optimizer.zero_grad()
                if self.train_config.free_u:
                    self.sd.pipeline.disable_freeu()
                self.sample(self.step_num)
                if self.train_config.unload_text_encoder:
                    # make sure the text encoder is unloaded
                    self.sd.text_encoder_to('cpu')
                self.ensure_params_requires_grad()
                flush()
                # Clear only after sampling finished, so a failure does not
                # silently consume the request.
                self.update_db_key("sample_now", 0)
            finally:
                if self.progress_bar is not None:
                    self.progress_bar.unpause()

    def _sample_reload_flag_path(self) -> str:
        # save_root is <trainingFolder>/<job.name>, matching the folder the UI writes to
        return os.path.join(self.save_root, '.sample_config_reload')

    def maybe_reload_sample_config(self):
        """Apply prompt edits saved by the UI to the running trainer.

        The UI cannot add a database column just to ask for a reload, so it drops
        a hidden flag file in the job folder instead. The flag is cleared only
        after the new config is in memory: a failed read leaves it in place for
        the next step rather than silently dropping the user's edit.
        """
        if not self.is_ui_trainer:
            return
        flag_path = self._sample_reload_flag_path()
        if not os.path.exists(flag_path):
            return

        try:
            def _read_job_config():
                with self._db_connect() as conn:
                    cursor = conn.cursor()
                    cursor.execute(
                        "SELECT job_config FROM Job WHERE id = ?", (self.job_id,))
                    row = cursor.fetchone()
                    return None if row is None else row[0]

            raw_config = self._retry_db_operation(_read_job_config)
            if not raw_config:
                print_acc(
                    "[AITK] Sample reload requested, but the job config could not "
                    "be read; will retry next step."
                )
                return

            job_config = json.loads(raw_config)
            processes = (job_config.get("config") or {}).get("process") or []
            if not processes or "sample" not in processes[0]:
                raise ValueError("job config has no process[0].sample block")

            new_sample_config = SampleConfig(**processes[0]["sample"])
            self.sample_config = new_sample_config
            if not getattr(self, "has_first_sample_requested", False):
                # they were the same object before the reload; keep them in sync
                self.first_sample_config = new_sample_config

            if getattr(self.sd, "sample_prompts_cache", None) is not None:
                self.cache_sample_prompts()

            os.remove(flag_path)
            print_acc(
                f"[AITK] Sample prompts reloaded from the UI "
                f"({len(new_sample_config.prompts)} prompt(s)); "
                f"applies from the next sampling round."
            )
        except Exception as e:
            print_acc(
                f"[AITK] Failed to reload sample prompts ({e}); will retry next step."
            )

    async def _update_key(self, key, value):
        if not self.accelerator.is_main_process:
            return

        def _do_update():
            with self._db_connect() as conn:
                cursor = conn.cursor()
                cursor.execute("BEGIN IMMEDIATE")
                try:
                    # Convert the value to string if it's not already
                    if isinstance(value, str):
                        value_to_insert = value
                    else:
                        value_to_insert = str(value)

                    # Use parameterized query for both the column name and value
                    update_query = f"UPDATE Job SET {key} = ? WHERE id = ?"
                    cursor.execute(
                        update_query, (value_to_insert, self.job_id))
                finally:
                    cursor.execute("COMMIT")

        await self._execute_db_operation(_do_update)

    def update_step(self):
        """Non-blocking update of the step count."""
        if self.accelerator.is_main_process and self.is_ui_trainer:
            self._run_async_operation(self._update_key("step", self.step_num))

    def update_db_key(self, key, value):
        """Non-blocking update a key in the database."""
        if self.accelerator.is_main_process and self.is_ui_trainer:
            self._run_async_operation(self._update_key(key, value))

    async def _update_status(self, status: AITK_Status, info: Optional[str] = None):
        if not self.accelerator.is_main_process or not self.is_ui_trainer:
            return

        # A stop request has to win every race. These writes are fire-and-forget
        # from the thread pool while the UI stop route writes 'stopped' from its
        # own connection, so nothing orders the two. Without this guard a queued
        # "Training" update can land after the stop and leave the row running
        # with no process behind it -- and killing the container (a deploy)
        # skips on_error's final write, so the row stays that way for good.
        guard_stop = status == "running" and "stop" not in self._missing_db_columns

        def _do_update(guarded: bool):
            where = "id = ? AND stop = 0" if guarded else "id = ?"
            with self._db_connect() as conn:
                cursor = conn.cursor()
                cursor.execute("BEGIN IMMEDIATE")
                try:
                    if info is not None:
                        cursor.execute(
                            f"UPDATE Job SET status = ?, info = ? WHERE {where}",
                            (status, info, self.job_id)
                        )
                    else:
                        cursor.execute(
                            f"UPDATE Job SET status = ? WHERE {where}",
                            (status, self.job_id)
                        )
                finally:
                    cursor.execute("COMMIT")

        def _do_update_with_repair():
            try:
                return _do_update(guard_stop)
            except sqlite3.OperationalError as e:
                # A database that predates the stop column cannot enforce the
                # guard. `npm run update_db` in ui/ is the durable fix; until
                # then write unguarded rather than losing the status update.
                if not guard_stop or "no such column" not in str(e):
                    raise
                self._missing_db_columns.add("stop")
                return _do_update(False)

        await self._execute_db_operation(_do_update_with_repair)

    def update_status(self, status: AITK_Status, info: Optional[str] = None):
        """Non-blocking update of status."""
        if self.accelerator.is_main_process and self.is_ui_trainer:
            self._run_async_operation(self._update_status(status, info))

    async def wait_for_all_async(self):
        """Wait for all tracked async operations to complete."""
        if not self._async_tasks:
            return

        try:
            await asyncio.gather(*self._async_tasks)
        except Exception as e:
            pass
        finally:
            # Clear the task list after completion
            self._async_tasks.clear()

    def on_error(self, e: Exception):
        super(DiffusionTrainer, self).on_error(e)
        if self.is_ui_trainer:
            try:
                if isinstance(e, KeyboardInterrupt):
                    # SIGINT (UI stop button or ctrl+c) is a stop, not an error
                    self.is_stopping = True
                    progress_bar = getattr(self, "progress_bar", None)
                    if progress_bar is not None:
                        # silence the bar so tqdm doesn't repaint it at interpreter exit
                        progress_bar.disable = True
                        progress_bar.close()
                    if self.accelerator.is_main_process:
                        self.update_status("stopped", "Job stopped")
                elif self.accelerator.is_main_process and not self.is_stopping:
                    self.update_status("error", str(e))
                self.update_db_key("step", self.last_save_step)
                asyncio.run(self.wait_for_all_async())
            except Exception as db_err:
                print(f"[AITK] Warning: failed to update DB during error handling: {db_err}")
            finally:
                self.thread_pool.shutdown(wait=True)

    def handle_timing_print_hook(self, timing_dict):
        # pull the rate from the progress bar's EMA so the UI matches it exactly
        rate = None  # iter/sec
        if self.progress_bar is not None:
            rate = self.progress_bar.format_dict.get("rate")
        if rate:
            if rate >= 1:
                self.update_db_key("speed_string", f"{rate:.2f} iter/sec")
            else:
                self.update_db_key("speed_string", f"{1 / rate:.2f} sec/iter")
            return
        # fallback: bar not available yet (no rate until its first refresh)
        if "train_loop" not in timing_dict:
            print("train_loop not found in timing_dict", timing_dict)
            return
        seconds_per_iter = timing_dict["train_loop"]
        # determine iter/sec or sec/iter
        if seconds_per_iter < 1:
            iters_per_sec = 1 / seconds_per_iter
            self.update_db_key("speed_string", f"{iters_per_sec:.2f} iter/sec")
        else:
            self.update_db_key(
                "speed_string", f"{seconds_per_iter:.2f} sec/iter")

    def done_hook(self):
        super(DiffusionTrainer, self).done_hook()
        if self.is_ui_trainer:
            self.update_status("completed", "Training completed")
            # Wait for all async operations to finish before shutting down
            asyncio.run(self.wait_for_all_async())
            self.thread_pool.shutdown(wait=True)

    def end_step_hook(self):
        super(DiffusionTrainer, self).end_step_hook()
        if self.is_ui_trainer:
            self.update_step()
            self.maybe_stop()
            # before save/sample so a sample scheduled for this step's hook
            # already sees the edited prompts
            self.maybe_reload_sample_config()
            self.maybe_save()
            self.maybe_sample()

    def hook_before_model_load(self):
        super().hook_before_model_load()
        if self.is_ui_trainer:
            self.maybe_stop()
            self.update_status("running", "Loading model")

    def before_dataset_load(self):
        super().before_dataset_load()
        if self.is_ui_trainer:
            self.maybe_stop()
            self.update_status("running", "Loading dataset")

    def hook_before_train_loop(self):
        super().hook_before_train_loop()
        if self.is_ui_trainer:
            self.maybe_stop()
            self.update_step()
            self.update_status("running", "Training")
            self.timer.add_after_print_hook(self.handle_timing_print_hook)

    def status_update_hook_func(self, string):
        self.update_status("running", string)

    def hook_after_sd_init_before_load(self):
        super().hook_after_sd_init_before_load()
        if self.is_ui_trainer:
            self.maybe_stop()
            self.sd.add_status_update_hook(self.status_update_hook_func)

    def sample_step_hook(self, img_num, total_imgs):
        super().sample_step_hook(img_num, total_imgs)
        if self.is_ui_trainer:
            self.maybe_stop()
            self.update_status(
                "running", f"Generating images - {img_num + 1}/{total_imgs}")

    def sample(self, step=None, is_first=False):
        self.maybe_stop()
        total_imgs = len(self.sample_config.prompts)
        self.update_status("running", f"Generating images - 0/{total_imgs}")
        super().sample(step, is_first)
        self.maybe_stop()
        self.update_status("running", "Training")

    def save(self, step=None):
        self.maybe_stop()
        self.update_status("running", "Saving model")
        super().save(step)
        self.maybe_stop()
        self.update_status("running", "Training")
