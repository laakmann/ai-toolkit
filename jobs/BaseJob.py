import importlib
import os
from collections import OrderedDict
from typing import List

from jobs.process import BaseProcess


# Process types that predate the UI job-flag plumbing. UI-launched jobs using
# them must run through DiffusionTrainer (a strict superset) or the gear-menu
# actions silently do nothing. The launcher rewrites these too; doing it here
# keeps old configs working even when the launcher's compiled copy is stale.
LEGACY_UI_PROCESS_TYPES = {
    'ui_trainer': 'diffusion_trainer',
    'sd_trainer': 'diffusion_trainer',
}


def normalize_ui_process_type(process_type: str, is_ui_job: bool) -> str:
    """Map a legacy process type to diffusion_trainer for UI-launched jobs.

    CLI runs are left alone: `sd_trainer` is still a useful process there, and
    without AITK_JOB_ID the UI plumbing is inert anyway.
    """
    if is_ui_job:
        return LEGACY_UI_PROCESS_TYPES.get(process_type, process_type)
    return process_type


class BaseJob:

    def __init__(self, config: OrderedDict):
        if not config:
            raise ValueError('config is required')
        self.process: List[BaseProcess]

        self.config = config['config']
        self.raw_config = config
        self.job = config['job']
        self.name = self.get_conf('name', required=True)
        if 'meta' in config:
            self.meta = config['meta']
        else:
            self.meta = OrderedDict()

    def get_conf(self, key, default=None, required=False):
        if key in self.config:
            return self.config[key]
        elif required:
            raise ValueError(f'config file error. Missing "config.{key}" key')
        else:
            return default

    def run(self):
        print("")
        print(f"#############################################")
        print(f"# Running job: {self.name}")
        print(f"#############################################")
        print("")
        # implement in child class
        # be sure to call super().run() first
        pass

    def load_processes(self, process_dict: dict):
        # only call if you have processes in this job type
        if 'process' not in self.config:
            raise ValueError('config file is invalid. Missing "config.process" key')
        if len(self.config['process']) == 0:
            raise ValueError('config file is invalid. "config.process" must be a list of processes')

        module = importlib.import_module('jobs.process')

        # add the processes
        self.process = []
        is_ui_job = bool(os.environ.get('AITK_JOB_ID', '').strip())
        for i, process in enumerate(self.config['process']):
            if 'type' not in process:
                raise ValueError(f'config file is invalid. Missing "config.process[{i}].type" key')

            raw_type = process['type']
            process_type = normalize_ui_process_type(raw_type, is_ui_job)
            if process_type != raw_type:
                print(
                    f"[config] legacy process type '{raw_type}' is running as "
                    f"'{process_type}' so UI job flags work"
                )
                # keep the effective type visible to the process and run history
                process['type'] = process_type

            # check if dict key is process type
            if process_type in process_dict:
                if isinstance(process_dict[process_type], str):
                    ProcessClass = getattr(module, process_dict[process_type])
                else:
                    # it is the class
                    ProcessClass = process_dict[process_type]
                self.process.append(ProcessClass(i, self, process))
            else:
                raise ValueError(f'config file is invalid. Unknown process type: {raw_type}')

    def cleanup(self):
        # if you implement this in child clas,
        # be sure to call super().cleanup() LAST
        del self
