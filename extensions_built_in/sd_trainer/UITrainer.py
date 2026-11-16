"""Compatibility shim for the retired ``ui_trainer`` process type.

Older saved jobs (and old configs imported from disk) name their process
``ui_trainer``. That class used to carry its own copy of the SQLite plumbing,
which drifted behind ``diffusion_trainer``: it never learned the ``save_now``
and ``sample_now`` job flags, so "Save / Sample Next Step" silently did nothing
for those jobs.

``DiffusionTrainer`` is a strict superset of the old behaviour (same config,
same hooks, plus the current job-flag handling), so the legacy name is now an
alias for it.
"""

from extensions_built_in.sd_trainer.DiffusionTrainer import DiffusionTrainer


class UITrainer(DiffusionTrainer):
    pass
