from typing import Optional

import torch


# Tag written alongside a saved optimizer state so a resume can tell which optimizer
# produced it. Bump only if the payload layout changes.
OPTIMIZER_STATE_FORMAT = "aitk-optimizer-state-v1"


def get_optimizer(
        params,
        optimizer_type='adam',
        learning_rate=1e-6,
        optimizer_params=None
):
    if optimizer_params is None:
        optimizer_params = {}
    lower_type = optimizer_type.lower()
    if lower_type.startswith("dadaptation"):
        # dadaptation optimizer does not use standard learning rate. 1 is the default value
        import dadaptation
        print("Using DAdaptAdam optimizer")
        use_lr = learning_rate
        if use_lr < 0.1:
            # dadaptation uses different lr that is values of 0.1 to 1.0. default to 1.0
            use_lr = 1.0
        if lower_type.endswith('lion'):
            optimizer = dadaptation.DAdaptLion(params, eps=1e-6, lr=use_lr, **optimizer_params)
        elif lower_type.endswith('adam'):
            optimizer = dadaptation.DAdaptLion(params, eps=1e-6, lr=use_lr, **optimizer_params)
        elif lower_type == 'dadaptation':
            # backwards compatibility
            optimizer = dadaptation.DAdaptAdam(params, eps=1e-6, lr=use_lr, **optimizer_params)
            # warn user that dadaptation is deprecated
            print("WARNING: Dadaptation optimizer type has been changed to DadaptationAdam. Please update your config.")
    elif lower_type.startswith("prodigy8bit"):
        from toolkit.optimizers.prodigy_8bit import Prodigy8bit
        print("Using Prodigy optimizer")
        use_lr = learning_rate
        if use_lr < 0.1:
            # dadaptation uses different lr that is values of 0.1 to 1.0. default to 1.0
            use_lr = 1.0

        print(f"Using lr {use_lr}")
        # let net be the neural network you want to train
        # you can choose weight decay value based on your problem, 0 by default
        optimizer = Prodigy8bit(params, lr=use_lr, eps=1e-6, **optimizer_params)
    elif lower_type.startswith("prodigy"):
        from prodigyopt import Prodigy

        print("Using Prodigy optimizer")
        use_lr = learning_rate
        if use_lr < 0.1:
            # dadaptation uses different lr that is values of 0.1 to 1.0. default to 1.0
            use_lr = 1.0

        print(f"Using lr {use_lr}")
        # let net be the neural network you want to train
        # you can choose weight decay value based on your problem, 0 by default
        optimizer = Prodigy(params, lr=use_lr, eps=1e-6, **optimizer_params)
    elif lower_type == "adam8":
        from toolkit.optimizers.adam8bit import Adam8bit

        optimizer = Adam8bit(params, lr=learning_rate, eps=1e-6, **optimizer_params)
    elif lower_type == "adamw8":
        from toolkit.optimizers.adam8bit import Adam8bit

        optimizer = Adam8bit(params, lr=learning_rate, eps=1e-6, decouple=True, **optimizer_params)
    elif lower_type.endswith("8bit"):
        import bitsandbytes

        if lower_type == "adam8bit":
            return bitsandbytes.optim.Adam8bit(params, lr=learning_rate, eps=1e-6, **optimizer_params)
        if lower_type == "ademamix8bit":
            return bitsandbytes.optim.AdEMAMix8bit(params, lr=learning_rate, eps=1e-6, **optimizer_params)
        elif lower_type == "adamw8bit":
            return bitsandbytes.optim.AdamW8bit(params, lr=learning_rate, eps=1e-6, **optimizer_params)
        elif lower_type == "lion8bit":
            return bitsandbytes.optim.Lion8bit(params, lr=learning_rate, **optimizer_params)
        else:
            raise ValueError(f'Unknown optimizer type {optimizer_type}')
    elif lower_type == 'adam':
        optimizer = torch.optim.Adam(params, lr=float(learning_rate), eps=1e-6, **optimizer_params)
    elif lower_type == 'adamw':
        optimizer = torch.optim.AdamW(params, lr=float(learning_rate), eps=1e-6, **optimizer_params)
    elif lower_type == 'lion':
        try:
            from lion_pytorch import Lion
            return Lion(params, lr=learning_rate, **optimizer_params)
        except ImportError:
            raise ImportError("Please install lion_pytorch to use Lion optimizer -> pip install lion-pytorch")
    elif lower_type == 'adagrad':
        optimizer = torch.optim.Adagrad(params, lr=float(learning_rate), **optimizer_params)
    elif lower_type == 'adafactor':
        from toolkit.optimizers.adafactor import Adafactor
        if 'relative_step' not in optimizer_params:
            optimizer_params['relative_step'] = False
        if 'scale_parameter' not in optimizer_params:
            optimizer_params['scale_parameter'] = False
        if 'warmup_init' not in optimizer_params:
            optimizer_params['warmup_init'] = False
        optimizer = Adafactor(params, lr=float(learning_rate), **optimizer_params)
    elif lower_type == 'automagic':
        from toolkit.optimizers.automagic import Automagic
        optimizer = Automagic(params, lr=float(learning_rate), **optimizer_params)
    elif lower_type == 'automagic2':
        from toolkit.optimizers.automagic2 import Automagic2
        optimizer = Automagic2(params, lr=float(learning_rate), **optimizer_params)
    elif lower_type == 'automagic3':
        from toolkit.optimizers.automagic3 import Automagic3
        optimizer = Automagic3(params, lr=float(learning_rate), **optimizer_params)
    elif lower_type == 'automagic4':
        from toolkit.optimizers.automagic4 import Automagic4
        optimizer = Automagic4(params, lr=float(learning_rate), **optimizer_params)
    elif lower_type == 'automagicexperiment':
        from toolkit.optimizers.automagicEXPERIMENT import AutomagicEXPERIMENT
        optimizer = AutomagicEXPERIMENT(params, lr=float(learning_rate), **optimizer_params)
    elif lower_type == 'adamconvrot':
        from toolkit.optimizers.adamconvrot import AdamConvRot
        if 'eps' not in optimizer_params:
            optimizer_params['eps'] = 1e-6
        optimizer = AdamConvRot(params, lr=float(learning_rate), **optimizer_params)
    else:
        raise ValueError(f'Unknown optimizer type {optimizer_type}')
    return optimizer


def unwrap_optimizer(optimizer):
    """Return the real optimizer underneath framework wrappers.

    ``accelerate.utils.unwrap_model`` only understands model wrappers, so the object held on
    the process can still be an ``AcceleratedOptimizer`` after ``accelerator.prepare``. Peel
    those wrappers (anything exposing an inner ``torch.optim.Optimizer`` as ``.optimizer``)
    so state files record the class that actually owns the moments.
    """
    seen = set()
    while id(optimizer) not in seen:
        seen.add(id(optimizer))
        inner = getattr(optimizer, "optimizer", None)
        if not isinstance(inner, torch.optim.Optimizer):
            break
        optimizer = inner
    return optimizer


def optimizer_class_name(optimizer) -> str:
    cls = type(unwrap_optimizer(optimizer))
    return f"{cls.__module__}.{cls.__qualname__}"


def package_optimizer_state(optimizer) -> dict:
    """Wrap an optimizer state dict with the optimizer that produced it.

    ``torch.optim.Optimizer.load_state_dict`` copies parameter state keys verbatim, so loading
    a torch AdamW file (``exp_avg``/``exp_avg_sq``) into bitsandbytes AdamW8bit (``state1``/
    ``state2``) "succeeds" and then raises ``KeyError: 'state1'`` on the first step. Recording
    the producer lets the loader refuse the mismatch up front.
    """
    real = unwrap_optimizer(optimizer)
    return {
        "format": OPTIMIZER_STATE_FORMAT,
        "optimizer": optimizer_class_name(real),
        "state": real.state_dict(),
    }


def unpack_optimizer_state(state_dict: dict) -> dict:
    """Return the bare optimizer state dict from a packaged (or legacy, untagged) file."""
    if isinstance(state_dict, dict) and state_dict.get("format") == OPTIMIZER_STATE_FORMAT:
        return state_dict["state"]
    return state_dict


def _first_param_state_keys(state_dict: dict) -> set:
    state = state_dict.get("state") if isinstance(state_dict, dict) else None
    if not isinstance(state, dict):
        return set()
    for value in state.values():
        if isinstance(value, dict) and value:
            return set(value.keys())
    return set()


def _is_bitsandbytes(optimizer) -> bool:
    module = type(unwrap_optimizer(optimizer)).__module__ or ""
    return module.split(".")[0] == "bitsandbytes"


def optimizer_state_mismatch_reason(state_dict, optimizer) -> Optional[str]:
    """Why ``state_dict`` cannot be loaded into ``optimizer``, or None when it can.

    Files written by this version carry the producing class, so switching optimizer type is
    always caught. Files written before the tag existed are checked by state-key family:
    bitsandbytes stores ``state1``/``state2`` while the other shipped optimizers use different
    names (``exp_avg``, ``momentum_buffer``, ...), so a bitsandbytes/torch mix is still refused.
    Other legacy mismatches load as before.
    """
    if not isinstance(state_dict, dict):
        return "the file is not an optimizer state dict"

    if state_dict.get("format") == OPTIMIZER_STATE_FORMAT:
        saved = state_dict.get("optimizer")
        current = optimizer_class_name(optimizer)
        if saved != current:
            return f"it was saved by {saved}, but this run uses {current}"
        return None

    keys = _first_param_state_keys(state_dict)
    if not keys:
        return None
    saved_8bit = "state1" in keys or "state2" in keys
    current_8bit = _is_bitsandbytes(optimizer)
    if saved_8bit and not current_8bit:
        return (
            f"it holds bitsandbytes state ({', '.join(sorted(keys))}), but this run uses "
            f"{optimizer_class_name(optimizer)}"
        )
    if current_8bit and not saved_8bit:
        return (
            f"it holds torch-style state ({', '.join(sorted(keys))}), but this run uses "
            f"{optimizer_class_name(optimizer)}"
        )
    return None
