"""Pre-JAX process runtime configuration helpers.

This module intentionally does not import JAX.  Entry points that need to
select CUDA devices or XLA runtime flags should call these helpers before any
JAX import or package import that may import JAX.
"""

from __future__ import annotations

import os
import warnings
from typing import Any, NamedTuple, Optional, cast

_MULTI_GPU_XLA_FLAGS = (
    "--xla_gpu_enable_latency_hiding_scheduler=true",
    "--xla_gpu_enable_pipelined_all_reduce=true",
    "--xla_gpu_enable_pipelined_all_gather=true",
    "--xla_gpu_enable_while_loop_double_buffering=true",
)


def configure_runtime_env(
    *,
    device: int | None = -1,
    device_list: str | None = None,
    preallocate: bool | str | None = False,
    multi_gpu: bool = False,
) -> None:
    """Configure process environment that must be set before importing JAX.

    Selecting devices sets ``CUDA_DEVICE_ORDER=PCI_BUS_ID`` unless it is already
    set, and warns when it replaces a different ``CUDA_VISIBLE_DEVICES``.

    Args:
        device: Single CUDA device index, numbered as ``nvidia-smi`` does.
            ``-1`` or ``None`` leaves ``CUDA_VISIBLE_DEVICES`` unchanged unless
            ``device_list`` is set.
        device_list: Comma-separated CUDA device list.  When provided, this
            takes precedence over ``device``.
        preallocate: Default for ``XLA_PYTHON_CLIENT_PREALLOCATE``.  ``None``
            leaves the variable untouched; bools are rendered as lowercase
            strings. Existing environment values are preserved.
        multi_gpu: The run may use several GPUs; adds the multi-GPU XLA flags.
    """
    visible = device_list or (str(device) if device is not None and device != -1 else None)
    if visible:
        previous = os.environ.get("CUDA_VISIBLE_DEVICES")
        if previous is not None and previous != visible:
            warnings.warn(f"CUDA_VISIBLE_DEVICES={previous} is replaced by {visible}", stacklevel=2)
        os.environ["CUDA_VISIBLE_DEVICES"] = visible
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

    if preallocate is not None:
        if isinstance(preallocate, bool):
            preallocate_value = str(preallocate).lower()
        else:
            preallocate_value = preallocate
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", preallocate_value)

    if multi_gpu:
        append_xla_flags(_MULTI_GPU_XLA_FLAGS)


RENAMED_KEYS = {
    "n_gpus": "parallel.gpus",
    "n_gpus_sp": "parallel.gpu_split",
    "n_gpus_vp": "parallel.gpu_split",
    "n_gpus_mu": "parallel.gpu_split",
}


def renamed_key_error(where: str, key: str) -> str:
    """The message for a mesh key that was removed, naming its replacement."""
    if where == "sharding" and key not in RENAMED_KEYS:
        return "the sharding section was renamed to parallel (gpus, gpu_split, node_split)"
    return f"{where}.{key} was removed; use {RENAMED_KEYS.get(key, 'parallel')}"


AXIS_NAMES = ("species", "vpar", "mu")


class ParallelRequest(NamedTuple):
    """The ``parallel`` config section: GPU count (None for all) and optional splits."""

    gpus: Optional[int] = 1
    gpu_split: Optional[tuple[int, int, int]] = None
    node_split: Optional[tuple[str, ...]] = None


def check_old_keys(section: Any, where: str) -> None:
    """Fail on mesh keys that were renamed, naming the new key; ``where`` is the section name."""
    for key in section or {}:
        if key in RENAMED_KEYS:
            raise ValueError(renamed_key_error(where, key))
    if where == "sharding" and section is not None:
        raise ValueError(renamed_key_error(where, ""))


def parse_parallel(section: Any) -> ParallelRequest:
    """Read a ``parallel`` config section (a mapping, or None for no section).

    ``gpus`` defaults to 1; ``gpus: all`` (None here) takes every GPU in the
    allocation. ``gpu_split`` and ``node_split`` default to ``auto`` (None).
    """
    if section is None:
        return ParallelRequest()
    section = dict(section)
    check_old_keys(section, "parallel")
    unknown = set(section) - {"gpus", "gpu_split", "node_split"}
    if unknown:
        raise ValueError(f"unknown parallel key(s) {sorted(unknown)}")
    gpus = section.get("gpus", 1)
    if gpus == "all":
        gpus = None
    elif isinstance(gpus, str) and not gpus.isdigit():
        raise ValueError(f"parallel.gpus is a count or all, not {gpus!r}")
    else:
        gpus = int(gpus)
    if gpus is not None and gpus < 1:
        raise ValueError(f"parallel.gpus must be >= 1, not {gpus}")
    split = section.get("gpu_split", "auto")
    if split in (None, "auto"):
        gpu_split = None
    else:
        split = dict(split)
        bad = set(split) - set(AXIS_NAMES)
        if bad:
            raise ValueError(f"parallel.gpu_split axes are {AXIS_NAMES}, not {sorted(bad)}")
        gpu_split = cast(tuple[int, int, int], tuple(int(split.get(a, 1)) for a in AXIS_NAMES))
    node = section.get("node_split", "auto")
    if node in (None, "auto"):
        node_split = None
    else:
        node_split = tuple(str(a) for a in node)
        bad = [a for a in node_split if a not in AXIS_NAMES]
        if bad:
            raise ValueError(f"parallel.node_split axes are {AXIS_NAMES}, not {bad}")
    return ParallelRequest(gpus, gpu_split, node_split)


def multi_process_launch() -> bool:
    """True when this process is one of several JAX processes (Slurm tasks or a coordinator)."""
    if os.environ.get("JAX_COORDINATOR_ADDRESS"):
        return True
    return int(os.environ.get("SLURM_NTASKS", "1") or 1) > 1 and "SLURM_STEP_ID" in os.environ


def append_xla_flags(flags: tuple[str, ...]) -> None:
    """Append XLA flags to the process environment."""
    joined = " ".join(flags)
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + joined).strip()
