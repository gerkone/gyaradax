"""Pre-JAX process runtime configuration helpers.

This module intentionally does not import JAX.  Entry points that need to
select CUDA devices or XLA runtime flags should call these helpers before any
JAX import or package import that may import JAX.
"""

from __future__ import annotations

import math
import os
import warnings

_MULTI_GPU_XLA_FLAGS = (
    "--xla_gpu_enable_latency_hiding_scheduler=true",
    "--xla_gpu_enable_pipelined_all_reduce=true",
    "--xla_gpu_enable_pipelined_all_gather=true",
    "--xla_gpu_enable_while_loop_double_buffering=true",
)


def launched_processes() -> int:
    """Tasks of the Slurm step, or ``JAX_NUM_PROCESSES`` when a coordinator is set."""
    if os.environ.get("JAX_COORDINATOR_ADDRESS"):
        return int(os.environ.get("JAX_NUM_PROCESSES") or 1)
    if "SLURM_STEP_ID" in os.environ:
        return int(os.environ.get("SLURM_STEP_NUM_TASKS") or os.environ.get("SLURM_NTASKS") or 1)
    return 1


def split_nodes(mesh: tuple[int, int, int], n_nodes: int) -> tuple[int, int, int]:
    """Nodes along each mesh axis (species, vpar, mu).

    Species are split across nodes first, then mu. The vpar axis stays inside a
    node, so its halo exchange never crosses the network.

    Args:
        mesh: Devices per axis.
        n_nodes: Nodes of the run.

    Returns:
        Nodes per axis. Raises ``ValueError`` when species and mu cannot hold them.
    """
    sp = math.gcd(n_nodes, mesh[0])
    mu = math.gcd(n_nodes // sp, mesh[2])
    if sp * mu != n_nodes:
        raise ValueError(
            f"a mesh of sp={mesh[0]}, vp={mesh[1]}, mu={mesh[2]} cannot be split over {n_nodes} "
            "nodes: the node count must divide sp * mu"
        )
    return sp, 1, mu


def configure_runtime_env(
    *,
    device: int | None = -1,
    device_list: str | None = None,
    preallocate: bool | str | None = False,
    n_gpus_sp: int = 1,
    n_gpus_vp: int = 1,
    n_gpus_mu: int = 1,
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
        n_gpus_sp: Number of devices requested on the species axis.
        n_gpus_vp: Number of devices requested on the vparallel axis.
        n_gpus_mu: Number of devices requested on the mu axis.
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

    if n_gpus_sp * n_gpus_vp * n_gpus_mu > 1:
        flags = os.environ.get("XLA_FLAGS", "")
        existing = {flag.partition("=")[0] for flag in flags.split()}
        missing = [flag for flag in _MULTI_GPU_XLA_FLAGS if flag.partition("=")[0] not in existing]
        os.environ["XLA_FLAGS"] = " ".join([flags, *missing]).strip()
