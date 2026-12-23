"""CUDA shared library registration and cached hardware/build probes."""

import ctypes
import functools
import logging
from pathlib import Path
from typing import Optional, Tuple

import jax
from jax import ffi

from gyaradax.backends.ops import warn_once

log = logging.getLogger(__name__)

_CUDA_KERNELS_DIR = Path(__file__).parent.parent / "cuda_kernels"
LIB_PATH = _CUDA_KERNELS_DIR / "libgyaradax_cuda.so"
_ffi_registered = False


@ctypes.CFUNCTYPE(None, ctypes.c_bool, ctypes.c_char_p)
def _log_cuda(warning, message):
    if warning:
        warn_once(log, message.decode())
    else:
        log.debug(message.decode())


_PLANNED = {
    f"gyaradax.stencil.{op}": f"{op}_ffi_initialize"
    for op in (
        "collision_rhs",
        "field_moments",
        "linear_rhs_ds",
        "linear_rhs_ds_rk",
        "linear_rhs_es",
        "linear_rhs_es_rk",
        "linear_rhs_fused",
        "sbp_faces",
        "sbp_fields",
        "sbp_landau",
        "sbp_upwind_project",
        "sbp_upwind_zolotarev",
        "sbp_volume",
    )
}


@functools.cache
def _register_plan_type(type_id, type_info):
    ffi.register_ffi_type(
        f"gyaradax.stencil.CallSite.{type_id:x}",
        dict(type_id=ffi.pycapsule(type_id), type_info=ffi.pycapsule(type_info)),
        platform="CUDA",
    )


def register_targets(lib, names, prefix=""):
    """Register one library, resolving every stage before modifying the JAX registry."""
    targets = {}
    for name in names:
        if name in _PLANNED:
            targets[name] = dict(
                instantiate=lib.gyaradax_plan_instantiate,
                initialize=getattr(lib, _PLANNED[name]),
                execute=lib.gyaradax_plan_execute,
            )
        else:
            targets[name] = dict(execute=getattr(lib, name))
    if _PLANNED.keys() & targets.keys():
        type_id, type_info = lib.gyaradax_plan_id, lib.gyaradax_plan_info
        type_id.restype = type_info.restype = ctypes.c_void_p
        _register_plan_type(type_id(), type_info())
    for name, stages in targets.items():
        handlers = {stage: ffi.pycapsule(symbol) for stage, symbol in stages.items()}
        ffi.register_ffi_target(prefix + name, handlers, platform="CUDA")


def register_ffi() -> None:
    global _ffi_registered
    if _ffi_registered:
        return

    # resolve the entire CUDA symbol set before registration
    names = ("bracket_mixed_ffi", "bracket_fp64_ffi")
    try:
        lib = ctypes.cdll.LoadLibrary(str(LIB_PATH))
        for probe in (
            "gyaradax_sweep_rows",
            "gyaradax_upwind_in_place",
            "gyaradax_moment_chunks",
            "gyaradax_sbp_partials",
            "gyaradax_cufftdx_archs",
            "gyaradax_cufftdx_sizes",
            "gyaradax_column_workspace",
            "gyaradax_set_log_hook",
        ):
            getattr(lib, probe)
        register_targets(lib, (*names, *_PLANNED))
    except (OSError, AttributeError) as exc:
        raise RuntimeError(f"Cannot load CUDA kernels. Rebuild {LIB_PATH} ({exc})") from exc

    lib.gyaradax_set_log_hook(_log_cuda)
    _ffi_registered = True


def is_available():
    """Check if CUDA FFI kernels are compiled and a GPU is present."""
    if not LIB_PATH.exists():
        return False
    try:
        return bool(jax.devices("cuda"))
    except RuntimeError:
        return False


def _probe(name: str, restype, argtypes):
    fn = getattr(ctypes.cdll.LoadLibrary(str(LIB_PATH)), name)
    fn.restype, fn.argtypes = restype, argtypes
    return fn


@functools.cache
def upwind_in_place(na, nv, rank, ke, ko, paired, count) -> bool:
    """Check that the loaded pole kernel finishes reading before its first store."""
    fn = _probe("gyaradax_upwind_in_place", ctypes.c_int, (ctypes.c_int,) * 7)
    reuse = fn(na, nv, rank, ke, ko, paired, count)
    if reuse < 0:
        raise RuntimeError("Cannot determine CUDA upwind shared memory capacity")
    return bool(reuse)


@functools.cache
def sweep_rows() -> int:
    return _probe("gyaradax_sweep_rows", ctypes.c_int, ())()


@functools.cache
def moment_chunks(rows: int, spatial: int) -> int:
    fn = _probe("gyaradax_moment_chunks", ctypes.c_int, (ctypes.c_int, ctypes.c_int))
    return fn(rows, spatial)


@functools.cache
def sbp_partials(nk: int, stage: int) -> tuple[int, int]:
    """Return Fourier groups per row and quadratic forms per group."""
    fn = _probe(
        "gyaradax_sbp_partials",
        ctypes.c_int,
        (ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)),
    )
    forms = ctypes.c_int()
    groups = fn(nk, stage, ctypes.byref(forms))
    if not forms.value:
        raise ValueError(f"No SBP measurements at RK stage {stage}")
    return groups, forms.value


@functools.lru_cache(maxsize=None)
def device_sm() -> int:
    major, minor = str(jax.devices("cuda")[0].compute_capability).split(".")
    return 100 * int(major) + 10 * int(minor)


@functools.lru_cache(maxsize=None)
def cufftdx_build(fp64: bool, sm: Optional[int] = None) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """SM values (e.g. 900) of the cuFFTDx build and its row FFT sizes on SM sm (this GPU)."""
    archs_fn = _probe("gyaradax_cufftdx_archs", ctypes.c_int, (ctypes.c_void_p, ctypes.c_int))
    sizes_fn = _probe(
        "gyaradax_cufftdx_sizes",
        ctypes.c_int,
        (ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int),
    )
    buf = (ctypes.c_int * 4096)()
    archs = tuple(buf[: archs_fn(buf, len(buf))])
    sizes = tuple(buf[: sizes_fn(device_sm() if sm is None else sm, int(fp64), buf, len(buf))])
    return archs, sizes


@functools.cache
def column_workspace(m, stride, count, fp64):
    probe = _probe(
        "gyaradax_column_workspace",
        ctypes.c_longlong,
        (ctypes.c_int, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_int),
    )
    return probe(m, stride, count, int(fp64))
