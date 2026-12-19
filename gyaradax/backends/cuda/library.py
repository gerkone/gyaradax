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
# set when the library carries the cuFFTDx (v6) bracket; GYARADAX_BRACKET=v5 forces the v5 pipeline
has_bracket_v6 = False

# kernel-side fallbacks (e.g. a cuFFT callback the plan-time probe found skipped) report here
_WARN_HOOK = ctypes.CFUNCTYPE(None, ctypes.c_char_p)(lambda msg: warn_once(log, msg.decode()))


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
    global _ffi_registered, has_bracket_v6
    if _ffi_registered:
        return

    # resolve the entire CUDA symbol set before registration
    names = (
        "cufft_graph_bracket_true_fp32_ffi",
        "cufft_graph_bracket_fp64_ffi",
        "bracket_plane_fp32_ffi",
    )
    try:
        lib = ctypes.cdll.LoadLibrary(str(LIB_PATH))
        has_v6 = hasattr(lib, "cufft_bracket_v6_fp32_ffi")
        if has_v6:
            names += ("cufft_bracket_v6_fp32_ffi", "cufft_bracket_v6_fp64_ffi")
        for probe in ("gyaradax_sweep_rows", "gyaradax_moment_chunks"):
            getattr(lib, probe)
        register_targets(lib, (*names, *_PLANNED))
    except (OSError, AttributeError) as exc:
        raise RuntimeError(f"Cannot load CUDA kernels. Rebuild {LIB_PATH} ({exc})") from exc

    if has_v6:
        lib.gyaradax_set_warn_hook(_WARN_HOOK)
    has_bracket_v6 = has_v6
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
def sweep_rows() -> int:
    return _probe("gyaradax_sweep_rows", ctypes.c_int, ())()


@functools.cache
def moment_chunks(rows: int, spatial: int) -> int:
    fn = _probe("gyaradax_moment_chunks", ctypes.c_int, (ctypes.c_int, ctypes.c_int))
    return fn(rows, spatial)


@functools.lru_cache(maxsize=None)
def device_sm() -> int:
    major, minor = str(jax.devices("cuda")[0].compute_capability).split(".")
    return 100 * int(major) + 10 * int(minor)


@functools.lru_cache(maxsize=None)
def v6_build(fp64: bool, sm: Optional[int] = None) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """SM values (e.g. 900) of the v6 bracket build and its row FFT sizes on SM sm (this GPU)."""
    archs_fn = _probe("gyaradax_bracket_v6_archs", ctypes.c_int, (ctypes.c_void_p, ctypes.c_int))
    sizes_fn = _probe(
        "gyaradax_bracket_v6_sizes",
        ctypes.c_int,
        (ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int),
    )
    buf = (ctypes.c_int * 4096)()
    archs = tuple(buf[: archs_fn(buf, len(buf))])
    sizes = tuple(buf[: sizes_fn(device_sm() if sm is None else sm, int(fp64), buf, len(buf))])
    return archs, sizes


@functools.lru_cache(maxsize=None)
def plane_mrad(nkx: int) -> int:
    """Return the padded X length, or zero when the plane does not fit this GPU/build."""
    probe = _probe("gyaradax_bracket_plane_mrad", ctypes.c_int, (ctypes.c_int,))
    return probe(nkx)


def v6_supported(fp64, m, b_df, nky, nsp, b_inner):
    probe = _probe("gyaradax_bracket_v6_supported", ctypes.c_int, (ctypes.c_int,) * 6)
    return bool(probe(int(fp64), m, b_df, nky, nsp, b_inner))


@functools.cache
def fft_workspace(m, stride, fp64):
    probe = _probe(
        "gyaradax_fft_workspace", ctypes.c_longlong, (ctypes.c_int, ctypes.c_longlong, ctypes.c_int)
    )
    return probe(m, stride, int(fp64))
