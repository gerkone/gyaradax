"""Bracket resolution shared by diagnostics and FFT execution."""

import functools
import logging
import math
import os
from typing import Tuple

from gyaradax.backends.cuda import library
from gyaradax.backends.planning import BracketPlan, BracketStrategy
from gyaradax.operators.precompute import prime_factors_smallereq_than

log = logging.getLogger(__name__)


def _bracket_mrad(native: int, nkx: int, ixzero: int, strides: Tuple[int, int], fp64: bool) -> int:
    """Padded kx size of the v6 bracket: the smallest alias-free 7-smooth single-kernel length.

    Retained modes -kn..kp alias below m_min = max(2 kp + kn, 2 kn + kp) + 1, and every size from
    there up gives the same retained product. A plan that needs no workspace is a single kernel;
    larger prime factors get single but slow kernels. GYARADAX_BRACKET_MRAD=native|auto|N overrides
    the choice; native is kept when no candidate up to it qualifies.
    """
    kn, kp = ixzero, nkx - 1 - ixzero
    m_min = max(2 * kp + kn, 2 * kn + kp) + 1
    choice = os.environ.get("GYARADAX_BRACKET_MRAD", "auto")
    if choice == "native":
        return native
    if choice != "auto":
        m = int(choice)
        if m < m_min:
            raise ValueError(f"GYARADAX_BRACKET_MRAD={m} aliases: the kx product needs {m_min}")
        return m
    return _single_kernel_mrad(native, m_min, strides, fp64)


def plane_grid_mrad(nkx: int, nky: int, ixzero: int, mphi: int, *, fp64: bool) -> int:
    """Check a forced plane request and return its padded X length."""
    if fp64 or nkx not in (85, 191) or (nky, ixzero, mphi) != (32, nkx // 2, 96):
        raise ValueError(
            "GYARADAX_BRACKET=plane requires mixed precision and 85 x 32 or 191 x 32 centered modes"
        )
    mrad = library.plane_mrad(nkx)
    if not mrad:
        raise RuntimeError(
            f"GYARADAX_BRACKET=plane for {nkx} x {nky} requires a CUDA build for "
            f"this GPU and {163 if nkx == 191 else 81.75} KiB of shared memory per block"
        )
    if os.environ.get("GYARADAX_BRACKET_MRAD", "auto") not in ("auto", str(mrad)):
        raise ValueError(f"GYARADAX_BRACKET=plane requires GYARADAX_BRACKET_MRAD=auto or {mrad}")
    return mrad


@functools.lru_cache(maxsize=None)
def v6_row_size(fp64: bool, mphi: int, nky: int, b_df: int, nsp: int, b_inner: int):
    """Row FFT length of the v6 bracket for these planes, or (None, why v5 runs instead).

    The native length mphi is kept when built; otherwise the smallest built length >= 3 nky - 2,
    which keeps the ky product alias-free like any length from there up.
    """
    if not library.has_bracket_v6:
        return None, "library built without cuFFTDx (pip install nvidia-mathdx, then rebuild)"
    sm = library.device_sm()
    archs, sizes = library.v6_build(fp64, sm)
    if sm not in archs:
        built = ", ".join(str(a // 10) for a in archs)
        return None, f"not built for SM {sm // 10} (built: {built}; extend GPU_ARCHITECTURES)"
    m = mphi if mphi in sizes else min((s for s in sizes if s >= 3 * nky - 2), default=None)
    if m is None:
        return None, (
            f"no row FFT size >= {3 * nky - 2} for nky {nky} (largest built "
            f"{max(sizes, default=0)}; rebuild with BRACKET_V6_NKY_MAX >= {nky})"
        )
    if not library.v6_supported(fp64, m, b_df, nky, nsp, b_inner):
        return None, f"{b_df} df planes per device, v6 needs an even number"
    if m != mphi:
        log.info("bracket: ky FFT size %d instead of %d (v6 row kernels)", m, mphi)
    return m, None


@functools.lru_cache(maxsize=None)
def _single_kernel_mrad(native: int, m_min: int, strides: Tuple[int, int], fp64: bool) -> int:
    for m in range(m_min, native + 1):
        if prime_factors_smallereq_than(m, 7) and all(
            library.fft_workspace(m, s, fp64) == 0 for s in strides
        ):
            if m != native:
                log.info("bracket: kx FFT size %d instead of %d (single cuFFT kernel)", m, native)
            return m
    return native


def resolve(shape, pre, *, fp64, devices, n_pot_v, apar_batch) -> BracketPlan:
    """Resolve local row eligibility and global FFT strides before tracing a kernel."""
    nkx, nky = shape[-2:]
    mphi = pre.spectral.mphi
    ixzero = int(pre.grid.ixzero)
    mode = os.environ.get("GYARADAX_BRACKET", "auto")
    match mode:
        case "plane":
            nx = plane_grid_mrad(nkx, nky, ixzero, mphi, fp64=fp64)
            return BracketPlan(BracketStrategy.PLANE, nx, mphi)
        case "v5":
            return BracketPlan(BracketStrategy.V5, pre.spectral.mrad, mphi)
        case "auto" | "v6":
            mrad = pre.spectral.mrad
        case _:
            raise ValueError(f"Unknown GYARADAX_BRACKET={mode!r}")
    nsp = shape[0] if len(shape) == 6 else 1
    b_df = math.prod(shape[:-2])
    b_inner = n_pot_v * shape[-4] * shape[-3]
    row, reason = v6_row_size(fp64, mphi, nky, b_df // devices, nsp, b_inner)
    if row is None:
        return BracketPlan(BracketStrategy.V5, mrad, mphi, reason)
    b_pot = nsp * b_inner * (1 + apar_batch)
    strides = ((b_df + b_pot) * (2 * nky - 1), b_df * nky)
    nx = _bracket_mrad(mrad, nkx, ixzero, strides, fp64)
    return BracketPlan(BracketStrategy.V6, nx, row)


def stage_bracket(params, shape, pre, *, fp64, devices) -> BracketPlan:
    if not params.physics.non_linear:
        return BracketPlan(BracketStrategy.OFF)
    # gyroaverages and compression weights are constant along v_parallel
    apar = params.physics.nlapar and pre.fields.apar_chi_factor is not None
    batch = apar and pre.fields.apar_chi_vfac is not None
    return resolve(
        shape,
        pre,
        fp64=fp64,
        devices=devices,
        n_pot_v=shape[-5] if apar and not batch else 1,
        apar_batch=batch,
    )
