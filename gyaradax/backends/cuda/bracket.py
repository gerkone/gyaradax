"""Bracket resolution shared by diagnostics and FFT execution."""

import functools
import logging
import os

from gyaradax.backends.cuda import library
from gyaradax.backends.planning import BracketPlan, BracketStrategy
from gyaradax.operators.precompute import prime_factors_smallereq_than

log = logging.getLogger(__name__)


def _bracket_mrad(
    native: int, nkx: int, ixzero: int, strides: tuple[tuple[int, int], ...], fp64: bool
) -> int:
    """Padded kx size of the bracket: the smallest alias-free 7-smooth single-kernel length.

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


def row_size(fp64: bool, mphi: int, nky: int) -> int:
    """Prefer the native row length, then the smallest alias-free compiled length."""
    sm = library.device_sm()
    archs, sizes = library.cufftdx_build(fp64, sm)
    if sm not in archs:
        built = ", ".join(str(a // 10) for a in archs)
        raise ValueError(f"Rebuild with SM {sm // 10} in GPU_ARCHITECTURES (built SMs: {built})")
    minimum = 3 * nky - 2
    if mphi >= minimum and mphi in sizes:
        return mphi
    row = min((m for m in sizes if m >= minimum), default=None)
    if row is None:
        raise ValueError(
            f"No cuFFTDx row length >= {minimum} on SM {sm // 10} for nky={nky}. "
            f"Rebuild with CUFFTDX_NKY_MAX={nky} or larger."
        )
    return row


@functools.lru_cache(maxsize=None)
def _single_kernel_mrad(
    native: int, m_min: int, strides: tuple[tuple[int, int], ...], fp64: bool
) -> int:
    for m in range(m_min, native + 1):
        if prime_factors_smallereq_than(m, 7) and all(
            library.column_workspace(m, pitch, count, fp64) == 0 for pitch, count in strides
        ):
            if m != native:
                log.info("bracket: kx FFT size %d instead of %d (single cuFFT kernel)", m, native)
            return m
    return native


def tile_velocities(nv: int) -> int:
    return min(nv, 8)


def resolve(shape, pre, *, fp64, vp_devices, n_pot_v, apar_batch) -> BracketPlan:
    """Resolve the row length and local column strides before tracing a kernel."""
    nkx, nky = shape[-2:]
    mphi = pre.spectral.mphi
    ixzero = int(pre.grid.ixzero)
    mrad = pre.spectral.mrad
    row = row_size(fp64, mphi, nky)
    ns = shape[-3]
    b_df = tile_velocities(shape[-5] // vp_devices) * ns
    b_pot = (1 + apar_batch) * ns if n_pot_v == 1 else b_df
    pot = b_pot * (2 * nky - 1)
    pitch = b_df * (2 * nky - 1)
    strides = tuple(dict.fromkeys(((pot, pot), (pitch, pitch), (pitch, b_df * nky))))
    nx = _bracket_mrad(mrad, nkx, ixzero, strides, fp64)
    return BracketPlan(BracketStrategy.CUFFTDX, nx, row)


def stage_bracket(params, shape, pre, *, fp64, vp_devices) -> BracketPlan:
    if not params.physics.non_linear:
        return BracketPlan(BracketStrategy.OFF)
    # gyroaverages and compression weights are constant along v_parallel
    apar = params.physics.nlapar and pre.fields.apar_chi_factor is not None
    batch = apar and pre.fields.apar_chi_vfac is not None
    n_pot_v = shape[-5] if apar and not batch else 1
    return resolve(
        shape,
        pre,
        fp64=fp64,
        vp_devices=vp_devices,
        n_pot_v=n_pot_v,
        apar_batch=batch,
    )
