"""One-time precompute of every static coefficient the RHS needs (:func:`linear_precompute`).

Bessel functions, Maxwellians, drifts and drives per species, the fused parallel
stencil tables, dissipation, field-solve weights, the EM factors, the collision
stencil and the dealiased FFT layout of the nonlinear bracket.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import assert_never
from gyaradax.core.config import Native, SBP, SBPOrigin, LinearArithmetic, Backend
from typing import Dict, Tuple

import jax
import jax.numpy as jnp

from gyaradax.core.constants import EPS
from gyaradax.core.jax_config import enable_x64
from gyaradax.core.params import GKParams
from gyaradax.core.state import GKPre, GridCoefficients, SpectralCoefficients, NativeCoefficients
from gyaradax.operators.collisions import precompute_collisions
from gyaradax.operators.prepare.fields import field_coefficients
from gyaradax.operators.prepare.parallel import native_tables
from gyaradax.operators.prepare.species import SpeciesLayout, species_coefficients
from gyaradax.operators.sbp_origin import precompute_sbp_origin
from gyaradax.operators.sbp_parallel import precompute_sbp_parallel

enable_x64()


def prime_factors_smallereq_than(number: int, max_prime: int) -> bool:
    """Whether every prime factor of ``number`` is at most ``max_prime``.

    Args:
        number: Integer to factor.
        max_prime: Largest allowed prime.

    Returns:
        True when ``number`` is ``max_prime``-smooth.
    """
    i = 2
    n = int(number)
    while True:
        if n % i == 0:
            n //= i
        elif i == max_prime:
            return n == 1
        else:
            i += 1


def extended_firstdim_fft_size(nmod: int) -> Tuple[int, int]:
    """Dealiased real-space length ``mphi`` along y and its half-spectrum length, as GKW.

    Starts at ``3 nmod - 2`` (3/2 rule for the half spectrum), rounds up to an even
    7-smooth length and takes a power of two instead when one lies within 16.

    Args:
        nmod: Number of ky modes.

    Returns:
        ``(mphi, mphi // 2 + 1)``.
    """
    posspace_size = 3 * nmod - 2
    if posspace_size % 2 != 0:
        posspace_size += 1
    while not prime_factors_smallereq_than(posspace_size, 7):
        posspace_size += 2
    for i in range(1, 9):
        cand = posspace_size + 2 * i
        if prime_factors_smallereq_than(cand, 2):
            posspace_size = cand
            break
    return posspace_size, int(math.floor(posspace_size / 2.0) + 1)


def extended_seconddim_fft_size(nx: int) -> int:
    """Dealiased real-space length ``mrad`` along x, as GKW.

    Starts at ``ceil(1.5 (nx + 1)) + 1``, rounds up to a 7-smooth length and takes a
    power of two instead when one lies within 8.

    Args:
        nx: Number of kx modes.

    Returns:
        ``mrad``.
    """
    dum = int(math.ceil(1.5 * float(nx + 1)) + 1)
    while not prime_factors_smallereq_than(dum, 7):
        dum += 1
    for i in range(1, 9):
        cand = dum + i
        if prime_factors_smallereq_than(cand, 2):
            dum = cand
            break
    return dum


def _static(convert, v, name):
    try:
        return convert(v)
    except (jax.errors.ConcretizationTypeError, jax.errors.TracerIntegerConversionError) as exc:
        raise ValueError(
            f"linear_precompute needs a concrete {name}; build pre outside jit"
        ) from exc


def build_jind(nkx: int, mrad: int, ixzero: int) -> jnp.ndarray:
    ix = jnp.arange(nkx, dtype=jnp.int32)
    return jnp.where(ix >= ixzero, ix - ixzero, mrad + ix - ixzero)


def _precompute_shared(geometry, params, kx, ky):
    """Species-independent geometry, topology, dissipation and FFT layout."""
    nkx, nky = kx.shape[0], ky.shape[0]
    vpgr = jnp.asarray(geometry["vpgr"], dtype=jnp.float64)
    efun = geometry.get("efun", jnp.ones_like(geometry["bn"]))
    # concrete python ints: these land in GKPre's aux (jit-static metadata), so
    # they must be hashable. Topology entries are always concrete, even when
    # (q, shat, eps) are traced in the torax-plugin path.
    ixzero = _static(
        int, geometry["ixzero"] if "ixzero" in geometry else jnp.argmin(jnp.abs(kx)), "ixzero"
    )
    iyzero = _static(
        int, geometry["iyzero"] if "iyzero" in geometry else jnp.argmin(jnp.abs(ky)), "iyzero"
    )
    mphi, mphiw3 = extended_firstdim_fft_size(nky)
    mrad = extended_seconddim_fft_size(nkx)

    kx_b = jnp.reshape(kx, (1, 1, 1, -1, 1))
    ky_b = jnp.reshape(ky, (1, 1, 1, 1, -1))

    # NL CFL length-inverse factors: lxinv = 1/lx with lx = 2π/kx_min
    # (GKW mode.f90:740). Single-mode runs fall back to the grid max.
    ixz_arr = jnp.asarray(ixzero, dtype=jnp.int32)
    if nkx > 1:
        idx = jnp.clip(ixz_arr + 1, 0, nkx - 1)
        lxinv = jnp.where(
            ixz_arr + 1 < nkx,
            jnp.abs(kx[idx]) / (2.0 * jnp.pi),
            jnp.asarray(params.numerics.kxmax / (2.0 * jnp.pi), dtype=jnp.float64),
        )
    else:
        lxinv = jnp.asarray(params.numerics.kxmax / (2.0 * jnp.pi), dtype=jnp.float64)
    lyinv = (
        ky[1] / (2.0 * jnp.pi)
        if nky > 1
        else jnp.asarray(params.numerics.kymax / (2.0 * jnp.pi), dtype=jnp.float64)
    )

    # normalize fourth-order dissipation by the actual grid maxima
    kymax_n = jnp.asarray(geometry["kymax"], dtype=jnp.float64)
    kxmax_n = jnp.asarray(geometry["kxmax"], dtype=jnp.float64)
    hyper = -(
        jnp.abs(params.numerics.disp_y)
        * (ky_b / jnp.maximum(kymax_n, EPS)) ** jnp.where(params.numerics.disp_y < 0.0, 2.0, 4.0)
        + jnp.abs(params.numerics.disp_x)
        * (kx_b / jnp.maximum(kxmax_n, EPS)) ** jnp.where(params.numerics.disp_x < 0.0, 2.0, 4.0)
    )

    grid = GridCoefficients(
        kx_b=kx_b if params.physics.adiabatic_electrons else kx_b[None],
        ky_b=ky_b if params.physics.adiabatic_electrons else ky_b[None],
        hyper=hyper,
        dvp=_static(float, geometry["dvp"], "geometry['dvp']"),
        vpmax=jnp.max(jnp.abs(vpgr)),
        vthrat_max=jnp.max(jnp.abs(jnp.asarray(params.physics.vthrat, dtype=jnp.float64))),
        sgr_dist=_static(float, geometry["sgr_dist"], "geometry['sgr_dist']"),
        ixzero=ixzero,
        iyzero=iyzero,
    )
    spectral = SpectralCoefficients(
        mphi=mphi,
        mphiw3=mphiw3,
        mrad=mrad,
        fft_scale=jnp.asarray(float(mrad * mphi), dtype=jnp.float64),
        lxinv=jnp.asarray(lxinv, dtype=jnp.float64),
        lyinv=jnp.asarray(lyinv, dtype=jnp.float64),
        jind=build_jind(nkx, mrad, ixzero),
        kx2d=jnp.broadcast_to(kx[:, None], (nkx, nky)),
        ky2d=jnp.broadcast_to(ky[None, :], (nkx, nky)),
        dum_s=-jnp.asarray(efun, dtype=jnp.float64),
    )
    return grid, spectral


def _linear_coefficients(geometry: Dict[str, jnp.ndarray], params: GKParams) -> "GKPre":
    """Build the coefficients for a linear stage on the supplied grid."""
    kx = jnp.asarray(geometry["kxrh"], dtype=jnp.float64)
    ky = jnp.asarray(geometry["krho"], dtype=jnp.float64)
    if kx.ndim == 2:
        kx = kx[0]
    if ky.ndim == 2:
        ky = ky[:, 0]

    if params.physics.nlbpar and params.physics.adiabatic_electrons:
        raise NotImplementedError(
            "B_parallel with adiabatic electrons is not supported by the current field solve"
        )

    layout = SpeciesLayout.ADIABATIC if params.physics.adiabatic_electrons else SpeciesLayout.KINETIC
    scheme = params.numerics.parallel
    execution = params.execution
    if execution.linear_arith == LinearArithmetic.DS and (
        execution.backend == Backend.JAX or isinstance(scheme, SBP)
    ):
        raise ValueError("linear_arith='ds' requires native CUDA (or 'auto' on a GPU)")

    grid, spectral = _precompute_shared(geometry, params, kx, ky)
    species, term7 = species_coefficients(geometry, params, layout, kx, ky)
    match scheme:
        case Native():
            pos = jnp.asarray(geometry["pos_par_grid_class"], dtype=jnp.int32)
            native = NativeCoefficients(
                par_stencil_class=jnp.clip(pos + 2, 0, 4).astype(jnp.int32),
                s_shift=jnp.asarray(geometry["s_shift"], dtype=jnp.int32),
                kx_shift=jnp.asarray(geometry["kx_shift"], dtype=jnp.int32),
                valid_shift=jnp.asarray(geometry["valid_shift"], dtype=jnp.bool_),
                streaming=native_tables(
                    geometry, params, layout, species, term7, grid.sgr_dist, ky
                ),
            )
        case SBP():
            # concrete SBP factors sliced by the CFL map
            native = None
        case _:
            assert_never(scheme)

    fields, tensors = field_coefficients(geometry, params, layout, species)
    pre = GKPre(
        grid,
        spectral,
        species,
        fields,
        native=native,
        geom_tensors=tensors,
        collisions=precompute_collisions(geometry, params),
    )
    if execution.linear_arith == LinearArithmetic.DS:
        from gyaradax.backends._ds import ds_tables

        return replace(pre, ds=ds_tables(pre, params.numerics.disp_vp, params.physics.drive_scale))
    return pre


def stage_coefficients(geometry, params) -> GKPre:
    """Prepare a stage on its velocity mesh, including concrete SBP factors."""
    from gyaradax.sharding import (
        build_mesh,
        grid_shape_from,
        shard_coefficients,
        sharded_coefficients,
    )

    mesh = build_mesh(params.execution)
    scheme = params.numerics.parallel
    if not isinstance(scheme, SBP):
        if mesh is not None:
            return sharded_coefficients(geometry, params, mesh)
        return _linear_coefficients(geometry, params)
    # the SBP tables are assembled on the host from concrete coefficients
    pre = _linear_coefficients(geometry, params)
    sbp = precompute_sbp_parallel(geometry, params, pre)
    if scheme.origin == SBPOrigin.CONSTRAINED:
        sbp = replace(sbp, origin=precompute_sbp_origin(geometry, params, pre))
    pre = replace(pre, sbp=sbp)
    if mesh is None:
        return pre
    return shard_coefficients(pre, mesh, grid_shape_from(params, geometry))


def linear_precompute(geometry: Dict[str, jnp.ndarray], params: GKParams) -> GKPre:
    """Build and cache stage coefficients and their RK4 limit for a run."""
    from gyaradax.solver.cfl import linear_stability_limit

    pre = stage_coefficients(geometry, params)
    limit = linear_stability_limit(geometry, params, pre)
    return replace(pre, linear_dt_limit=limit)


def pack_half_spectrum(
    spec_kxky: jnp.ndarray, jind: jnp.ndarray, mrad: int, mphiw3: int
) -> jnp.ndarray:
    """Scatter modes into the zero-padded half spectrum of the dealiased grid.

    Args:
        spec_kxky: Modes, (..., nkx, nky).
        jind: FFT-order index of each kx mode.
        mrad: Dealiased x length.
        mphiw3: Half-spectrum y length.

    Returns:
        Half spectrum, (..., mrad, mphiw3).
    """
    out_shape = spec_kxky.shape[:-2] + (mrad, mphiw3)
    out = jnp.zeros(out_shape, dtype=jnp.complex128)
    nky = spec_kxky.shape[-1]
    return out.at[..., jind, :nky].set(spec_kxky)


def pack_half_spectrum_gather(
    spec_kxky: jnp.ndarray, jind: jnp.ndarray, mrad: int, mphiw3: int
) -> jnp.ndarray:
    """:func:`pack_half_spectrum` as a gather, which stays one kernel under ``vmap``.

    Args:
        spec_kxky: Modes, (..., nkx, nky).
        jind: FFT-order index of each kx mode.
        mrad: Dealiased x length.
        mphiw3: Half-spectrum y length.

    Returns:
        Half spectrum, (..., mrad, mphiw3).
    """
    nkx, nky = spec_kxky.shape[-2:]
    spec = spec_kxky.astype(jnp.complex128)
    zero_row = jnp.zeros(spec.shape[:-2] + (1, nky), dtype=jnp.complex128)
    rows = jnp.full((mrad,), nkx, dtype=jnp.int32).at[jind].set(jnp.arange(nkx, dtype=jnp.int32))
    out = jnp.take(jnp.concatenate([spec, zero_row], axis=-2), rows, axis=-2)
    return jnp.pad(out, [(0, 0)] * (out.ndim - 1) + [(0, mphiw3 - nky)])


def unpack_half_spectrum(spec_half: jnp.ndarray, jind: jnp.ndarray, nky: int) -> jnp.ndarray:
    return spec_half[..., jind, :nky]
