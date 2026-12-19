"""Bind the selected FFT pipeline to local velocity blocks."""

import logging

import jax
import jax.numpy as jnp
import numpy as np
from jax import ffi
from jax.sharding import PartitionSpec

from gyaradax import sharding
from gyaradax.backends.cuda import bracket, dispatch
from gyaradax.backends.ops import warn_once
from gyaradax.backends.planning import BracketPlan, BracketStrategy
from gyaradax.operators.precompute import build_jind

log = logging.getLogger(__name__)


def _cuda_zero_mode_index(value: int, key: str, size: int) -> np.int32:
    idx = int(value)
    if not 0 <= idx < size:
        raise ValueError(f"{key}={idx} out of bounds for size {size}")
    return np.int32(idx)


def apply(
    pre,
    df,
    phi,
    *,
    mesh,
    fp64,
    fused,
    raw_spectrum=False,
    plan: BracketPlan | None = None,
    efun_sign=1.0,
    fft_prefactor=1.0 + 0.0j,
    exclude_zero_mode=True,
    bessel=None,
    chi_correction=None,
    apar=None,
    bpar=None,
) -> tuple[jax.Array, float]:
    """Return the raw complex64 spectrum and its FFT size, or a scaled complex128 term and zero."""
    if raw_spectrum and fp64:
        raise ValueError("Only mixed RK stages consume a complex64 spectrum")

    if df.ndim == 5:
        nsp = 1
        nv, nmu, ns, nkx, nky = df.shape
    elif df.ndim == 6:
        nsp, nv, nmu, ns, nkx, nky = df.shape
    else:
        raise ValueError(f"nonlinear_term_iii: expected df with ndim 5 or 6, got {df.ndim}")
    if chi_correction is not None and (apar is not None or bpar is not None):
        raise ValueError("pass either chi_correction or apar/bpar, not both")

    kx_vec = pre.spectral.kx2d[:, 0]
    ky_vec = pre.spectral.ky2d[0, :]
    dum_s = pre.spectral.dum_s

    ixzero_static = _cuda_zero_mode_index(pre.grid.ixzero, "ixzero", nkx)
    iyzero_static = _cuda_zero_mode_index(pre.grid.iyzero, "iyzero", nky)

    def to6(x):
        x = jnp.asarray(x)
        while x.ndim < 6:
            x = x[None]
        return x

    # gyro-averaged potential per (sp, [v,] mu, s); v axis only when bessel carries it
    bes = to6(pre.species.bessel if bessel is None else bessel)
    pot = bes * phi
    if bpar is not None and pre.fields.bpar_chi_factor is not None:
        pot = pot + to6(pre.fields.bpar_chi_factor) * bpar
    # separate potential batch for the separable A_parallel term
    pot_apar = None
    if chi_correction is not None:
        pot = pot + to6(chi_correction)
    elif apar is not None and pre.fields.apar_chi_factor is not None:
        if pot.shape[1] == 1 and pre.fields.apar_chi_vfac is not None:
            pot_apar = bes * apar
        else:
            why = "bessel has a vpar axis" if pot.shape[1] != 1 else "pre has no apar_chi_vfac"
            warn_once(log, f"EM bracket transforms chi per vpar plane (slow): {why}")
            pot = pot + to6(pre.fields.apar_chi_factor) * apar
    n_pot_v = pot.shape[1]
    pot = jnp.broadcast_to(pot, (nsp, n_pot_v, nmu, ns, nkx, nky))
    has_apar_batch = pot_apar is not None
    if has_apar_batch:
        pot_apar = jnp.broadcast_to(pot_apar, pot.shape)
        factors = to6(pre.fields.apar_chi_vfac)
        vfac = jnp.broadcast_to(factors, (nsp, nv, 1, 1, 1, 1)).reshape(nsp, nv)
    else:
        pot_apar = jnp.zeros((1,), dtype=jnp.complex128)
        vfac = jnp.zeros((1,), dtype=jnp.float64)

    vel = dispatch.velocity_axes(df)
    if plan is None:
        devices = dispatch.device_count(df, mesh)
        vp_devices = mesh.shape["vp"] if mesh is not None else 1
        plan = bracket.resolve(
            df.shape,
            pre,
            fp64=fp64,
            devices=devices,
            vp_devices=vp_devices,
            n_pot_v=n_pot_v,
            apar_batch=has_apar_batch,
        )
    if plan.strategy is not BracketStrategy.CUFFTDX:
        raise ValueError(f"Expected a CUDA bracket, got {plan.strategy}")
    mrad, mphi = plan.mrad, plan.mphi
    jind = pre.spectral.jind
    if mrad != pre.spectral.mrad:
        jind = build_jind(nkx, mrad, int(ixzero_static))
    inverse_jind = jnp.full((mrad,), -1, dtype=jnp.int32)
    inverse_jind = inverse_jind.at[jind].set(jnp.arange(nkx, dtype=jnp.int32))
    static = (kx_vec, ky_vec, jnp.asarray(jind, dtype=jnp.int32), inverse_jind, dum_s)

    kernel_name = "bracket_fp64_ffi" if fp64 else "bracket_mixed_ffi"
    scale = None
    if raw_spectrum:
        kernel_name = "bracket_spectrum_ffi"
    elif np.isscalar(fft_prefactor) and np.isscalar(efun_sign):
        factor = complex(fft_prefactor) * (mrad * mphi) * complex(efun_sign)
        if factor.imag == 0:
            scale = factor.real

    def kernel(d, a_pot, b_pot, vf):
        nsp_l, nv_l, nmu_l = d.shape[:3] if d.ndim == 6 else (1,) + d.shape[:2]
        n_pot_v_l = a_pot.shape[1]
        a_pot = a_pot.reshape(-1, nkx, nky)
        if has_apar_batch:
            # stack the local batches after velocity sharding
            a_pot = jnp.concatenate([a_pot, b_pot.reshape(-1, nkx, nky)], axis=0)
        spec = jax.ShapeDtypeStruct(
            (nsp_l * nv_l * nmu_l * ns, nkx, nky), jnp.complex64 if raw_spectrum else jnp.complex128
        )
        packed = d.reshape(-1, nkx, nky).astype(jnp.complex128)
        operands = (packed, a_pot.astype(jnp.complex128), *static, vf.reshape(-1))
        call = ffi.ffi_call(kernel_name, spec, vmap_method="sequential")
        out = call(
            *operands,
            batch=np.int32(nsp_l * nv_l * nmu_l),
            mrad=np.int32(mrad),
            mphi=np.int32(mphi),
            nkx=np.int32(nkx),
            nky=np.int32(nky),
            nspec=np.int32(ns),
            nsp=np.int32(nsp_l),
            nv=np.int32(nv_l),
            b_inner=np.int32(n_pot_v_l * nmu_l * ns),
            ixzero=ixzero_static if exclude_zero_mode else np.int32(-1),
            iyzero=iyzero_static,
            em=np.int32(has_apar_batch),
            out_scale=1.0 if scale is None else scale,
            fused=np.int32(fused),
        )
        return out.reshape(d.shape)

    args = (df, pot, pot_apar, vfac)
    if mesh is None:
        out = kernel(*args)
    else:
        pot_ax = ("sp", "vp", "mu")
        out = sharding.velocity_map(
            kernel, mesh, args, (vel, pot_ax, pot_ax, ("sp", "vp")), PartitionSpec(*vel)
        )
    if raw_spectrum:
        return out, float(mrad * mphi)
    if scale is None:
        out = fft_prefactor * jnp.float64(mrad * mphi) * efun_sign * out
    return out, 0.0
