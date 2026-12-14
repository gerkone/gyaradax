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
    plan: BracketPlan | None = None,
    efun_sign=1.0,
    fft_prefactor=1.0 + 0.0j,
    exclude_zero_mode=True,
    bessel=None,
    chi_correction=None,
    apar=None,
    bpar=None,
) -> tuple[jax.Array, float]:
    """Return the raw complex64 plane and its FFT size, or a scaled complex128 term and zero."""
    mrad, mphi = pre.spectral.mrad, pre.spectral.mphi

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

    jind, nl_scale = pre.spectral.jind, pre.spectral.fft_scale
    vel = dispatch.velocity_axes(df)
    if plan is None:
        plan = bracket.resolve(
            df.shape,
            pre,
            fp64=fp64,
            devices=dispatch.device_count(df, mesh),
            n_pot_v=n_pot_v,
            apar_batch=has_apar_batch,
        )
    if plan.reason:
        warn_once(log, f"the bracket runs v5 instead of v6: {plan.reason}")
    plane = plan.strategy is BracketStrategy.PLANE
    match plan.strategy:
        case BracketStrategy.PLANE:
            kernel_name = "bracket_plane_fp32_ffi"
        case BracketStrategy.V6:
            kernel_name = "cufft_bracket_v6_fp64_ffi" if fp64 else "cufft_bracket_v6_fp32_ffi"
            if (plan.mrad, plan.mphi) != (mrad, mphi):
                jind = build_jind(nkx, plan.mrad, int(ixzero_static))
                nl_scale = jnp.asarray(float(plan.mrad * plan.mphi), dtype=jnp.float64)
        case BracketStrategy.V5:
            kernel_name = (
                "cufft_graph_bracket_fp64_ffi" if fp64 else "cufft_graph_bracket_true_fp32_ffi"
            )
        case _:
            raise ValueError(f"Expected a CUDA bracket, got {plan.strategy}")
    mrad, mphi = plan.mrad, plan.mphi
    if plane:
        static = (kx_vec, ky_vec, dum_s.reshape(-1))
    else:
        inverse_jind = jnp.full((mrad,), -1, dtype=jnp.int32)
        inverse_jind = inverse_jind.at[jind].set(jnp.arange(jind.shape[0], dtype=jnp.int32))
        static = (kx_vec, ky_vec, jnp.asarray(jind, dtype=jnp.int32), inverse_jind, dum_s)

    fold = False
    attrs = {}
    if plan.strategy is BracketStrategy.V6:
        # only static scales can be passed as ffi attributes
        scale = 1.0 + 0.0j
        if not fp64 and np.isscalar(fft_prefactor) and np.isscalar(efun_sign):
            scale = complex(fft_prefactor) * (mrad * mphi) * complex(efun_sign)
            # the product of an fp32 value and a 29-bit integer is exact in fp64
            fold = scale.imag == 0.0 and scale.real.is_integer() and abs(scale.real) < 2**29
        attrs = dict(
            fold=np.int32(fold),
            out_scale_re=scale.real,
            out_scale_im=scale.imag,
            fused=np.int32(fused),
        )

    def kernel(d, a_pot, b_pot, vf):
        nsp_l, nv_l, nmu_l = d.shape[:3] if d.ndim == 6 else (1,) + d.shape[:2]
        n_pot_v_l = a_pot.shape[1]
        a_pot = a_pot.reshape(-1, nkx, nky)
        if has_apar_batch:
            # stack the local batches after velocity sharding
            a_pot = jnp.concatenate([a_pot, b_pot.reshape(-1, nkx, nky)], axis=0)
        spec = jax.ShapeDtypeStruct(
            (nsp_l * nv_l * nmu_l * ns, nkx, nky), jnp.complex64 if plane else jnp.complex128
        )
        packed = d.reshape(-1, nkx, nky).astype(jnp.complex128)
        operands = (packed, a_pot.astype(jnp.complex128), *static, vf.reshape(-1))
        common = dict(
            b_inner=np.int32(n_pot_v_l * nmu_l * ns),
            ixzero=ixzero_static if exclude_zero_mode else np.int32(-1),
            iyzero=iyzero_static,
            em=np.int32(has_apar_batch),
            **attrs,
        )
        if plane:
            # XLA owns the per-call gradient buffer, including under graph capture.
            scratch = jax.ShapeDtypeStruct((a_pot.shape[0], mrad, mphi), jnp.complex64)
            call = ffi.ffi_call(kernel_name, (spec, scratch), vmap_method="sequential")
            out, _ = call(*operands, **common)
        else:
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
                **common,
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
    if plane:
        return out, float(mrad * mphi)
    if not fold:
        out = fft_prefactor * nl_scale * efun_sign * out
    return out, 0.0
