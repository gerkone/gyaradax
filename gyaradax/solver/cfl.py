"""Adaptive CFL and timestep estimates for gyrokinetic solves."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from gyaradax.core.state import GKPre
from gyaradax.operators.precompute import pack_half_spectrum
from gyaradax.solver.filtered_probe import block_stability_limit
from gyaradax.solver.krylov import slice_ky_geometry
from gyaradax.solver.stability import TARGET

if TYPE_CHECKING:
    from gyaradax.core.params import GKParams

SQRT8 = math.sqrt(8)  # RK4 limit on the imaginary axis
MAX_GROWTH = 1.05


def advection_bound(phi, apar, bpar, pre):
    """Upper bound on the frequencies of the dealiased bracket with frozen fields."""
    j0 = pre.species.bessel
    chi = j0 * phi
    if bpar is not None:
        chi = chi + pre.fields.bpar_chi_factor * bpar
    if apar is not None:
        # the derivative norm of affine chi is convex in parallel velocity
        vfac = pre.fields.apar_chi_vfac
        endpoints = jnp.concatenate(
            (vfac.min(axis=-5, keepdims=True), vfac.max(axis=-5, keepdims=True)), axis=-5
        )
        chi = chi + endpoints * (j0 * apar)

    kx = pre.grid.kx_b.reshape(-1, 1)
    ky = pre.grid.ky_b.reshape(-1)
    spec = pre.spectral

    def peak_derivative(k):
        padded = pack_half_spectrum((1j * k) * chi, spec.jind, spec.mrad, spec.mphiw3)
        real = jnp.fft.irfft2(padded, s=(spec.mrad, spec.mphi), norm="forward")
        return jnp.max(jnp.abs(real), axis=(-2, -1))

    # bound the two products on the padded grid before projecting
    omega = jnp.abs(spec.dum_s) * (
        jnp.max(jnp.abs(kx)) * peak_derivative(ky) + jnp.max(jnp.abs(ky)) * peak_derivative(kx)
    )
    return jax.lax.stop_gradient(jnp.max(omega))


@jax.jit
def linear_stability_limit(geometry, params, pre):
    """Estimate the RK4 modal cap of the coupled stage over all ky blocks."""
    from gyaradax.backends import create_ops
    from gyaradax.operators.precompute import _linear_coefficients

    # Treat adaptive step selection as discrete control in differentiated runs.
    geometry, params, pre = jax.tree.map(jax.lax.stop_gradient, (geometry, params, pre))
    shape = jnp.broadcast_shapes(pre.species.fmaxwl.shape, pre.species.bessel.shape)
    nky = int(shape[-1])

    def estimate(iky):
        if nky == 1:
            block, coeff = geometry, pre
        else:
            block = slice_ky_geometry(geometry, iky)
            # Keep grid topology concrete while mapping over ky under jit.
            block.update(ixzero=pre.grid.ixzero, dvp=pre.grid.dvp, sgr_dist=pre.grid.sgr_dist)
            coeff = _linear_coefficients(block, params)
            if pre.sbp is not None:
                from gyaradax.operators.sbp_parallel import slice_sbp_ky

                coeff = replace(coeff, sbp=slice_sbp_ky(pre.sbp, iky))
        ops = create_ops(coeff, params)

        def apply(x):
            return ops.linear_stage(x, block, params)[0]

        key = jax.random.fold_in(jax.random.key(0), iky)
        return block_stability_limit(apply, shape[:-1] + (1,), key, delta=1e-16 / nky)

    limit = jnp.min(jax.lax.map(estimate, jnp.arange(nky)))
    valid = jnp.isfinite(limit) & (limit > 0)

    def fail(_):
        def report(ok, value):
            # Under vmap both arms of a batched cond may execute.
            if not ok:
                raise ValueError(f"RK4 CFL stability estimate failed (limit={value})")

        jax.debug.callback(report, valid, limit)
        return jnp.nan

    return jax.lax.cond(valid, lambda _: limit, fail, None)


def estimate_linear_timestep(pre: GKPre, params: GKParams) -> jnp.ndarray:
    """Apply the run's safety factor to the cached RK4 modal cap."""
    if pre.linear_dt_limit is None:
        raise ValueError("A full solve requires the stability limit from linear_precompute")
    return params.integration.fac_dtim_est * pre.linear_dt_limit


def initial_timestep(bracket: jnp.ndarray, pre: GKPre) -> jnp.ndarray:
    """Conservative first step, before any stage has been measured.

    The estimate assumes that the linear and frozen bracket frequencies add.
    """
    linear = SQRT8 / pre.linear_dt_limit
    return TARGET * SQRT8 / (linear + bracket)


def next_timestep(dt, load, old_bracket, new_bracket, pre: GKPre) -> jnp.ndarray:
    """Step that puts the fastest measured mode at the target, before the ceilings.

    Args:
        dt: Accepted step.
        load: Largest mode rate of that step relative to the RK4 boundary.
        old_bracket: :func:`advection_bound` of the fields at the start of the step.
        new_bracket: The same bound at its end.
        pre: Precomputed coefficients with the linear limit.
    """
    linear = SQRT8 / pre.linear_dt_limit
    change = (linear + old_bracket) / (linear + new_bracket)
    grown = MAX_GROWTH * dt
    return jnp.minimum(grown, jnp.minimum(grown, TARGET * dt / load) * change)
