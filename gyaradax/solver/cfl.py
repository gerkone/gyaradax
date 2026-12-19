"""Adaptive CFL and timestep estimates for gyrokinetic solves."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp

from gyaradax.core.constants import EPS
from gyaradax.core.jax_config import enable_x64
from gyaradax.core.state import GKPre
from gyaradax.operators.precompute import pack_half_spectrum_gather
from gyaradax.solver.filtered_probe import block_stability_limit
from gyaradax.solver.krylov import slice_ky_geometry

if TYPE_CHECKING:
    from gyaradax.core.params import GKParams
    from gyaradax.solver.stages import StageFields


enable_x64()


def _gradient_maximum(pre: GKPre):
    """Prepare FFT scale factors once for all fields in a CFL estimate."""
    mrad = cast(int, pre.spectral.mrad)
    mphi = cast(int, pre.spectral.mphi)
    mphiw3 = cast(int, pre.spectral.mphiw3)
    jind = pre.spectral.jind
    kx, ky = pre.grid.kx_b.reshape(-1, 1), pre.grid.ky_b.reshape(-1)
    ycorr = mrad * mrad * mphi * pre.spectral.lxinv
    xcorr = mrad * mphi * mphi * pre.spectral.lyinv

    def _max_grad_per_s(field_s):
        grad_y_k = 1j * ky * field_s
        grad_x_k = 1j * kx * field_s

        def _to_real(spec):
            return jnp.fft.irfft2(
                pack_half_spectrum_gather(spec[None, None, :, :], jind, mrad, mphiw3),
                s=(mrad, mphi),
                axes=(-2, -1),
                norm="backward",
            )

        max_y = jnp.max(jnp.abs(_to_real(grad_y_k))) * ycorr
        max_x = jnp.max(jnp.abs(_to_real(grad_x_k))) * xcorr
        return jnp.maximum(max_y, max_x)

    def max_grad(field):
        return jnp.max(jax.vmap(_max_grad_per_s)(field))

    return max_grad


def estimate_stage_timestep(
    fields: tuple[StageFields, StageFields, StageFields, StageFields],
    pre: GKPre,
    params: GKParams,
) -> jnp.ndarray:
    """Raw nonlinear CFL limit over the four stages (GKW non_linear_terms.F90:1538)."""
    if not params.physics.non_linear:
        return jnp.array(1e10, dtype=jnp.float64)

    max_grad = _gradient_maximum(pre)
    a, b, c, d = fields
    mg_phi = jnp.maximum(
        jnp.maximum(max_grad(a.phi), max_grad(b.phi)),
        jnp.maximum(max_grad(c.phi), max_grad(d.phi)),
    )
    mg_apar = jnp.array(0.0, dtype=jnp.float64)
    if params.physics.nlapar:
        vthrat_max = pre.grid.vthrat_max
        apar_fac = 2.0 * vthrat_max * pre.grid.vpmax
        grads = [max_grad(f.apar) * apar_fac for f in fields if f.apar is not None]
        if grads:
            mg_apar = jnp.maximum(mg_apar, jnp.stack(grads).max())
    mg_total = jnp.maximum(mg_phi, mg_apar)
    return jnp.where(mg_total > EPS, 2.0 / mg_total, jnp.array(1e10, dtype=jnp.float64))


def estimate_nl_timestep(
    phi: jnp.ndarray,
    pre: GKPre,
    dt_input: Any,
    safety_factor: Any = 0.95,
    apar: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Nonlinear CFL timestep from the largest ExB velocity.

    Computes ``max|grad(phi)|`` and, with ``apar``, ``2 vthrat_max vpmax max|grad A_par|`` in
    real space, as GKW non_linear_terms.F90:1530-1800. The y/x factors absorb the
    FFTW normalisation, so the result matches GKW's ``max|ar| mrad lxinv``.

    Args:
        phi: Potential, (ns, nkx, nky).
        pre: Precomputed coefficients (FFT sizes and wavenumbers).
        dt_input: Upper bound on the timestep.
        safety_factor: Factor on the CFL estimate.
        apar: Parallel vector potential, or None.

    Returns:
        The timestep, at most ``dt_input``.
    """
    max_grad = _gradient_maximum(pre)
    max_value = max_grad(phi)

    # em: 2*vthrat_max * max|grad(apar)| * vpmax (non_linear_terms.F90:1241,1790)
    if apar is not None:
        vpmax = jnp.asarray(pre.grid.vpmax, dtype=jnp.float64)
        vthrat_max = jnp.asarray(pre.grid.vthrat_max, dtype=jnp.float64)
        max_grad_apar = max_grad(apar)
        max_value = jnp.maximum(max_value, 2.0 * vthrat_max * max_grad_apar * vpmax)

    dt_est = jnp.where(
        max_value > EPS,
        jnp.asarray(safety_factor, dtype=jnp.float64) * 2.0 / max_value,
        jnp.asarray(dt_input, dtype=jnp.float64),
    )
    return jnp.minimum(dt_est, jnp.asarray(dt_input, dtype=jnp.float64))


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


def estimate_linear_timestep(pre: GKPre, params: "GKParams") -> jnp.ndarray:
    """Apply the run's safety factor to the cached RK4 modal cap."""
    if pre.linear_dt_limit is None:
        raise ValueError("A full solve requires the stability limit from linear_precompute")
    return params.integration.fac_dtim_est * pre.linear_dt_limit


def estimate_timestep(
    phi: jnp.ndarray,
    pre: GKPre,
    dt_input: float | jax.Array,
    params: "GKParams",
    apar: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Combined CFL timestep: the smaller of the nonlinear and the linear estimate.

    Args:
        phi: Potential, (ns, nkx, nky).
        pre: Precomputed coefficients.
        dt_input: Upper bound on the timestep.
        params: Run parameters with the linear and nonlinear safety factors.
        apar: Parallel vector potential, or None.

    Returns:
        The timestep.
    """
    dt_nl = estimate_nl_timestep(phi, pre, dt_input, params.integration.fac_dtim_nl, apar=apar)
    return jnp.minimum(dt_nl, estimate_linear_timestep(pre, params))
