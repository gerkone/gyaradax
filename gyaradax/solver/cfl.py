"""Adaptive CFL and timestep estimates for gyrokinetic solves."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp

from gyaradax.core.constants import EPS
from gyaradax.core.jax_config import enable_x64
from gyaradax.core.state import GKPre, Precompute
from gyaradax.operators.precompute import pack_half_spectrum_gather
from gyaradax.solver.filtered_probe import block_stability_limit
from gyaradax.solver.krylov import slice_ky_geometry

if TYPE_CHECKING:
    from gyaradax.core.params import GKParams


enable_x64()


def estimate_nl_timestep(
    phi: jnp.ndarray,
    pre: Precompute,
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
    mrad = cast(int, pre["nl_mrad"])
    mphi = cast(int, pre["nl_mphi"])
    mphiw3 = cast(int, pre["nl_mphiw3"])
    jind = pre["nl_jind"]
    kx2d, ky2d = pre["nl_kx2d"], pre["nl_ky2d"]
    ycorr = mrad * mrad * mphi * pre["nl_lxinv"]
    xcorr = mrad * mphi * mphi * pre["nl_lyinv"]

    def _max_grad_per_s(field_s):
        grad_y_k = 1j * ky2d * field_s
        grad_x_k = 1j * kx2d * field_s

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

    max_value = jnp.max(jax.vmap(_max_grad_per_s)(phi))

    # em: 2*vthrat_max * max|grad(apar)| * vpmax (non_linear_terms.F90:1241,1790)
    if apar is not None:
        vpmax = jnp.asarray(pre.get("vpmax", 3.0), dtype=jnp.float64)
        vthrat_max = jnp.asarray(pre.get("vthrat_max", 1.0), dtype=jnp.float64)
        max_grad_apar = jnp.max(jax.vmap(_max_grad_per_s)(apar))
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
    from gyaradax.sharding import build_mesh

    # Treat adaptive step selection as discrete control in differentiated runs.
    geometry, params, pre = jax.tree.map(jax.lax.stop_gradient, (geometry, params, pre))
    shape = jnp.broadcast_shapes(pre["fmaxwl"].shape, pre["bessel"].shape)
    nky = shape[-1]

    def estimate(iky):
        if nky == 1:
            block, coeff = geometry, pre
        else:
            block = slice_ky_geometry(geometry, iky)
            # Keep grid topology concrete while mapping over ky under jit.
            block.update({k: pre[k] for k in ("ixzero", "dvp", "sgr_dist")})
            coeff = _linear_coefficients(block, params)
            if "sbp" in pre:
                from gyaradax.operators.sbp_parallel import slice_sbp_ky

                coeff = GKPre({**dict(coeff.items()), "sbp": slice_sbp_ky(pre["sbp"], iky)})
        ops = create_ops(coeff, params.backend, mesh=build_mesh(params))

        def apply(x):
            return ops.linear_stage(x, block, params, coeff)[0]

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
    return params.fac_dtim_est * pre["linear_dt_limit"]


def estimate_timestep(
    phi: jnp.ndarray,
    pre: GKPre,
    dt_input: float,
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
    dt_nl = estimate_nl_timestep(phi, pre, dt_input, params.fac_dtim_nl, apar=apar)
    return jnp.minimum(dt_nl, estimate_linear_timestep(pre, params))
