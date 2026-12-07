"""Adaptive CFL and timestep estimates for gyrokinetic solves."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import jax
import jax.numpy as jnp

from gyaradax.core.constants import EPS
from gyaradax.core.jax_config import enable_x64
from gyaradax.core.state import GKPre, Precompute
from gyaradax.operators.precompute import pack_half_spectrum_gather
from gyaradax.solver.krylov import arnoldi_factory, restart_basis, slice_ky_geometry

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


def _rk4_crossings(values):
    """First exit of the classical RK4 stability region on each modal ray."""
    magnitude = jnp.abs(values)
    # A numerically neutral mode can acquire either sign of roundoff in Re(lambda).
    damped = values.real <= 64 * jnp.finfo(values.real.dtype).eps * magnitude
    ray = (jnp.minimum(values.real, 0) + 1j * values.imag) / jnp.where(magnitude > 0, magnitude, 1)

    def bisect(_, bracket):
        lo, hi = bracket
        mid = (lo + hi) / 2
        z = mid * ray
        stable = jnp.abs(1 + z * (1 + z * (0.5 + z * (1 / 6 + z / 24)))) <= 1
        return jnp.where(stable, mid, lo), jnp.where(stable, hi, mid)

    # Every left-half-plane ray has its first positive crossing in [2.5, 3.1].
    lo, _ = jax.lax.fori_loop(
        0, 40, bisect, (jnp.full_like(magnitude, 2.5), jnp.full_like(magnitude, 3.1))
    )
    limits = jnp.where(damped & (magnitude > 0), lo / magnitude, jnp.inf)
    return jnp.where(jnp.isfinite(magnitude), limits, jnp.nan)


class _RitzSearch(NamedTuple):
    basis: jax.Array
    hessenberg: jax.Array
    vectors: jax.Array
    value: jax.Array
    limit: jax.Array
    residual: jax.Array
    restarts: int


def _block_limit(matvec, shape, key, refine, *, retained=4, max_restarts=32):
    """Rank Ritz pairs by their RK4 crossing and converge the limiting pair."""
    n = math.prod(shape)
    m = min(32, n)
    keep = min(retained, m - 1)
    dtype = jnp.complex128
    start = jax.random.normal(key, (n,), dtype=dtype)
    V = jnp.zeros((m + 1, n), dtype).at[0].set(start / jnp.linalg.norm(start))
    H = jnp.zeros((m + 1, m), dtype)

    def apply(v):
        return matvec(v.reshape(shape)).reshape(n)

    def analyze(V, H, count):
        values, vectors = jnp.linalg.eig(H[:-1])
        limits = _rk4_crossings(values)
        indices = jnp.argsort(limits)
        i = indices[0]
        residual = jnp.abs(H[-1, -1] * vectors[-1, i]) / jnp.maximum(jnp.abs(values[i]), 1e-300)
        limit = jnp.where(jnp.any(jnp.isnan(limits)), jnp.nan, limits[i])
        return _RitzSearch(
            V,
            H,
            vectors[:, indices[: max(1, keep)]],
            values[i],
            limit,
            jnp.where(jnp.isinf(limit), 0.0, residual),
            count,
        )

    V, H = arnoldi_factory(apply, m, dtype)(V, H)
    state = analyze(V, H, 0)
    if not refine:
        return state.limit, state.residual

    if keep:

        def restart(state):
            V, H = restart_basis(state.basis, state.hessenberg, state.vectors)
            V, H = arnoldi_factory(apply, m, dtype, keep)(V, H)
            return analyze(V, H, state.restarts + 1)

        state = jax.lax.while_loop(
            lambda s: (s.residual > 1e-7) & (s.restarts < max_restarts), restart, state
        )
    mode = state.vectors[:, 0] @ state.basis[:-1]
    direct = jnp.linalg.norm(apply(mode) - state.value * mode)
    relative = direct / jnp.maximum(jnp.abs(state.value) * jnp.linalg.norm(mode), 1e-300)
    return state.limit, jnp.where(jnp.isinf(state.limit), 0.0, relative)


@jax.jit
def linear_stability_limit(geometry, params, pre):
    """Estimate the RK4 crossing of the coupled stage before applying the safety factor."""
    from gyaradax.backends import create_ops
    from gyaradax.operators.precompute import _linear_coefficients
    from gyaradax.sharding import build_mesh

    # Treat adaptive step selection as discrete control in differentiated runs.
    geometry, params, pre = jax.tree.map(jax.lax.stop_gradient, (geometry, params, pre))
    shape = jnp.broadcast_shapes(pre["fmaxwl"].shape, pre["bessel"].shape)
    nky = shape[-1]

    def search(iky, refine):
        if nky == 1:
            block, coeff = geometry, pre
        else:
            block = slice_ky_geometry(geometry, iky)
            # Keep grid topology concrete while mapping over ky under jit.
            block.update({k: pre[k] for k in ("ixzero", "dvp", "sgr_dist")})
            coeff = _linear_coefficients(block, params)
        ops = create_ops(coeff, params.backend, mesh=build_mesh(params))
        key = jax.random.fold_in(jax.random.key(int(refine)), iky)

        def apply(x):
            return ops.linear_stage(x, block, params, coeff)[0]

        block_shape = shape[:-1] + (1,)
        limit, residual = _block_limit(apply, block_shape, key, refine)
        if refine and math.prod(block_shape) > 32:
            # Clustered modes can be lost when a restart retains only four
            # Ritz vectors. Retry with half the window and the same memory bound.
            limit, residual = jax.lax.cond(
                residual > 1e-6,
                lambda: _block_limit(apply, block_shape, key, True, retained=16, max_restarts=64),
                lambda: (limit, residual),
            )
        return limit, residual

    indices = jnp.arange(nky)
    if nky == 1:
        limit, residual = search(0, True)
    else:
        screened, _ = jax.lax.map(lambda i: search(i, False), indices)
        cutoff = 1.2 * jnp.min(screened)

        def refine(i):
            return jax.lax.cond(
                screened[i] <= cutoff, lambda: search(i, True), lambda: (jnp.inf, 0.0)
            )

        limits, residuals = jax.lax.map(refine, indices)
        limit, residual = jnp.min(limits), jnp.max(residuals)
        limit = jnp.where(jnp.any(jnp.isnan(screened)), jnp.nan, limit)

    valid = (residual <= 1e-6) & (limit > 0)

    def fail(_):
        def report(ok, error):
            # Under vmap both arms of a batched cond may execute.
            if not ok:
                raise ValueError(f"RK4 CFL eigenvalue search failed (relative residual {error})")

        jax.debug.callback(report, valid, residual)
        return jnp.nan

    return jax.lax.cond(valid, lambda _: limit, fail, None)


def estimate_linear_timestep(pre: GKPre, params: "GKParams") -> jnp.ndarray:
    """Apply the run's safety factor to the cached RK4 crossing."""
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
