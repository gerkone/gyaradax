"""Explicit RK4 time integration of the flux-tube gyrokinetic equation.

The state is the distribution function, ``(nvpar, nmu, ns, nkx, nky)`` for adiabatic
electrons and ``(nsp, nvpar, nmu, ns, nkx, nky)`` for kinetic ones; with ``nlapar``
it is the mixed variable g. Every RK4 stage solves the fields, evaluates the linear
RHS (GKW Terms I, II, IV, V, VII, VIII, X, XI, dissipation and collisions) and, for
nonlinear runs, the ExB bracket (Term III). :func:`gksolve` runs ``n_steps`` steps in
one ``jax.lax.scan``, with a fixed or CFL-adaptive timestep; linear runs renormalise
every ``naverage`` steps and track per-ky growth rates.
"""

import jax
import jax.numpy as jnp

from gyaradax.core.jax_config import enable_x64

enable_x64()

import functools
from typing import Any, Dict, Tuple, Optional

from gyaradax.backends import create_ops
from gyaradax.backends.planning import ExecutionPlan
from gyaradax.backends.ops import SolverOps
from gyaradax.core.params import GKParams
from gyaradax.core.state import GKPre, GKState
from gyaradax.diagnostics.fluxes import get_integrals
from gyaradax.operators.fields import (
    _compute_fields,
    g_to_f,
    sbp_projected_carry,
    sbp_stage_fields,
)
from gyaradax.operators.poisson import calculate_phi
from gyaradax.operators.precompute import linear_precompute
from gyaradax.operators.prepare.species import species_geometry
from gyaradax.operators.sbp_origin import project_origin
from gyaradax.solver.cfl import estimate_linear_timestep, estimate_stage_timestep, estimate_timestep
from gyaradax.solver.stages import run_stages, stage_carry


def default_state(nky: int = 1) -> GKState:
    """State at t = 0 for ``nky`` binormal modes.

    Args:
        nky: Number of binormal modes.

    Returns:
        GKState with unit amplitudes and zero growth rates.
    """
    return GKState(
        time=jnp.array(0.0, dtype=jnp.float64),
        step=jnp.array(0, dtype=jnp.int32),
        accumulated_norm_factor=jnp.ones(nky, dtype=jnp.float64),
        window_start_amp=jnp.ones(nky, dtype=jnp.float64),
        last_growth_rate=jnp.zeros(nky, dtype=jnp.float64),
    )


def mode_amplitude(phi: jnp.ndarray, geometry: Dict[str, jnp.ndarray], eps: float) -> jnp.ndarray:
    """Per-ky amplitude of the potential over the connected kx chain through kx = 0.

    As GKW diagnos_growth_freq.f90, only kx modes with the same ``mode_label`` as
    kx = 0 contribute.

    Args:
        phi: Potential, (ns, nkx, nky).
        geometry: Geometry dict (``ints``, ``mode_label``, ``ixzero``).
        eps: Floor of the squared amplitude.

    Returns:
        Amplitude per ky, (nky,).
    """
    ds = jnp.asarray(geometry["ints"], dtype=jnp.float64)[0]
    mode_label = jnp.asarray(geometry["mode_label"], dtype=jnp.int32)
    ixzero = jnp.asarray(geometry["ixzero"], dtype=jnp.int32)
    chain_mask = mode_label == mode_label[ixzero, :]
    amp2 = ds * jnp.sum(jnp.abs(phi) ** 2 * chain_mask[None, :, :], axis=(0, 1))
    return jnp.sqrt(jnp.maximum(amp2, eps))


def normalize_per_ky(
    df: jnp.ndarray,
    geometry: Dict[str, jnp.ndarray],
    params: GKParams,
    pre: Optional[GKPre] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Scale every connected kx chain of every ky to unit amplitude (linear runs).

    Args:
        df: Distribution function, 5D or 6D.
        geometry: Geometry dict.
        params: Run parameters (``norm_eps``).
        pre: Precomputed coefficients, or None.

    Returns:
        ``(df_normalised, inv, amp)``: the scaled distribution, the per-ky factor
        applied to the kx = 0 chain and the per-ky amplitude before scaling.
    """
    phi = calculate_phi(geometry, df, params=params, pre=pre)
    # per-ky amplitude over the kx=0 chain (GKW diagnos_growth_freq convention);
    # returned for the growth-rate bookkeeping in advance_state, so gamma is unchanged
    amp_per_ky = mode_amplitude(phi, geometry, params.norm_eps)
    active = amp_per_ky > jnp.sqrt(params.norm_eps)
    inv = jnp.where(active, 1.0 / amp_per_ky, 1.0)
    # normalize EACH connected-kx chain to unit amplitude, not just the kx=0 chain.
    # each ky holds ikxspace independent eigenmode chains; pinning only kx=0 lets the
    # other chains grow/decay freely, so the full |phi(ky)|^2 collapses onto one mode
    # over long runs. per-chain norm keeps the spectrum flat (matches GKW).
    ds = jnp.asarray(geometry["ints"], dtype=jnp.float64)[0]
    mode_label = jnp.asarray(geometry["mode_label"], dtype=jnp.int32)  # (nkx, nky)
    pxy = ds * jnp.sum(jnp.abs(phi) ** 2, axis=0)  # (nkx, nky) power per mode, summed over s
    same = (mode_label[:, None, :] == mode_label[None, :, :]).astype(pxy.dtype)  # (nkx,nkx,nky)
    chain_amp = jnp.sqrt(jnp.maximum(jnp.einsum("ijk,jk->ik", same, pxy), params.norm_eps))
    active_xy = chain_amp > jnp.sqrt(params.norm_eps)
    inv_xy = jnp.where(active_xy, 1.0 / chain_amp, 1.0)  # (nkx, nky), per-chain factor
    if params.constrained_origin:
        zonal = jnp.abs(geometry["krho"]) < 1e-10
        origin = (geometry["kxrh"][:, None] == 0) & zonal
        inv_xy = jnp.where(origin, 1, inv_xy)
        inv = jnp.where(jnp.any(origin, axis=0), 1, inv)
    inv_shape = (1,) * (df.ndim - 2) + inv_xy.shape
    return df * jnp.reshape(inv_xy, inv_shape), inv, amp_per_ky


def advance_state(
    state: GKState,
    params: GKParams,
    is_window_end: jnp.ndarray,
    per_mode_amp: jnp.ndarray,
    per_mode_norm_fac: jnp.ndarray,
    dt_used: Optional[jnp.ndarray] = None,
) -> GKState:
    """Advance time and step and update the per-ky growth rate of the current window.

    The growth rate is ``log(amp / window_start_amp) / t_window``; at a window end
    the start amplitude resets to the amplitude after normalisation.

    Args:
        state: State before the step.
        params: Run parameters (``dt``, ``naverage``, ``norm_eps``).
        is_window_end: Whether this step ends a ``naverage`` window.
        per_mode_amp: Per-ky amplitude after the step.
        per_mode_norm_fac: Per-ky normalisation factor applied at the window end.
        dt_used: Timestep of the step; ``params.dt`` when None.

    Returns:
        The new GKState.
    """
    dt = dt_used if dt_used is not None else jnp.array(params.dt, dtype=jnp.float64)
    new_step = state.step + jnp.array(1, dtype=jnp.int32)
    new_time = state.time + dt
    valid_growth = jnp.logical_and(
        state.window_start_amp > params.norm_eps, per_mode_amp > params.norm_eps
    )
    steps_in_window = jnp.mod(new_step - 1, params.naverage) + 1
    growth_dt = dt * steps_in_window
    growth_rate = jnp.where(
        valid_growth,
        jnp.log(per_mode_amp / state.window_start_amp) / growth_dt,
        state.last_growth_rate,
    )
    # post-normalization amplitude: linear → amp*(1/amp)=1, nonlinear → amp*1=amp
    new_window_start_amp = jnp.where(
        is_window_end, per_mode_amp * per_mode_norm_fac, state.window_start_amp
    )
    return GKState(
        time=new_time,
        step=new_step,
        accumulated_norm_factor=state.accumulated_norm_factor * per_mode_norm_fac,
        window_start_amp=new_window_start_amp,
        last_growth_rate=growth_rate,
    )


def gkstep_single(
    prev_df: jnp.ndarray,
    geometry: Dict[str, jnp.ndarray],
    params: GKParams,
    state: GKState,
    pre: GKPre,
    ops: Optional[SolverOps] = None,
    dt_override: Optional[jnp.ndarray] = None,
) -> Tuple[
    jnp.ndarray,
    Tuple[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]],
    GKState,
]:
    """One RK4 step.

    The four stages use a running sum. Nonlinear runs also return
    the CFL estimate ``2 / m``, with ``m`` the largest over the four stages of
    ``max|grad phi|`` and ``2 vthrat_max vpar_max max|grad A_par|``. Linear runs
    renormalise at the end of every ``naverage`` window.

    Args:
        prev_df: Distribution (mixed variable g with ``nlapar``).
        geometry: Geometry dict.
        params: Run parameters.
        state: State at the start of the step.
        pre: Precomputed coefficients.
        ops: Backend operations; built from ``params`` when None.
        dt_override: Timestep to use instead of ``params.dt``.

    Returns:
        ``(next_df, (phi, (0, 0, dt_nl_estimate)), next_state)``.
    """
    if ops is None:
        ops = create_ops(pre, params)

    dt = dt_override if dt_override is not None else jnp.array(params.dt, dtype=jnp.float64)

    carry = stage_carry(prev_df, params, pre)
    next_df, out, next_state, _ = _rk_step(
        prev_df, geometry, params, state, pre, ops, dt, carry, ops.plan(prev_df, params, pre)
    )
    return next_df, out, next_state


def _rk_step(prev_df, geometry, params, state, pre, ops, dt, carry, plan):
    """Advance the distribution and its private scan carry in lockstep."""

    stages = run_stages(prev_df, geometry, params, pre, ops, dt, carry, plan)
    next_df_raw, final_carry = stages.df, stages.carry

    if not params.adiabatic_electrons and pre.origin is not None:
        next_df_raw = project_origin(next_df_raw, params, pre.origin)
        if final_carry is not None:
            final_carry = sbp_projected_carry(next_df_raw, params, pre, final_carry)

    substage_dt_est = estimate_stage_timestep(stages.fields, pre, params)

    new_step = state.step + jnp.array(1, dtype=jnp.int32)
    is_window_end = jnp.equal(jnp.mod(new_step, params.naverage), 0)

    def final_fields(x, sums=None):
        if sums is None:
            sums = stage_carry(x, params, pre)
        if sums is None:
            phi, _, _ = ops.compute_fields(x, geometry, params, pre, strategy=plan.fields)
        else:
            phi = sbp_stage_fields(x, params, pre, sums)[1][0]
        return phi, sums

    def unscaled(x):
        phi, sums = final_fields(x, final_carry)
        amp = mode_amplitude(phi, geometry, params.norm_eps)
        return x, jnp.ones_like(state.accumulated_norm_factor), amp, phi, sums

    def normalized(x):
        # Record the pre-normalization amplitude for growth rates, but carry
        # only contractions of the state actually passed to the next RK step.
        x, factor, amp = normalize_per_ky(x, geometry, params, pre=pre)
        phi, sums = final_fields(x)
        return x, factor, amp, phi, sums

    if params.non_linear or params.disable_per_ky_norm:
        result = unscaled(next_df_raw)
    else:
        result = jax.lax.cond(is_window_end, normalized, unscaled, next_df_raw)
    next_df, norm_factor, current_amp, phi, next_carry = result

    z = jnp.array(0.0, dtype=jnp.float64)
    next_state = advance_state(state, params, is_window_end, current_amp, norm_factor, dt_used=dt)
    return next_df, (phi, (z, z, substage_dt_est)), next_state, next_carry


def gksolve(
    df: jnp.ndarray,
    geometry: Dict[str, jnp.ndarray],
    params: GKParams,
    state: GKState,
    n_steps: int = 1,
    pre: Optional[GKPre] = None,
    return_dt_info: bool = False,
) -> (
    Tuple[jnp.ndarray, Tuple[jnp.ndarray, Any], GKState]
    | Tuple[jnp.ndarray, Tuple[jnp.ndarray, Any], GKState, Dict[str, Any]]
):
    """Advance ``n_steps`` RK4 steps in one jitted ``jax.lax.scan``.

    With ``adaptive_dt`` (nonlinear runs) each step uses the CFL estimate of the
    previous one: the minimum of the nonlinear estimate times ``fac_dtim_nl``, the
    linear estimate and ``params.dt``, growing by at most 5 % per step. Otherwise
    the step is ``params.dt``, reduced to the linear stability estimate when it is
    larger (as GKW does). Fields and fluxes are computed from the physical f.

    Args:
        df: Initial distribution, 5D or 6D.
        geometry: Geometry dict.
        params: Run parameters.
        state: Initial state.
        n_steps: Number of steps (static).
        pre: Precomputed coefficients; built with ``linear_precompute`` when None.
        return_dt_info: Also return the per-step ``dt_used``, ``dt_nl``, ``dt_lin``
            arrays and the scalar ``dt_input``.

    Returns:
        ``(df, (phi, fluxes), state)``, plus the ``dt_info`` dict when requested.
    """
    if pre is None:
        pre = linear_precompute(geometry, params)
    return advance(df, geometry, params, state, n_steps, pre, return_dt_info)


def advance(df, geometry, params, state, n_steps, coefficients, return_dt_info, plan=None):
    """Project once per block. A prepared solver supplies bound ops and a static plan."""
    pre = coefficients if plan is None else coefficients.pre
    origin = pre.origin
    if origin is not None:
        df = project_origin(df, params, origin)
    return _gksolve(df, geometry, params, state, n_steps, coefficients, return_dt_info, plan)


@functools.partial(jax.jit, static_argnames=("n_steps", "return_dt_info", "plan"))
def _gksolve(
    df: jnp.ndarray,
    geometry: Dict[str, jnp.ndarray],
    params: GKParams,
    state: GKState,
    n_steps: int,
    coefficients: GKPre | SolverOps,
    return_dt_info: bool,
    plan: ExecutionPlan | None,
) -> (
    Tuple[jnp.ndarray, Tuple[jnp.ndarray, Any], GKState]
    | Tuple[jnp.ndarray, Tuple[jnp.ndarray, Any], GKState, Dict[str, Any]]
):
    if isinstance(coefficients, GKPre):
        geometry = species_geometry(geometry, params)
        ops = create_ops(coefficients, params)
        plan = ops.plan(df, params, coefficients)
    else:
        ops = coefficients
        assert plan is not None
    pre = ops.pre

    dt_input_scalar = jnp.array(params.dt, dtype=jnp.float64)

    initial_carry = stage_carry(df, params, pre)
    dt_lin = estimate_linear_timestep(pre, params)
    if params.adaptive_dt and params.non_linear:
        # adaptive CFL path: carry dt as part of scan state
        dt_input = dt_input_scalar
        cfl_safety = jnp.array(params.fac_dtim_nl, dtype=jnp.float64)

        def _scan_body(carry, _):
            curr_df, curr_state, curr_dt, sums = carry
            next_df, out, next_state, sums = _rk_step(
                curr_df, geometry, params, curr_state, pre, ops, curr_dt, sums, plan
            )
            # inline substage CFL from gkstep_single + linear CFL
            substage_dt = out[1][2]
            dt_nl = jnp.minimum(cfl_safety * substage_dt, dt_input)
            dt_cfl = jnp.minimum(dt_nl, dt_lin)
            # Ramp-up rule: dt grows at most by 5% per step
            ramp_up = jnp.minimum(curr_dt * 1.05, dt_input)
            next_dt = jnp.where(dt_cfl < curr_dt, dt_cfl, jnp.minimum(dt_cfl, ramp_up))
            dt_info_step = jnp.stack([curr_dt, dt_nl, dt_lin])
            return (next_df, next_state, next_dt, sums), dt_info_step

        # init_dt must reflect the CURRENT NL amplitude, not just params.dt,
        # to avoid resetting dt at every block boundary when gksolve is called
        # in a block loop with growing NL fields (blow-up observed at β=0.01).
        if initial_carry is None:
            phi_init, apar_init, _ = ops.compute_fields(
                df, geometry, params, pre, strategy=plan.fields
            )
        else:
            phi_init, apar_init, _ = sbp_stage_fields(df, params, pre, initial_carry)[1]
        init_dt = estimate_timestep(phi_init, pre, dt_input, params, apar=apar_init)
        (final_df, final_state, _, _), dt_stack = jax.lax.scan(
            _scan_body, (df, state, init_dt, initial_carry), None, length=n_steps
        )
        # dt_stack shape: (n_steps, 3) -> split into named arrays
        dt_info = {
            "dt_used": dt_stack[:, 0],
            "dt_nl": dt_stack[:, 1],
            "dt_lin": dt_stack[:, 2],
            "dt_input": dt_input_scalar,
        }
    else:
        # fixed dt path, capped at the linear stability estimate (GKW linear_terms.f90:318)
        dt_fixed = jnp.minimum(dt_input_scalar, dt_lin)

        def _scan_body_fixed(carry, _):
            curr_df, curr_state, sums = carry
            next_df, _, next_state, sums = _rk_step(
                curr_df, geometry, params, curr_state, pre, ops, dt_fixed, sums, plan
            )
            return (next_df, next_state, sums), None

        (final_df, final_state, _), _ = jax.lax.scan(
            _scan_body_fixed, (df, state, initial_carry), None, length=n_steps
        )
        dt_info = {
            "dt_used": jnp.full((n_steps,), dt_fixed, dtype=jnp.float64),
            "dt_nl": jnp.zeros((n_steps,), dtype=jnp.float64),
            "dt_lin": jnp.full((n_steps,), dt_lin, dtype=jnp.float64),
            "dt_input": dt_input_scalar,
        }

    # diagnostics use the physical distribution f, not the evolved mixed variable g
    # (GKW diagnos_fluxes_vspace.F90:444 applies get_f_from_g before fluxes/fields)
    diag_df = final_df
    if params.nlapar:
        _, apar_final, _ = _compute_fields(final_df, geometry, params, pre)
        diag_df = g_to_f(final_df, apar_final, params, pre)

    phi, fluxes = get_integrals(
        diag_df,
        geometry,
        params=params,
        pre=pre,
        adiabatic_electrons=params.adiabatic_electrons,
    )
    if return_dt_info:
        return final_df, (phi, fluxes), final_state, dt_info
    return final_df, (phi, fluxes), final_state
