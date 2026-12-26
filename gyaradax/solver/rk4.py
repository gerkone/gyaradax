"""Explicit RK4 time integration of the flux-tube gyrokinetic equation.

The state is the distribution function, ``(nvpar, nmu, ns, nkx, nky)`` for adiabatic
electrons and ``(nsp, nvpar, nmu, ns, nkx, nky)`` for kinetic ones; with ``nlapar``
it is the mixed variable g. Every RK4 stage solves the fields, evaluates the linear
RHS (GKW Terms I, II, IV, V, VII, VIII, X, XI, dissipation and collisions) and, for
nonlinear runs, the ExB bracket (Term III). :func:`gksolve` runs ``n_steps`` steps in
one ``jax.lax.scan``, with a fixed or CFL-adaptive timestep; linear runs renormalise
every ``naverage`` steps and track per-ky growth rates.
"""

import functools
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
from jax.custom_derivatives import SymbolicZero

from gyaradax.backends import create_ops
from gyaradax.backends.ops import SolverOps
from gyaradax.backends.planning import ExecutionPlan
from gyaradax.core.params import GKParams
from gyaradax.core.state import GKPre, GKState
from gyaradax.diagnostics.fluxes import state_integrals
from gyaradax.operators.fields import (
    sbp_projected_carry,
    sbp_stage_fields,
)
from gyaradax.operators.poisson import calculate_phi
from gyaradax.operators.precompute import linear_precompute
from gyaradax.operators.prepare.species import species_geometry
from gyaradax.operators.sbp_origin import project_origin
from gyaradax.sharding import distributed
from gyaradax.solver.cfl import (
    advection_bound,
    estimate_linear_timestep,
    initial_timestep,
    next_timestep,
)
from gyaradax.solver.stability import (
    MAX_GAIN,
    TARGET,
    drive_power,
    free_energy_metric,
    step_damping,
    step_work,
)
from gyaradax.solver.stages import StageFields, first_stages, last_stage, stage_carry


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
        window_elapsed=jnp.array(0.0, dtype=jnp.float64),
        last_growth_rate=jnp.zeros(nky, dtype=jnp.float64),
        next_dt=jnp.array(0.0, dtype=jnp.float64),
    )


def mode_amplitude(phi: jnp.ndarray, geometry: dict[str, jnp.ndarray], eps: float) -> jnp.ndarray:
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
    geometry: dict[str, jnp.ndarray],
    params: GKParams,
    pre: GKPre | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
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
    amp_per_ky = mode_amplitude(phi, geometry, params.integration.norm_eps)
    active = amp_per_ky > jnp.sqrt(params.integration.norm_eps)
    inv = jnp.where(active, 1.0 / amp_per_ky, 1.0)
    # normalize EACH connected-kx chain to unit amplitude, not just the kx=0 chain.
    # each ky holds ikxspace independent eigenmode chains; pinning only kx=0 lets the
    # other chains grow/decay freely, so the full |phi(ky)|^2 collapses onto one mode
    # over long runs. per-chain norm keeps the spectrum flat (matches GKW).
    ds = jnp.asarray(geometry["ints"], dtype=jnp.float64)[0]
    mode_label = jnp.asarray(geometry["mode_label"], dtype=jnp.int32)  # (nkx, nky)
    pxy = ds * jnp.sum(jnp.abs(phi) ** 2, axis=0)  # (nkx, nky) power per mode, summed over s
    same = (mode_label[:, None, :] == mode_label[None, :, :]).astype(pxy.dtype)  # (nkx,nkx,nky)
    chain_amp = jnp.sqrt(
        jnp.maximum(jnp.einsum("ijk,jk->ik", same, pxy), params.integration.norm_eps)
    )
    active_xy = chain_amp > jnp.sqrt(params.integration.norm_eps)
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
    dt_used: jnp.ndarray,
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
        dt_used: Timestep used for this step.

    Returns:
        The new GKState.
    """
    new_step = state.step + jnp.array(1, dtype=jnp.int32)
    new_time = state.time + dt_used
    valid_growth = jnp.logical_and(
        state.window_start_amp > params.integration.norm_eps,
        per_mode_amp > params.integration.norm_eps,
    )
    growth_dt = state.window_elapsed + dt_used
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
        window_elapsed=jnp.where(is_window_end, 0.0, growth_dt),
        last_growth_rate=growth_rate,
        next_dt=state.next_dt,
    )


def gkstep_single(
    prev_df: jnp.ndarray,
    geometry: dict[str, jnp.ndarray],
    params: GKParams,
    state: GKState,
    ops: SolverOps,
    dt_override: jnp.ndarray | None = None,
) -> tuple[
    jnp.ndarray,
    tuple[jnp.ndarray, jnp.ndarray],
    GKState,
]:
    """One RK4 step.

    Nonlinear runs return the RK4 stability limit measured from the four stages.
    Linear runs renormalise at the end of each averaging window.

    Args:
        prev_df: Distribution (mixed variable g with ``nlapar``).
        geometry: Geometry dict.
        params: Run parameters.
        state: State at the start of the step.
        ops: Backend operations bound to the stage coefficients.
        dt_override: Timestep to use instead of ``params.dt``.

    Returns:
        ``(next_df, (phi, dt_edge), next_state)``; the limit ``dt_edge`` is infinite for
        linear runs and when no mode is fast enough to be measured.
    """
    dt = (
        dt_override
        if dt_override is not None
        else jnp.array(params.integration.dt, dtype=jnp.float64)
    )

    pre = ops.pre
    carry = stage_carry(prev_df, params, pre)
    plan = ops.plan(prev_df, params)
    metric = free_energy_metric(geometry, params, pre) if params.physics.non_linear else None
    start = first_stages(prev_df, geometry, params, ops, dt, carry, plan, metric)
    next_df, fields, next_state, _ = _finish_step(start, geometry, params, state, ops, dt, plan)
    edge = jnp.array(jnp.inf, dtype=jnp.float64)
    if metric is not None:
        edge = dt / _measured_work(start, params).load
    return next_df, (fields.phi, edge), next_state


def _measured_work(start, params):
    return step_work(start.sums, jax.lax.stop_gradient(start.fields), params)


def _rk_step(prev_df, geometry, params, state, ops, dt, carry, plan):
    """Advance the distribution and its private scan carry in lockstep."""
    start = first_stages(prev_df, geometry, params, ops, dt, carry, plan)
    return _finish_step(start, geometry, params, state, ops, dt, plan)


def _finish_step(start, geometry, params, state, ops, dt, plan):
    """Apply the fourth stage and return the end state, its fields, time state and carry."""
    pre = ops.pre
    next_df_raw, final_carry = last_stage(start, geometry, params, ops, dt, plan)

    if not params.physics.adiabatic_electrons and pre.origin is not None:
        next_df_raw = project_origin(next_df_raw, params, pre.origin)
        if final_carry is not None:
            final_carry = sbp_projected_carry(next_df_raw, params, pre, final_carry)

    new_step = state.step + jnp.array(1, dtype=jnp.int32)
    is_window_end = jnp.equal(jnp.mod(new_step, params.integration.naverage), 0)

    def final_fields(x, sums=None):
        if sums is None:
            sums = stage_carry(x, params, pre)
        if sums is None:
            fields = ops.compute_fields(x, geometry, params, strategy=plan.fields)
        else:
            fields = sbp_stage_fields(x, params, pre, sums)[1]
        return StageFields(*fields), sums

    def unscaled(x):
        fields, sums = final_fields(x, final_carry)
        amp = mode_amplitude(fields.phi, geometry, params.integration.norm_eps)
        return x, jnp.ones_like(state.accumulated_norm_factor), amp, fields, sums

    def normalized(x):
        # Record the pre-normalization amplitude for growth rates, but carry
        # only contractions of the state actually passed to the next RK step.
        x, factor, amp = normalize_per_ky(x, geometry, params, pre=pre)
        fields, sums = final_fields(x)
        return x, factor, amp, fields, sums

    if params.physics.non_linear or params.integration.disable_per_ky_norm:
        result = unscaled(next_df_raw)
    else:
        result = jax.lax.cond(is_window_end, normalized, unscaled, next_df_raw)
    next_df, norm_factor, current_amp, fields, next_carry = result

    next_state = advance_state(state, params, is_window_end, current_amp, norm_factor, dt_used=dt)
    return next_df, fields, next_state, next_carry


def _when(report, value):
    """Evaluate a diagnostic only where ``report`` is set, NaN elsewhere."""
    nan = jnp.float64(jnp.nan)
    if report is None:
        return nan

    def evaluate():
        # without a barrier xla turns a branch of reductions into a select
        return jax.lax.optimization_barrier(jax.lax.stop_gradient(value()))

    return jax.lax.cond(report, evaluate, lambda: nan)


def _trial(carry, geometry, params, ops, plan, metric, ceiling, report, count):
    """Advance the whole carry on acceptance and only the timestep on rejection.

    The measurement ends with the third stage, so the fourth one runs only in accepted
    steps and may overwrite the initial distribution.
    """
    df, state, dt, sums, bracket = carry
    pre = ops.pre
    start = first_stages(df, geometry, params, ops, dt, sums, plan, metric)
    work = _measured_work(start, params)
    end_time = state.time + dt
    # nonfinite stages leave a nonfinite gain
    stable = (dt > 0) & (end_time > state.time) & jnp.isfinite(end_time) & (work.gain <= MAX_GAIN)
    drive = _when(report, lambda: drive_power(df, start.fields[0], params, pre, metric))

    def accept():
        next_df, fields, next_state, next_sums = _finish_step(
            start, geometry, params, state, ops, dt, plan
        )
        next_bracket = advection_bound(*fields, pre)
        grown = jnp.minimum(ceiling, next_timestep(dt, work.load, bracket, next_bracket, pre))
        # the incoming distribution is gone, so a nonfinite result ends the retries
        finite = jnp.isfinite(next_bracket)
        grown = jnp.where(finite, grown, jnp.nan)
        kept = jax.tree.map(lambda new, old: jnp.where(finite, new, old), next_state, state)
        damping = _when(
            report,
            lambda: step_damping(
                work, start.df, next_df, start.fields[-1], fields, dt, pre, metric
            ),
        )
        return (next_df, kept, grown, next_sums, next_bracket), damping, finite

    def reject():
        # a nonfinite stage supplies no usable rate
        smaller = TARGET * dt / work.load
        smaller = jnp.where((smaller > 0) & (smaller < dt), smaller, 0.5 * dt)
        return (df, state, smaller, sums, bracket), jnp.float64(jnp.nan), jnp.array(False)

    result, damping, accepted = jax.lax.cond(stable, accept, reject)
    return result, jnp.stack([dt, dt / work.load, damping, drive, count]), accepted


@functools.partial(jax.custom_jvp, nondiff_argnums=(4,))
def _retry(carry, geometry, params, ops, plan, metric, ceiling, report):
    """Keep one evolving state until the first acceptance or the eighth attempt."""

    def pending(item):
        i, (current, _, accepted) = item
        return (i < 8) & ~accepted & jnp.isfinite(current[2])

    def attempt(item):
        i, (current, _, _) = item
        return i + 1, _trial(
            current, geometry, params, ops, plan, metric, ceiling, report, jnp.float64(i)
        )

    nan = jnp.float64(jnp.nan)
    untried = jnp.stack([nan, nan, nan, nan, jnp.float64(0)])
    initial = (carry, untried, jnp.array(False))
    return jax.lax.while_loop(pending, attempt, (0, initial))[1]


@functools.partial(_retry.defjvp, symbolic_zeros=True)
def _retry_jvp(plan, primals, tangents):
    """Linearize only the last trial, rematerializing its stages in reverse mode.

    Rejections leave the state intact and scale the proposed timestep by a
    factor with zero tangent. The product of these factors is the ratio of
    the final trial step to the initial proposal.
    """
    carry, geometry, params, ops, metric, ceiling, report = primals
    result = _retry(carry, geometry, params, ops, plan, metric, ceiling, report)
    _, info, _ = result
    dt, count = info[0], info[-1]
    proposed = carry[2]
    d_dt = tangents[0][2]
    if not isinstance(d_dt, SymbolicZero):
        d_dt = d_dt * jnp.where((count > 0) & (proposed != 0), dt / proposed, 1.0)

    def at_step(values, step):
        (df, state, _, sums, bracket), *args = values
        return ((df, state, step, sums, bracket), *args)

    # keep unperturbed coefficients constant through the stage barriers
    values, tree = jax.tree.flatten(at_step(primals, dt))
    dots = jax.tree.leaves(at_step(tangents, d_dt))
    active = [i for i, t in enumerate(dots) if not isinstance(t, SymbolicZero)]

    @functools.partial(jax.checkpoint, prevent_cse=False)
    def replay(*args):
        inputs = values.copy()
        for i, arg in zip(active, args, strict=True):
            inputs[i] = arg
        current, geometry, params, ops, metric, ceiling, report = tree.unflatten(inputs)
        return jax.lax.cond(
            jnp.isfinite(proposed),
            lambda: _trial(current, geometry, params, ops, plan, metric, ceiling, report, count),
            lambda: (current, info, jnp.array(False)),
        )

    _, tangent = jax.jvp(replay, tuple(values[i] for i in active), tuple(dots[i] for i in active))
    return result, tangent


def _adaptive_rk_step(carry, geometry, params, ops, plan, metric, ceiling, report):
    """Step at the measured stability edge, retrying what one normal step cannot damp."""
    carry, info, ok = _retry(carry, geometry, params, ops, plan, metric, ceiling, report)
    nan = jnp.float64(jnp.nan)

    def failed():
        # keep the last accepted time and step of this batch member
        df, state, _, sums, bracket = carry
        return (jnp.full_like(df, jnp.nan), state, nan, sums, bracket), info.at[0].set(jnp.nan)

    return jax.lax.cond(ok, lambda: (carry, info), failed)


def gksolve(
    df: jnp.ndarray,
    geometry: dict[str, jnp.ndarray],
    params: GKParams,
    state: GKState,
    n_steps: int = 1,
    pre: GKPre | None = None,
    return_dt_info: bool = False,
) -> (
    tuple[jnp.ndarray, tuple[jnp.ndarray, Any], GKState]
    | tuple[jnp.ndarray, tuple[jnp.ndarray, Any], GKState, dict[str, Any]]
):
    """Advance ``n_steps`` RK4 steps in one jitted ``jax.lax.scan``.

    Adaptive nonlinear steps measure the fastest mode from their four stages and place
    it next to the RK4 stability boundary, below the configured timestep and the linear
    stability estimate. Fixed steps use the smaller of those two.

    Args:
        df: Initial distribution, 5D or 6D.
        geometry: Geometry dict.
        params: Run parameters.
        state: Initial state.
        n_steps: Number of steps (static).
        pre: Precomputed coefficients; built with ``linear_precompute`` when None.
        return_dt_info: Also return the timestep history: per-step ``dt_used``, the
            measured limit ``dt_edge`` and ``retries``, with the scalars ``dt_lin`` and
            ``dt_input``. The free energy removed by the integrator and injected by the
            gradients per unit time (``damping``, ``drive``) is evaluated in the last step
            only and NaN before. Fixed steps are not measured and report NaN.

    Returns:
        ``(df, (phi, fluxes), state)``, plus the ``dt_info`` dict when requested.
    """
    geometry = species_geometry(geometry, params)
    if pre is None:
        pre = linear_precompute(geometry, params)
    ops = create_ops(pre, params)
    return advance(df, geometry, params, state, n_steps, ops, return_dt_info, ops.plan(df, params))


def advance(df, geometry, params, state, n_steps, ops, return_dt_info, plan):
    """Project once per block. A prepared solver supplies bound ops and a static plan."""
    origin = ops.pre.origin
    if origin is not None:
        # one program instead of op by op on a distribution spanning several devices
        project = jax.jit(project_origin) if distributed(df) else project_origin
        df = project(df, params, origin)
    return _gksolve(df, geometry, params, state, n_steps, ops, return_dt_info, plan)


@functools.partial(jax.jit, static_argnames=("n_steps", "return_dt_info", "plan"))
def _gksolve(
    df: jnp.ndarray,
    geometry: dict[str, jnp.ndarray],
    params: GKParams,
    state: GKState,
    n_steps: int,
    ops: SolverOps,
    return_dt_info: bool,
    plan: ExecutionPlan,
) -> (
    tuple[jnp.ndarray, tuple[jnp.ndarray, Any], GKState]
    | tuple[jnp.ndarray, tuple[jnp.ndarray, Any], GKState, dict[str, Any]]
):
    pre = ops.pre

    dt_input = jnp.array(params.integration.dt, dtype=jnp.float64)

    initial_carry = stage_carry(df, params, pre)
    dt_lin = estimate_linear_timestep(pre, params)
    ceiling = jnp.minimum(dt_input, dt_lin)
    if params.integration.adaptive_dt and params.physics.non_linear:
        metric = free_energy_metric(geometry, params, pre)

        def _scan_body(carry, report):
            return _adaptive_rk_step(carry, geometry, params, ops, plan, metric, ceiling, report)

        if initial_carry is None:
            fields = ops.compute_fields(df, geometry, params, strategy=plan.fields)
        else:
            fields = sbp_stage_fields(df, params, pre, initial_carry)[1]
        bracket = advection_bound(*fields, pre)
        proposed = jnp.where(state.next_dt > 0, state.next_dt, initial_timestep(bracket, pre))
        init = (df, state, jnp.minimum(ceiling, proposed), initial_carry, bracket)
        last_step = jnp.arange(n_steps) == n_steps - 1 if return_dt_info else None
        (final_df, final_state, next_dt, _, _), history = jax.lax.scan(
            _scan_body, init, last_step, length=n_steps
        )
        final_state = replace(final_state, next_dt=next_dt)
        names = ("dt_used", "dt_edge", "damping", "drive", "retries")
        dt_info = {name: history[:, i] for i, name in enumerate(names)}
    else:

        def _scan_body_fixed(carry, _):
            curr_df, curr_state, sums = carry
            next_df, _, next_state, sums = _rk_step(
                curr_df, geometry, params, curr_state, ops, ceiling, sums, plan
            )
            return (next_df, next_state, sums), None

        (final_df, final_state, _), _ = jax.lax.scan(
            _scan_body_fixed, (df, state, initial_carry), None, length=n_steps
        )
        unmeasured = jnp.full((n_steps,), jnp.nan, dtype=jnp.float64)
        dt_info = dict.fromkeys(("dt_edge", "damping", "drive"), unmeasured)
        dt_info |= {"dt_used": jnp.full((n_steps,), ceiling), "retries": jnp.zeros(n_steps)}
    dt_info |= {"dt_lin": dt_lin, "dt_input": dt_input}

    phi, fluxes = state_integrals(final_df, geometry, params, pre)
    if return_dt_info:
        return final_df, (phi, fluxes), final_state, dt_info
    return final_df, (phi, fluxes), final_state
