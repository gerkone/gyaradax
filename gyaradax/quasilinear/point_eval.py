"""Evaluate the QL model at one operating point (params + geometry).

For jit/vmap, use JAX with the native stencil as TORAX does, or supply
precomputed linked SBP coefficients to `ql_at_point`.
"""

import dataclasses
from typing import Any, Dict, Tuple

import jax
import jax.numpy as jnp

from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.rk4 import default_state, gksolve

from .linear_pipeline import _linear_spectra
from .rules import (
    RULES,
    RULES_WITH_DLNPDR,
    RULES_WITH_KTHNORM,
    RULES_WITH_KX_CHAIN,
    geom_sat2_factors,
    dlnpdr_tglf,
    kx_chain0,
)

DF_SEED_AMPLITUDE = 1e-3


def initial_df(
    nvpar, nmu, ns, nkx, nky, amplitude=DF_SEED_AMPLITUDE, nsp=0
) -> jnp.ndarray:
    """Initial distribution: cosine in s, every non-zonal ky seeded, without ``init_f``'s host calls.

    Args:
        nvpar: Parallel-velocity points.
        nmu: Magnetic-moment points.
        ns: Parallel grid points.
        nkx: Radial modes.
        nky: Binormal modes.
        amplitude: Seed amplitude.
        nsp: Species count; above 0 adds a leading species axis.

    Returns:
        The distribution, complex128.
    """
    s_grid = (jnp.arange(ns) + 0.5) / ns - 0.5
    seed_s = amplitude * (jnp.cos(2 * jnp.pi * s_grid) + 1.0)
    df = jnp.zeros((nvpar, nmu, ns, nkx, nky), dtype=jnp.complex128)
    seed = jnp.broadcast_to(
        seed_s[None, None, :, None, None] / (nkx * (nky - 1)),
        (nvpar, nmu, ns, nkx, nky),
    )
    ky_mask = jnp.arange(nky) > 0
    df = df + seed * ky_mask[None, None, None, None, :]
    if nsp:
        df = jnp.broadcast_to(df[None], (nsp,) + df.shape)
    return df


def linear_early_stop(
    df,
    geom,
    params,
    sim_state,
    pre,
    *,
    block=100,
    max_steps=2000,
    min_steps=200,
    atol=1e-4,
    rtol=1e-3,
    patience=2,
):
    """Linear ``gksolve`` in blocks, stopped once every ky growth rate has converged.

    Safe under ``jit`` and ``vmap`` (a ``lax.while_loop``; under ``vmap`` it runs until
    every element has converged).

    Args:
        df: Initial distribution.
        geom: Geometry dict.
        params: Run parameters.
        sim_state: Initial GKState.
        pre: Precomputed coefficients.
        block: Steps per block.
        max_steps: Most steps; may be traced.
        min_steps: Fewest steps.
        atol: Absolute tolerance on the change of the growth rates between blocks.
        rtol: Tolerance relative to the largest growth rate.
        patience: Consecutive converged blocks needed to stop.

    Returns:
        ``(df, phi, state, n_blocks)``.
    """
    block = int(block)
    max_blocks = jnp.maximum(jnp.asarray(max_steps) // block, 1)
    min_blocks = max(int(min_steps) // block, 1)

    df1, (phi1, _flx), sim1 = gksolve(df, geom, params, sim_state, n_steps=block, pre=pre)
    g0 = sim1.last_growth_rate

    def cond(state):
        i, _df, _phi, _sim, _prev, streak = state
        return jnp.logical_and(i < max_blocks, streak < patience)

    def body(state):
        i, df_c, _phi_c, sim_c, prev_g, streak = state
        df_n, (phi_n, _f), sim_n = gksolve(df_c, geom, params, sim_c, n_steps=block, pre=pre)
        new_g = sim_n.last_growth_rate
        ok = jnp.logical_and(
            i + 1 >= min_blocks,
            jnp.max(jnp.abs(new_g - prev_g)) <= atol + rtol * jnp.max(jnp.abs(new_g)),
        )
        return (i + 1, df_n, phi_n, sim_n, new_g, jnp.where(ok, streak + 1, 0))

    init = (jnp.asarray(1), df1, phi1, sim1, g0, jnp.asarray(0))
    n_blocks, df_f, phi_f, sim_f, _g, _s = jax.lax.while_loop(cond, body, init)
    return df_f, phi_f, sim_f, n_blocks


def ql_at_point(
    params,
    geom,
    grid_shape: Tuple[int, int, int, int, int],
    *,
    cn=1.0,
    rule="canonical",
    rule_options=None,
    pre=None,
    n_steps_linear=2000,
    early_stop=True,
    early_stop_opts: Dict[str, Any] | None = None,
    qi_clip=1e3,
    qi_tiny=1e-8,
    return_diagnostics=False,
    df0=None,
    return_df=False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Linear solve and saturation rule at one point, in GKW gyro-Bohm units.

    Electromagnetic runs use the physical distribution f and include the enabled
    A_par and B_par contributions in each species flux. The QL weights are taken on the kx = 0 chain. Kinetic
    runs evaluate the rule per flux channel (ion heat, electron heat, electron particle)
    against one shared saturated intensity with one calibration: the channels differ
    only in their QL weights.
    Adiabatic runs have no electron channel, so ``qe = qi`` and ``pfe = 0``.

    Args:
        params: Run parameters.
        geom: Geometry dict.
        grid_shape: ``(nvpar, nmu, ns, nkx, nky)``.
        cn: Amplitude of the saturated intensity.
        rule: Name of an entry of ``quasilinear.rules.RULES``.
        rule_options: Keyword arguments passed to the rule, the same for every channel, e.g. ``flux_exponent``
            from :func:`~gyaradax.quasilinear.calibration.parameters`.
        pre: Coefficients from ``linear_precompute(geom, params)``. For linked SBP,
            prepare these outside ``jit`` or ``vmap`` for the same geometry and parameters.
        n_steps_linear: Most linear steps.
        early_stop: Stop when the growth rates have converged (:func:`linear_early_stop`).
        early_stop_opts: Options of :func:`linear_early_stop`.
        qi_clip: Upper clip of the fluxes.
        qi_tiny: Fluxes below this are set to zero.
        return_diagnostics: Also return a dict of solver diagnostics (blocks and
            steps run, growth rates).
        df0: Starting distribution (e.g. the previous call's); the seed of
            :func:`initial_df` when None.
        return_df: Also return the final distribution.

    Returns:
        ``(qi, qe, pfe)``, then the diagnostics dict and the final distribution when requested.
    """
    spec, n_blocks, n_steps, flux_kxy_sp, final = _linear_harvest(
        params, geom, grid_shape, pre=pre, n_steps_linear=n_steps_linear,
        early_stop=early_stop, early_stop_opts=early_stop_opts, df0=df0,
    )
    extra = ({"dlnpdr": _dlnpdr_from_params(params)}
             if rule in RULES_WITH_DLNPDR else {})
    if rule in RULES_WITH_KTHNORM:
        extra["kthnorm"] = jnp.asarray(geom.get("kthnorm", 1.0), dtype=jnp.float64)
        extra["grad_r0"], extra["gq"] = geom_sat2_factors(geom)
    chain = kx_chain0(jnp.asarray(geom["mode_label"]), spec["kxrh"])
    if rule in RULES_WITH_KX_CHAIN:
        extra["kx_chain"] = chain
    # caller-supplied knobs win, so a rule's own options need no plumbing here
    extra.update(dict(rule_options or {}))
    rest = {k: v for k, v in spec.items() if k not in ("flux_kxy", "phi2_kxy")}
    phi2_chain = spec["phi2_kxy"] * chain

    def _clean(q, lo=0.0):
        q = jnp.clip(q, lo, qi_clip)
        # zero below noise floor so linear transients don't feed TORAX gradients
        return jnp.where(jnp.abs(q) < qi_tiny, 0.0, q)

    def channel(flux_kxy):
        # one shared saturated intensity; channels differ only in their weights (on the theta0 = 0 chain)
        return RULES[rule](flux_kxy=flux_kxy * chain, phi2_kxy=phi2_chain, **rest, cn=cn, **extra)

    if flux_kxy_sp is not None:
        q_i, q_e = _clean(channel(flux_kxy_sp[0, 1])), _clean(channel(flux_kxy_sp[1, 1]))
        pfe = _clean(channel(flux_kxy_sp[1, 0]), lo=-qi_clip)
    else:
        q_i = _clean(channel(spec["flux_kxy"]))
        q_e, pfe = q_i, jnp.asarray(0.0)
    out = (q_i, q_e, pfe)
    if return_diagnostics:
        out += ({"n_blocks": n_blocks, "n_steps": n_steps, "gamma_max": jnp.max(spec["growth_rate"])},)
    if return_df:
        out += (final,)
    return out


def _linear_harvest(
    params,
    geom,
    grid_shape,
    *,
    n_steps_linear,
    early_stop,
    early_stop_opts,
    pre=None,
    df0=None,
):
    """Linear solve -> the (gamma, spectra, geometry) kwargs every rule consumes."""
    nv, nmu, ns, nkx, nky = grid_shape
    kinetic = not params.physics.adiabatic_electrons
    nsp = jnp.asarray(params.physics.mas).size if kinetic else 0
    df = initial_df(nv, nmu, ns, nkx, nky, nsp=nsp) if df0 is None else jnp.asarray(df0, jnp.complex128)
    sim_state = default_state(nky=nky)
    if pre is None:
        pre = linear_precompute(geom, params)
    opts = dict(early_stop_opts or {})
    if early_stop:
        df_final, phi, sim_final, n_blocks = linear_early_stop(
            df, geom, params, sim_state, pre,
            max_steps=n_steps_linear, **opts,
        )
        n_steps = n_blocks * int(opts.get("block", 100))
    else:
        df_final, (phi, _fluxes), sim_final = gksolve(
            df, geom, params, sim_state, n_steps=n_steps_linear, pre=pre
        )
        n_blocks, n_steps = jnp.asarray(1), jnp.asarray(n_steps_linear)

    apar = bpar = None
    if params.physics.nlapar or params.physics.nlbpar:
        from gyaradax.operators.fields import _compute_fields

        _, apar, bpar = _compute_fields(df_final, geom, params, pre)
    spec, flux, _ = _linear_spectra(
        geom, df_final, phi, sim_final.last_growth_rate, params, pre, apar, bpar
    )
    spec["flux_kxy"] = flux[0, 1] if kinetic else flux[1]
    return spec, n_blocks, n_steps, flux if kinetic else None, df_final


def _dlnpdr_from_params(params):
    """TGLF dlnpdr for the rules that want it; see rules.dlnpdr_tglf."""
    # traced under the plugin's vmap: jnp only, branching only on static fields
    adiabatic = params.physics.adiabatic_electrons
    tmp = jnp.atleast_1d(jnp.asarray(params.physics.tmp, dtype=jnp.float64))
    te_ti = 1.0 if adiabatic or tmp.shape[0] < 2 else tmp[1] / tmp[0]
    rlt = jnp.atleast_1d(jnp.asarray(params.physics.rlt, dtype=jnp.float64))
    rln = jnp.atleast_1d(jnp.asarray(params.physics.rln, dtype=jnp.float64))
    if adiabatic:
        rlt, rln = rlt[0], rln[0]
    return dlnpdr_tglf(rlt, rln, te_ti=te_ti, adiabatic=adiabatic)


def nl_at_point(
    params,
    geom,
    grid_shape: Tuple[int, int, int, int, int],
    *,
    n_steps=30000,
    tail_blocks=12,
    block=500,
    df_init=None,
    return_df=False,
    qi_clip=1e5,
):
    """Nonlinear ground truth at one point: tail-averaged ``(qi, qe, pfe)`` in GKW gyro-Bohm units.

    With adiabatic electrons ``qe = qi`` and ``pfe = 0``. A burn-in to
    saturation, then ``tail_blocks`` blocks whose fluxes are averaged. Use
    ``backend="jax"`` and ``parallel_closure="native"`` for ``jit`` or ``vmap``. Much slower than
    :func:`ql_at_point`, meant for validation and ground-truth data.

    Args:
        params: Run parameters.
        geom: Geometry dict.
        grid_shape: ``(nvpar, nmu, ns, nkx, nky)``.
        n_steps: Total steps.
        tail_blocks: Blocks averaged at the end.
        block: Steps per block.
        df_init: Evolved distribution from a previous point on the same grid.
            This starts a new time history. Use the mixed variable g with A_parallel.
        return_df: Append the final distribution for a subsequent warm start.
        qi_clip: Maximum heat flux and absolute particle flux.

    Returns:
        ``(qi, qe, pfe)``, averaged over the tail blocks, and optionally the final distribution.
    """

    burn = int(n_steps) - int(tail_blocks) * int(block)
    if block <= 0 or tail_blocks <= 0 or burn < 0:
        raise ValueError("The averaging window must be positive and fit within n_steps")
    params = dataclasses.replace(
        params, non_linear=True, disable_per_ky_norm=False, adaptive_dt=True
    )
    nv, nmu, ns, nkx, nky = grid_shape
    kinetic = not params.physics.adiabatic_electrons
    nsp = jnp.asarray(params.physics.mas).size if kinetic else 0
    if df_init is None:
        df = initial_df(nv, nmu, ns, nkx, nky, nsp=nsp)
    else:
        df = jnp.asarray(df_init, jnp.complex128)
        expected = (nsp, *grid_shape) if kinetic else tuple(grid_shape)
        if df.shape != expected:
            raise ValueError(f"df_init shape {df.shape} does not match {expected}")
    sim_state = default_state(nky=nky)
    pre = linear_precompute(geom, params)

    if burn:
        df, _, sim_state = gksolve(df, geom, params, sim_state, n_steps=burn, pre=pre)

    def body(carry, _):
        df_c, sim_c = carry
        df_n, (_, flux), sim_n = gksolve(df_c, geom, params, sim_c, n_steps=block, pre=pre)
        if kinetic:
            channels = (flux[0, 1], flux[1, 1], flux[1, 0])
        else:
            channels = (flux[1], flux[1], jnp.zeros_like(flux[1]))
        return (df_n, sim_n), jnp.stack(channels)

    (final, _), blocks = jax.lax.scan(body, (df, sim_state), None, length=int(tail_blocks))
    q_i, q_e, pfe = jnp.mean(blocks, axis=0)
    fluxes = (jnp.clip(q_i, 0.0, qi_clip), jnp.clip(q_e, 0.0, qi_clip), jnp.clip(pfe, -qi_clip, qi_clip))
    return (*fluxes, final) if return_df else fluxes
