"""Evaluate the QL model at one operating point (params + geometry).

jit/vmap-safe, the path the TORAX ql-gyx model takes: `initial_df`, `linear_early_stop` or
`linear_fixed_time`, `ql_at_point`; `nl_at_point` for the nonlinear ground truth.
"""

import dataclasses
from typing import Any, Dict, Tuple

import jax
import jax.numpy as jnp

from gyaradax.diagnostics.fluxes import calculate_fluxes
from gyaradax.operators.poisson import geom_tensors
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.cfl import estimate_linear_timestep
from gyaradax.solver.rk4 import default_state, gkstep_single, gksolve, mode_amplitude

from .gyx import ql_flux_gyx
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

# rules evaluated by gyx.ql_flux_gyx, with the constants of a weight-set record
RULES_GYX = ("sat2",)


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
    return_blocks=False,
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
        return_blocks: Also return the number of blocks run.

    Returns:
        ``(df, phi, state)``, plus the block count with ``return_blocks``.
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
    if return_blocks:
        return df_f, phi_f, sim_f, n_blocks
    return df_f, phi_f, sim_f


def fit_growth(t, ln_amp):
    """Straight-line fit to the log amplitudes ``ln_amp`` (n, nky) at the times ``t`` (n,).

    Returns:
        ``(gamma, residual)``: the slopes, (nky,), and ``ln_amp`` minus the lines, (n, nky).
    """
    t = t - jnp.mean(t)
    y = ln_amp - jnp.mean(ln_amp, axis=0)
    gamma = t @ y / jnp.sum(t**2)
    return gamma, y - t[:, None] * gamma


def linear_fixed_time(df, geom, params, sim_state, pre, *, time, spinup=0.0, samples=32):
    """Linear run of a fixed length, measured over all of it.

    The growth rate of each ky is the slope of a straight-line fit to ``ln|phi|`` over the run, and the
    spectra are averages over it with that growth taken out. Safe under ``jit`` and ``vmap``.

    Args:
        df: Initial distribution.
        geom: Geometry dict.
        params: Run parameters.
        sim_state: Initial GKState.
        pre: Precomputed coefficients.
        time: Measured length of the run in R/v_th; may be traced.
        spinup: Time in R/v_th run before that, not measured; may be traced.
        samples: Samples of the measured part.

    Returns:
        ``(df, gamma, spectra, n_steps)``: the final distribution, the growth rates, the averaged
        :func:`_spectra` and the number of steps.
    """
    params = dataclasses.replace(params, dt=jnp.minimum(params.dt, estimate_linear_timestep(pre, params)))
    steps = jnp.ceil(time / (samples * params.dt)).astype(jnp.int32)
    n_spinup = jnp.ceil(spinup / params.dt).astype(jnp.int32)

    def run(carry, n):
        def step(_, c):
            df, (phi, _flx), state = gkstep_single(c[0], geom, params, c[2], pre)
            return df, phi, state

        return jax.lax.fori_loop(0, n, step, carry)

    def sample(carry, _):
        df, phi, state, grown = carry
        state = dataclasses.replace(state, accumulated_norm_factor=jnp.ones_like(grown))
        df, phi, state = run((df, phi, state), steps)
        amp = mode_amplitude(phi, geom, params.norm_eps)
        grown = grown - jnp.log(state.accumulated_norm_factor)
        out = (state.time, grown + jnp.log(amp), amp, _spectra(params, geom, df, phi, pre))
        return (df, phi, state, grown), out

    phi = jnp.zeros(df.shape[-3:], dtype=jnp.complex128)
    df, phi, state = run((df, phi, sim_state), n_spinup)
    carry = (df, phi, state, jnp.zeros(df.shape[-1], dtype=jnp.float64))
    (df, *_), (t, ln_amp, amp, spectra) = jax.lax.scan(sample, carry, None, length=samples)
    gamma, residual = fit_growth(t, ln_amp)
    weight = jnp.exp(2.0 * residual) / amp**2

    def average(x):
        return jnp.mean(x * weight.reshape(samples, *(1,) * (x.ndim - 2), -1), axis=0)

    return df, gamma, jax.tree_util.tree_map(average, spectra), n_spinup + samples * steps


def ql_at_point(
    params,
    geom,
    grid_shape: Tuple[int, int, int, int, int],
    *,
    cn=1.0,
    rule="canonical",
    rule_options=None,
    n_steps_linear=2000,
    early_stop=True,
    early_stop_opts: Dict[str, Any] | None = None,
    linear_time=None,
    spinup_time=0.0,
    qi_clip=1e3,
    qi_tiny=1e-8,
    return_diagnostics=False,
    df0=None,
    return_df=False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Linear solve and saturation rule at one point, in GKW gyro-Bohm units.

    Electromagnetic runs convert g to f for the diagnostics and add the A_par
    flutter flux to the QL weight. The QL weights are taken on the kx = 0 chain. Kinetic
    runs evaluate the rule per flux channel (ion heat, electron heat, electron particle)
    against one shared saturated intensity with one calibration: the channels differ
    only in their QL weights.
    Adiabatic runs have no electron channel, so ``qe = qi`` and ``pfe = 0``.

    Args:
        params: Run parameters.
        geom: Geometry dict.
        grid_shape: ``(nvpar, nmu, ns, nkx, nky)``.
        cn: Amplitude of the saturated intensity. Must be 1 for ``sat2``, which has none.
        rule: ``"sat2"`` (:func:`~gyaradax.quasilinear.gyx.ql_flux_gyx`) or an entry of ``quasilinear.rules.RULES``.
        rule_options: Keyword arguments passed to the rule, the same for every channel. For ``sat2`` the parameters
            of a weight-set record (:func:`~gyaradax.quasilinear.calibration.parameters`), ``dky`` (the k_theta
            rho_ref spacing of the ky grid) and optionally ``weights`` (``"kx_chain0"`` or ``"all_kx"``).
        n_steps_linear: Most linear steps.
        early_stop: Stop when the growth rates have converged (:func:`linear_early_stop`).
        early_stop_opts: Options of :func:`linear_early_stop`.
        linear_time: Length of the linear run in R/v_th. When set, the run has this length instead of
            ``n_steps_linear`` or the early stop and is measured over all of it
            (:func:`linear_fixed_time`). May be traced.
        spinup_time: Time in R/v_th that a run with ``linear_time`` takes before it is measured. A run
            from the small perturbation needs one. May be traced.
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
    spec, n_blocks, n_steps, gamma, flux_kxy_sp, df_final = _linear_harvest(
        params, geom, grid_shape, n_steps_linear=n_steps_linear,
        early_stop=early_stop, early_stop_opts=early_stop_opts,
        linear_time=linear_time, spinup_time=spinup_time, df0=df0,
    )
    out = _rule_fluxes(params, geom, spec, gamma, flux_kxy_sp, rule=rule, cn=cn, rule_options=rule_options,
                       qi_clip=qi_clip, qi_tiny=qi_tiny)
    if return_diagnostics:
        out += ({"n_blocks": n_blocks, "n_steps": n_steps, "gamma_max": jnp.max(gamma), "gamma_ky": gamma},)
    if return_df:
        out += (df_final,)
    return out


def _rule_fluxes(params, geom, spec, gamma, flux_kxy_sp, *, rule, cn, rule_options, qi_clip, qi_tiny):
    extra = ({"dlnpdr": _dlnpdr_from_params(params)}
             if rule in RULES_WITH_DLNPDR else {})
    if rule in RULES_WITH_KTHNORM:
        extra["kthnorm"] = jnp.asarray(geom.get("kthnorm", 1.0), dtype=jnp.float64)
        g = geom_sat2_factors(geom)
        extra["grad_r0"], extra["gq"] = g["grad_r0"], g["gq"]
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

    if rule in RULES_GYX:
        if not (isinstance(cn, (int, float)) and cn == 1.0):
            raise ValueError(f"{rule} has no extra amplitude; cn must be 1, got {cn}")
        opts = dict(rule_options or {})
        w = ql_weights(spec, flux_kxy_sp, chain, opts.pop("weights", "kx_chain0"))
        f = ql_flux_gyx(
            gamma, w, spec["krho"], _dlnpdr_from_params(params),
            jnp.asarray(geom.get("kthnorm", 1.0), dtype=jnp.float64), geom_sat2_factors(geom), **opts,
        )
        q_i = _clean(f[0])
        q_e, pfe = (_clean(f[1]), _clean(f[2], lo=-qi_clip)) if flux_kxy_sp is not None else (q_i, jnp.asarray(0.0))
    elif flux_kxy_sp is not None:
        q_i, q_e = _clean(channel(flux_kxy_sp[0, 1])), _clean(channel(flux_kxy_sp[1, 1]))
        pfe = _clean(channel(flux_kxy_sp[1, 0]), lo=-qi_clip)
    else:
        q_i = _clean(channel(spec["flux_kxy"]))
        q_e, pfe = q_i, jnp.asarray(0.0)
    return (q_i, q_e, pfe)


def ql_weights(spec, flux_kxy_sp, chain, weights="kx_chain0"):
    """QL weights ``W_c(ky)`` of Qi, Qe and Gamma, (3, nky): ``sum flux_c / sum |phi|^2`` over kx.

    ``weights`` is the record's ``weights`` field: ``"kx_chain0"`` sums over the kx = 0 chain ``chain``,
    ``"all_kx"`` over every kx. Adiabatic runs (``flux_kxy_sp`` None) have zero Qe and Gamma weights.
    """
    if weights == "kx_chain0":
        mask = chain
    elif weights == "all_kx":
        mask = jnp.ones_like(chain)
    else:
        raise ValueError(f"unknown QL weights {weights!r}: 'kx_chain0' or 'all_kx'")
    den = jnp.maximum(jnp.sum(spec["phi2_kxy"] * mask, axis=0), 1e-30)
    if flux_kxy_sp is not None:
        return jnp.stack([jnp.sum(flux_kxy_sp[sp, c] * mask, axis=0) / den for sp, c in ((0, 1), (1, 1), (1, 0))])
    wi = jnp.sum(spec["flux_kxy"] * mask, axis=0) / den
    return jnp.stack([wi, jnp.zeros_like(wi), jnp.zeros_like(wi)])


def _species_geom(geom, params):
    """geom with the per-species arrays from params, as calculate_fluxes_kinetic wants."""
    out = dict(geom)
    for key in ("mas", "signz", "tmp", "de", "vthrat", "rlt", "rln"):
        if hasattr(params, key):
            v = getattr(params, key)
            if v is not None:
                out[key] = jnp.atleast_1d(jnp.asarray(v, dtype=jnp.float64))
    return out


def _spectra(params, geom, df, phi, pre):
    """``|phi|^2`` (ns, nkx, nky) and the linear fluxes of a state.

    The fluxes are per species and channel, (nsp, 3, nkx, nky), with kinetic electrons and the ion heat
    flux, (nkx, nky), with adiabatic ones.
    """
    kinetic = not bool(getattr(params, "adiabatic_electrons", True))
    if params.nlapar:
        from gyaradax.operators.fields import _compute_fields, g_to_f
        from gyaradax.diagnostics.fluxes import calculate_em_fluxes

        _phi2, apar, _bpar = _compute_fields(df, geom, params, pre)
        df = g_to_f(df, apar, params, pre)
    if kinetic:
        from gyaradax.diagnostics.fluxes import calculate_fluxes_kinetic

        flux = calculate_fluxes_kinetic(_species_geom(geom, params), df, phi, reduce=False)
    else:
        _p, flux, _v = calculate_fluxes(geom_tensors(geom), df, phi, reduce=False)
    if params.nlapar:
        _ep, em_flux, _ev = calculate_em_fluxes(geom, df, apar, params=params, bpar=None, pre=pre, reduce=False)
        flux = flux.at[0, 1].add(em_flux) if kinetic else flux + em_flux
    return jnp.abs(phi) ** 2, flux


def _linear_harvest(
    params,
    geom,
    grid_shape,
    *,
    n_steps_linear,
    early_stop,
    early_stop_opts,
    linear_time=None,
    spinup_time=0.0,
    df0=None,
):
    """Linear solve -> the (gamma, spectra, geometry) kwargs every rule consumes."""
    nv, nmu, ns, nkx, nky = grid_shape
    kinetic = not bool(getattr(params, "adiabatic_electrons", True))
    nsp = jnp.asarray(params.mas).size if kinetic else 0
    df = initial_df(nv, nmu, ns, nkx, nky, nsp=nsp) if df0 is None else jnp.asarray(df0, jnp.complex128)
    sim_state = default_state(nky=nky)
    pre = linear_precompute(geom, params)
    if kinetic:
        # electron streaming sets the limit: the input dt is a cap, as in the stored linear runs
        params = dataclasses.replace(params, dt=jnp.minimum(params.dt, estimate_linear_timestep(pre, params)))
    opts = dict(early_stop_opts or {})
    if linear_time is not None:
        df, gamma, (phi2, flux), n_steps = linear_fixed_time(
            df, geom, params, sim_state, pre, time=linear_time, spinup=spinup_time
        )
        n_blocks = jnp.asarray(1)
    else:
        if early_stop:
            df, phi, state, n_blocks = linear_early_stop(
                df, geom, params, sim_state, pre,
                max_steps=n_steps_linear, return_blocks=True, **opts,
            )
            n_steps = n_blocks * int(opts.get("block", 100))
        else:
            df, (phi, _fluxes), state = gksolve(df, geom, params, sim_state, n_steps=n_steps_linear, pre=pre)
            n_blocks, n_steps = jnp.asarray(1), jnp.asarray(n_steps_linear)
        gamma, (phi2, flux) = state.last_growth_rate, _spectra(params, geom, df, phi, pre)

    ints = jnp.asarray(geom["ints"])
    lg = jnp.asarray(geom["little_g"])
    spec = dict(
        growth_rate=gamma,
        phi2=phi2,
        phi2_kxy=jnp.sum(phi2 * ints[:, None, None], axis=0),
        flux_kxy=flux[0, 1] if kinetic else flux,
        krho=jnp.asarray(geom["krho"], dtype=jnp.float64),
        kxrh=jnp.asarray(geom["kxrh"], dtype=jnp.float64),
        little_g=lg.T if lg.shape[0] != 3 else lg,
        ds=jnp.mean(ints),
    )
    return spec, n_blocks, n_steps, gamma, flux if kinetic else None, df


def _dlnpdr_from_params(params):
    """TGLF dlnpdr for the rules that want it; see rules.dlnpdr_tglf."""
    # traced under the plugin's vmap: jnp only, branching only on static fields
    adiabatic = bool(params.adiabatic_electrons)
    tmp = jnp.atleast_1d(jnp.asarray(params.tmp, dtype=jnp.float64))
    te_ti = 1.0 if adiabatic or tmp.shape[0] < 2 else tmp[1] / tmp[0]
    rlt = jnp.atleast_1d(jnp.asarray(params.rlt, dtype=jnp.float64))
    rln = jnp.atleast_1d(jnp.asarray(params.rln, dtype=jnp.float64))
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
    qi_clip=1e5,
    df_init=None,
    return_df=False,
):
    """Nonlinear ground truth at one point: tail-averaged ``(qi, qe, pfe)`` in GKW gyro-Bohm units.

    With adiabatic electrons ``qe = qi`` and ``pfe = 0``. A burn-in to
    saturation, then ``tail_blocks`` blocks whose fluxes are averaged. Use
    ``backend='jax'`` in ``params`` to ``jit`` or ``vmap`` it. Much slower than
    :func:`ql_at_point`, meant for validation and ground-truth data.

    Args:
        params: Run parameters.
        geom: Geometry dict.
        grid_shape: ``(nvpar, nmu, ns, nkx, nky)``.
        n_steps: Total steps.
        tail_blocks: Blocks averaged at the end.
        block: Steps per block.
        qi_clip: Upper clip of the fluxes.
        df_init: Saturated state to start from, which skips the linear phase.
        return_df: Also return the final distribution.

    Returns:
        ``(qi, qe, pfe)``, plus the distribution with ``return_df``.
    """

    params = dataclasses.replace(
        params, non_linear=True, disable_per_ky_norm=False, adaptive_dt=True
    )
    nv, nmu, ns, nkx, nky = grid_shape
    kinetic = not bool(getattr(params, "adiabatic_electrons", True))
    nsp = jnp.asarray(params.mas).size if kinetic else 0
    warm = df_init is not None
    df = jnp.asarray(df_init) if warm else initial_df(nv, nmu, ns, nkx, nky, nsp=nsp)
    sim_state = default_state(nky=nky)
    pre = linear_precompute(geom, params)
    gt = geom_tensors(geom)
    sp_geom = _species_geom(geom, params) if kinetic else None

    def fluxes(df_n, phi_n):
        if kinetic:
            from gyaradax.diagnostics.fluxes import calculate_fluxes_kinetic

            f = calculate_fluxes_kinetic(sp_geom, df_n, phi_n)
            return jnp.stack([f[0, 1], f[1, 1], f[1, 0]])
        _pf, ef, _vf = calculate_fluxes(gt, df_n, phi_n, reduce=True)
        return jnp.stack([ef, ef, jnp.zeros_like(ef)])

    burn = int(n_steps) - int(tail_blocks) * int(block)
    burn = max(burn, 0 if warm else int(block))
    if burn > 0:
        df, (phi, _f), sim_state = gksolve(df, geom, params, sim_state, n_steps=burn, pre=pre)

    def body(carry, _):
        df_c, sim_c = carry
        df_n, (phi_n, _fl), sim_n = gksolve(df_c, geom, params, sim_c, n_steps=block, pre=pre)
        return (df_n, sim_n), fluxes(df_n, phi_n)

    (df_f, _sim), blocks = jax.lax.scan(body, (df, sim_state), None, length=int(tail_blocks))
    q_i, q_e, pfe = jnp.mean(blocks, axis=0)
    out = (jnp.clip(q_i, 0.0, qi_clip), jnp.clip(q_e, 0.0, qi_clip), jnp.clip(pfe, -qi_clip, qi_clip))
    return (*out, df_f) if return_df else out
