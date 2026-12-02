#!/usr/bin/env python
"""Zonal flow and GAM cases of ``notebooks/validation/zonal_gam.ipynb``: gyaradax and GKW runs.

Cases (electrostatic, collisionless, adiabatic electrons with the zonal correction, T_e = T_i):

- ``z1``: Rosenbluth-Hinton residual against eps (circular, q 1.3, k_x 0.025).
- ``z2``: residual against k_r rho_i (circular, q 1.4, eps 0.1).
- ``z3``: residual against elongation (Miller, q 1.4, eps 0.1, k_x 0.01).
- ``z4``: GAM frequency and damping against q (circular, eps 0.1, k_x 0.055).

Each run writes ``notebooks/validation/data/zonal_gam/<code>_<case>[_fine].npz`` with the
flux-surface-averaged potential ``y = <phi>(t) / <phi>(0)`` per scan point. The module
level holds only numpy/scipy code (theory), so the notebook imports it without JAX.

Usage::

    python scripts/validation/zonal_gam.py --code gyaradax --case z1 [--grid fine]
    python scripts/validation/zonal_gam.py --code gkw --case z1 [--grid fine] [--cores 32]
"""

import argparse
import os
import sys
import time

import numpy as np
from scipy.optimize import fsolve
from scipy.special import i0e, wofz

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm  # noqa: E402

GROUP = "zonal_gam"


def zfun(x):
    return 1j * np.sqrt(np.pi) * wofz(x)


def theta_xcd(eps):
    # xiao, catto and dorland, pop 14, 055910 (2007), eq. (24)
    return 1.635 * eps**1.5 + 0.500 * eps**2 + 0.360 * eps**2.5


def residual_long(q, eps):
    # xcd (2007) eq. (24)
    return 1.0 / (1.0 + q**2 * theta_xcd(eps) / eps**2)


def residual_hr(q, eps):
    # hinton and rosenbluth, prl 80, 724 (1998), lowest order in eps
    return 1.0 / (1.0 + 1.6 * q**2 / np.sqrt(eps))


def residual_shaping(q, eps, kappa, delta=0.0, shift=0.0):
    """Shaped residual 1 / (1 + S q^2 / sqrt(eps)), XCD (2007) eqs. (22)-(23), from Xiao-Catto PoP 13, 082307."""
    s = (
        3.27
        + np.sqrt(eps)
        + 0.722 * eps
        - 1.443 * delta
        - 2.945 * shift / eps
        + (0.692 * kappa**2 - 0.722) * eps / q**2
    ) / (1.0 + kappa**2)
    return 1.0 / (1.0 + s * q**2 / np.sqrt(eps))


def residual_orbit(kri, q, eps, ny=48, nl=400, nt=96):
    """Residual at arbitrary k_r rho_i in the circular large-aspect-ratio model (h = 1 + eps cos theta).

    Xiao and Catto, PoP 13, 102311 (2006): eq. (23) with eqs. (12), (15), (21), (27)
    (source-driven residual); and Monreal et al., PPCF 58, 045018 (2016), eqs. (44)-(45),
    for the initial-value problem with the gyrocentre start f(0) of each code:
    ``maxwellian`` f(0) = n F_0 (GKW, gyaradax ``finit = zonal``), ``j0`` f(0) = J_0 F_0
    (CGYRO ``ZF_TEST_MODE = 1``) and ``gene`` f(0) = (1 - Gamma_0) / Gamma_0 J_0 F_0
    (GENE ``init_cond = 'gam'``), with b = (k_r rho_i h)^2. ``kri`` uses rho_i = sqrt(T/m) / Omega_0.

    Returns:
        Dict with the ``source`` residual and one entry per start.
    """
    from scipy.special import j0, roots_genlaguerre, roots_legendre

    krp = kri * q / eps
    yy, wy = roots_genlaguerre(ny, 0.5)
    xt, wt = roots_legendre(nt)
    xl, wl = roots_legendre(nl)
    th_fs = np.linspace(-np.pi, np.pi, 4001)
    h_fs = 1 + eps * np.cos(th_fs)
    b = (kri * h_fs) ** 2
    g0 = np.trapezoid(h_fs * i0e(b), th_fs) / np.trapezoid(h_fs, th_fs)
    ej0 = np.trapezoid(h_fs * np.exp(-b / 2), th_fs) / np.trapezoid(h_fs, th_fs)
    acc = np.zeros(5)
    # acc: norm, |j0 e^iq|^2, conj(j0 e^iq) e^iq, conj(j0 e^iq) w j0 e^iq, j0
    for lo, hi, trapped in ((0.0, 1 - eps, False), (1 - eps, 1 + eps, True)):
        lam = 0.5 * (hi - lo) * (xl + 1) + lo
        wlam = 0.5 * (hi - lo) * wl
        for lm, wlm in zip(lam, wlam):
            if trapped:
                thb = np.arccos(np.clip((lm - 1) / eps, -1, 1))
                # theta = thb sin(phi) removes the turning-point singularity
                ph = 0.25 * np.pi * (xt + 1)
                th = thb * np.sin(ph)
                wth = 0.25 * np.pi * wt * thb * np.cos(ph) * 2
            else:
                th = 0.5 * np.pi * (xt + 1)
                wth = 0.5 * np.pi * wt * 2
            h = 1 + eps * np.cos(th)
            g0h = i0e((kri * h) ** 2)
            wgene = (1 - g0h) / g0h
            xi = np.sqrt(np.clip(1 - lm / h, 1e-300, None))
            w = wth / xi
            tl = w.sum()
            qq = krp * np.sqrt(2 * yy[:, None]) * xi[None, :] * h[None, :]
            jj = j0(kri * np.sqrt(2 * yy[:, None] * lm * h[None, :]))
            ph_q = np.cos(qq) if trapped else np.exp(1j * qq)
            a1 = (w * jj * ph_q).sum(1) / tl
            a0 = (w * ph_q).sum(1) / tl
            a2 = (w * wgene * jj * ph_q).sum(1) / tl
            # sum over both signs of v_par: conjugates for passing, equal legs for trapped
            acc[0] += wlm * tl * 2 * wy.sum()
            acc[1] += wlm * tl * 2 * (wy * np.abs(a1) ** 2).sum()
            acc[2] += wlm * tl * 2 * (wy * (np.conj(a1) * a0).real).sum()
            acc[3] += wlm * tl * 2 * (wy * (np.conj(a1) * a2).real).sum()
            acc[4] += wlm * 2 * (wy * (w[None, :] * jj).sum(1)).sum()
    src = (1 - g0) / (1 - acc[1] / acc[0])
    assert abs(acc[4] / acc[0] - ej0) < 1e-3 * ej0 + 1e-6, (acc[4] / acc[0], ej0)
    return dict(
        source=src,
        maxwellian=src * acc[2] / acc[0] / ej0,
        j0=src * acc[1] / acc[0] / g0,
        gene=src * acc[3] / acc[0] / (1 - g0),
    )


def gam_explicit(q, tau=1.0, kr_rhoi=0.0):
    """GAM frequency and damping in v_Ti/R0, Sugama-Watanabe JPP 72 (2006) eq. (2.9), erratum JPP 74 (2008) eq. (3)."""
    wg = (
        np.sqrt(7 + 4 * tau)
        / 2
        * np.sqrt(1 + 2 * (23 + 16 * tau + 4 * tau**2) / (q**2 * (7 + 4 * tau) ** 2))
    )
    w = q * wg
    krq = kr_rhoi * q
    pre = (
        np.sqrt(np.pi)
        / 2
        * q
        / (1 + 2 * (23 / 4 + 4 * tau + tau**2) / (q**2 * (7 / 2 + 2 * tau) ** 2))
    )
    t1 = np.exp(-(w**2)) * (w**4 + (1 + 2 * tau) * w**2)
    t2 = (
        0.25
        * krq**2
        * np.exp(-(w**2) / 4)
        * (w**6 / 128 + (1 + tau) / 16 * w**4 + (3 / 8 + 7 * tau / 16 + 5 * tau**2 / 32) * w**2)
    )
    return wg, -pre * (t1 + t2)


def _gam_inv_k(wh, q, tau, krq):
    # erratum eqs. (2) and (4), wh = r0 q omega / v_ti
    zw = zfun(wh)
    ds = 1 / tau + 1 + wh * zw
    nn = 2 * wh + (2 * wh**2 + 1) * zw
    wr = wh.real
    zr = zfun(wr).real
    dsr = 1 / tau + 1 + wr * zr
    nr = 2 * wr + (2 * wr**2 + 1) * zr
    inner = (
        wr**4 / 16
        + 3 * wr**2 / 8
        + 1.5
        + 3 / wr**2
        - nr / dsr * (wr**3 / 16 + wr / 4 + 1 / (2 * wr))
    )
    jf = (
        1j
        * np.sqrt(np.pi)
        / 2
        * krq**2
        * np.exp(-(wr**2) / 4)
        * (wr**6 / 128 + wr**4 / 16 + 3 * wr**2 / 8 + 1.5 + 3 / wr**2 - wr / 2 / dsr * nr * inner)
    )
    return -1j * wh - 1j * q**2 / 2 * (
        2 * wh**3 + 3 * wh + (2 * wh**4 + 2 * wh**2 + 1) * zw - wh / 2 / ds * nn**2 + jf
    )


def gam_implicit(q, tau=1.0, kr_rhoi=0.0):
    """Root of 1/K(omega) = 0, Sugama-Watanabe erratum eqs. (2) and (4); returns (omega, gamma) in v_Ti/R0."""
    wg, g = gam_explicit(q, tau, kr_rhoi)

    def f(x):
        r = _gam_inv_k(x[0] + 1j * x[1], q, tau, kr_rhoi * q)
        return [r.real, r.imag]

    sol = fsolve(f, [q * wg, q * g], xtol=1e-13)
    return sol[0] / q, sol[1] / q


INIT_OF = {"gyaradax": "maxwellian", "GKW": "maxwellian", "CGYRO": "j0", "GENE": "gene"}
FIT_WINDOW = (40.0, 75.0)


def residuals(d, key):
    return np.array([fit_residual(*real_trace(d, i)) for i in range(len(d[key]))])


def real_trace(d, i):
    t, y = cm.trace(d, i)
    return t, y.real


def fit_residual(t, y):
    return cm.fit_residual(t, y, *FIT_WINDOW)


def velocity_grid(code, meta):
    """(nvpar, vpmax) of a uniform v_par grid, or None for CGYRO's (xi, energy) grid."""
    g = meta.get("grid", {})
    if code in ("gyaradax", "GKW"):
        return int(g["nvpar"]), float(g["vpmax"])
    if code == "GENE":
        return int(g["nv0"]), float(g["lv"])
    return None


def gam_fit(d, i, code, kx=None):
    """GAM (omega, gamma) of scan point i: one damped oscillation plus constant from two periods on,
    ending before the v_par transit recurrence (uniform v_par grids) or at the end of the trace."""
    q = float(d["q"][i])
    t, y = real_trace(d, i)
    t_end = t[-1]
    vg = velocity_grid(code, d["meta"])
    t_max = t_end if vg is None else min(t_end, 0.75 * recurrence_time(q, *vg))
    w_est = gam_explicit(q, 1.0, Z4["kx"] if kx is None else kx)[0]
    return cm.fit_damped_window(t, y, 2 * 2 * np.pi / w_est, t_max, w_est, m=3)


GRIDS = {
    "base": dict(ns=128, nvpar=128, nmu=16, vpmax=3.0),
    "fine": dict(ns=192, nvpar=192, nmu=24, vpmax=3.0),
}
GAM_GRIDS = {
    "base": dict(ns=128, nvpar=128, nmu=16, vpmax=3.0),
    "fine": dict(ns=128, nvpar=256, nmu=24, vpmax=3.0),
    "wide": dict(ns=128, nvpar=256, nmu=24, vpmax=4.5),
}
Z1 = dict(
    q=1.3, kx=0.025, eps=(0.05, 0.10, 0.15, 0.20, 0.25, 0.30), eps_fine=(0.05, 0.20), t_end=150.0
)
Z2 = dict(
    q=1.4,
    eps=0.1,
    kx_dense=0.0125 * np.arange(1, 25),
    kx_wide=0.1 * np.arange(1, 21),
    kx_gkw=(0.0125, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0),
    kx_gkw_fine=(0.1, 0.8),
)
Z3 = dict(
    q=1.4, eps=0.1, kx=0.01, kappa=(1.0, 1.5, 2.0, 2.5, 3.0), kappa_fine=(1.0, 2.0), t_end=150.0
)
Z4 = dict(eps=0.1, kx=0.055, q=(1.5, 2.0, 2.5, 3.0, 3.5), q_fine=(2.0, 3.0), dt_sample=0.05)
SHAT = 0.1592
DISP_PAR = 0.01


def recurrence_time(q, nvpar, vpmax):
    # transit recurrence of the gam on a uniform v_par grid
    return np.pi * q / (2 * vpmax / nvpar)


def gam_t_end(q, grid):
    return min(0.9 * 2 * recurrence_time(q, grid["nvpar"], grid["vpmax"]), 400.0)


def zonal_run(
    q,
    eps,
    kx,
    grid,
    t_end,
    shat=SHAT,
    geom_type="circ",
    disp_par=DISP_PAR,
    dt_max=0.01,
    dt_sample=0.1,
    coll=None,
    miller=None,
):
    """gyaradax zonal (ky = 0) run from GKW's ``finit = zonal`` density f = n F_M at every kx > 0.

    Args:
        q, eps, shat: Local equilibrium.
        kx: Radial wavenumbers ``j dk``, j = 1..N, in 1/rho_ref.
        grid: ``ns``, ``nvpar``, ``nmu``, ``vpmax``.
        t_end: Final time in R_ref / v_th,ref.
        geom_type: ``circ`` or ``miller`` (with ``miller`` shape parameters).
        disp_par: Parallel dissipation.
        dt_max: Upper bound of dt (the linear CFL estimate may lower it).
        dt_sample: Sampling interval of the potential.
        coll: Collision options (GKParams fields) or None.

    Returns:
        Dict with ``t``, ``phi`` (<phi>(kx, t) / <phi>(kx, 0)), ``kx``, ``dt`` and ``wall``.
    """
    from dataclasses import replace

    import jax.numpy as jnp

    from gyaradax.core.params import GKParams
    from gyaradax.geometry import compute_geometry
    from gyaradax.operators.poisson import calculate_phi
    from gyaradax.operators.precompute import linear_precompute
    from gyaradax.solver.cfl import estimate_linear_timestep
    from gyaradax.solver.driver import gk_run
    from gyaradax.solver.rk4 import default_state

    kx = np.atleast_1d(np.asarray(kx, dtype=float))
    nk = len(kx)
    assert np.allclose(kx, kx[0] * np.arange(1, nk + 1)), "kx must be j * dk"
    ns, nvpar, nmu = grid["ns"], grid["nvpar"], grid["nmu"]
    geom = compute_geometry(
        q=q,
        shat=shat,
        eps=eps,
        ns=ns,
        nkx=2 * nk + 1,
        nky=1,
        nvpar=nvpar,
        nmu=nmu,
        vpar_max=grid["vpmax"],
        kxmax=float(kx[-1]),
        krhomax=0.0,
        Rref=1.0,
        geom_type=geom_type,
        **(miller or {}),
    )
    kw = dict(
        dt=dt_max,
        naverage=10**8,
        non_linear=False,
        disable_per_ky_norm=True,
        adiabatic_electrons=True,
        finit="zonal",
        amp_init=1e-4,
        mas=1.0,
        signz=1.0,
        tmp=1.0,
        de=1.0,
        vthrat=1.0,
        rlt=0.0,
        rln=0.0,
        disp_par=disp_par,
        disp_vp=0.0,
        disp_x=0.0,
        disp_y=0.0,
        idisp=2,
        backend="jax",
        sgr_dist=float(geom["sgr_dist"]),
        dvp=float(geom["dvp"]),
        kxmax=float(kx[-1]),
        kymax=0.0,
        q=q,
        eps=eps,
        shat=shat,
    )
    if coll:
        kw.update(collisions=True, coll_freq_override=True, **coll)
    params = GKParams(**kw)
    pre = linear_precompute(geom, params)
    dt_lin = float(estimate_linear_timestep(pre, params=params))
    dt = min(dt_max, 0.95 * dt_lin)
    nsub = max(1, int(round(dt_sample / dt)))
    dt = dt_sample / nsub
    params = replace(params, dt=dt)

    vp = np.asarray(geom["vpgr"])
    mu = np.asarray(geom["mugr"])
    bn = np.asarray(geom["bn"])
    fm = np.exp(-(vp[:, None, None] ** 2 + 2 * mu[None, :, None] * bn[None, None, :])) / np.pi**1.5
    kxr = np.asarray(geom["kxrh"])
    df = np.zeros((len(vp), len(mu), ns, 2 * nk + 1, 1), complex)
    for ix in range(2 * nk + 1):
        if kxr[ix] != 0:
            df[:, :, :, ix, 0] = 0.5j * np.sign(kxr[ix]) * 1e-4 * fm
    df = jnp.asarray(df)
    ints = jnp.asarray(geom["ints"])
    pos = np.where(kxr > 0)[0]

    def fsa(phi):
        return np.asarray(jnp.sum(phi[:, pos, 0] * ints[:, None], axis=0) / jnp.sum(ints))

    phi0 = fsa(calculate_phi(geom, df, params=params, pre=pre))
    state = default_state(nky=1)
    nsamp = int(round(t_end / dt_sample))
    ts = [0.0]
    ph = [np.ones(nk, complex)]
    t0 = time.time()
    for _ in range(nsamp):
        df, phi, _, state = gk_run(df, geom, params, state, nsub, pre=pre)
        ts.append(float(state.time))
        ph.append(fsa(phi) / phi0)
    return dict(
        t=np.array(ts), phi=np.array(ph), kx=np.asarray(kxr[pos]), dt=dt, wall=time.time() - t0
    )


def _meta_gyx(grid, extra):
    import gyaradax

    root = os.path.dirname(os.path.dirname(os.path.abspath(gyaradax.__file__)))
    return dict(
        code="gyaradax",
        path=root,
        grid=grid,
        disp_par=DISP_PAR,
        backend="jax",
        init="f = n F_M at each kx (GKW finit zonal)",
        **extra,
    )


def gyx_case(case, gname):
    """Run one zonal case in gyaradax and write its cache."""
    out = cm.cache_path(GROUP, f"gyaradax_{case}{'' if gname == 'base' else '_' + gname}.npz")
    if case == "z1":
        grid = GRIDS[gname]
        eps_list = Z1["eps"] if gname == "base" else Z1["eps_fine"]
        ts, ys = [], []
        for eps in eps_list:
            r = zonal_run(Z1["q"], eps, [Z1["kx"]], grid, Z1["t_end"])
            ts.append(r["t"])
            ys.append(r["phi"][:, 0])
            print(f"  eps={eps}: wall {r['wall']:.0f}s dt {r['dt']:.4f}", flush=True)
        t, y = cm.stack_traces(ts, ys)
        cm.save_npz(
            out,
            t=t,
            y=y,
            eps=eps_list,
            meta=_meta_gyx(grid, dict(q=Z1["q"], kx=Z1["kx"], geom="circ")),
        )
    elif case == "z2":
        grid = GRIDS[gname]
        parts = []
        for kxs, t_end in ((Z2["kx_dense"], 150.0), (Z2["kx_wide"], 100.0)):
            r = zonal_run(Z2["q"], Z2["eps"], kxs, grid, t_end)
            parts.append(r)
            print(f"  kx up to {kxs[-1]:.3f}: wall {r['wall']:.0f}s", flush=True)
        ts = [parts[0]["t"]] * len(parts[0]["kx"]) + [parts[1]["t"]] * len(parts[1]["kx"])
        ys = list(parts[0]["phi"].T) + list(parts[1]["phi"].T)
        t, y = cm.stack_traces(ts, ys)
        kx = np.concatenate([parts[0]["kx"], parts[1]["kx"]])
        cm.save_npz(
            out, t=t, y=y, kx=kx, meta=_meta_gyx(grid, dict(q=Z2["q"], eps=Z2["eps"], geom="circ"))
        )
    elif case == "z3":
        grid = GRIDS[gname]
        kappas = Z3["kappa"] if gname == "base" else Z3["kappa_fine"]
        ts, ys = [], []
        for kappa in kappas:
            mil = dict(
                kappa=kappa,
                delta=0.0,
                square=0.0,
                skappa=0.0,
                sdelta=0.0,
                ssquare=0.0,
                Zmil=0.0,
                dRmil=0.0,
                dZmil=0.0,
            )
            r = zonal_run(
                Z3["q"], Z3["eps"], [Z3["kx"]], grid, Z3["t_end"], geom_type="miller", miller=mil
            )
            ts.append(r["t"])
            ys.append(r["phi"][:, 0])
            print(f"  kappa={kappa}: wall {r['wall']:.0f}s", flush=True)
        t, y = cm.stack_traces(ts, ys)
        cm.save_npz(
            out,
            t=t,
            y=y,
            kappa=kappas,
            meta=_meta_gyx(grid, dict(q=Z3["q"], eps=Z3["eps"], kx=Z3["kx"], geom="miller")),
        )
    elif case == "z4":
        grid = GAM_GRIDS[gname]
        qs = Z4["q"] if gname in ("base", "wide") else Z4["q_fine"]
        ts, ys = [], []
        for q in qs:
            r = zonal_run(
                q, Z4["eps"], [Z4["kx"]], grid, gam_t_end(q, grid), dt_sample=Z4["dt_sample"]
            )
            ts.append(r["t"])
            ys.append(r["phi"][:, 0])
            print(f"  q={q}: wall {r['wall']:.0f}s", flush=True)
        t, y = cm.stack_traces(ts, ys)
        cm.save_npz(
            out, t=t, y=y, q=qs, meta=_meta_gyx(grid, dict(eps=Z4["eps"], kx=Z4["kx"], geom="circ"))
        )
    print(f"wrote {out}", flush=True)


GKW_DTIM = 0.02
GKW_T_END = 80.0
GKW_KRHO = 0.05  # k_theta rho of the idle ky > 0 mode of the box


def gkw_shat_for_kx(q, eps, kx, geom_type, miller=None, krho=None):
    """shat that puts GKW's first kx at ``kx`` (kxspace = q shat krho(2) / eps with ikxspace 1)."""
    from gyaradax.geometry import compute_geometry

    g = compute_geometry(
        q=q,
        shat=1.0,
        eps=eps,
        ns=16,
        nkx=3,
        nky=2,
        nvpar=8,
        nmu=2,
        krhomax=GKW_KRHO if krho is None else krho,
        ikxspace=1,
        Rref=1.0,
        geom_type=geom_type,
        **(miller or {}),
    )
    return float(kx / float(np.asarray(g["kxrh"]).max()))


def gkw_mode(q, eps, kx, geom_type, miller=None):
    """(shat, krhomax) of the GKW mode box; GKW refuses shat close to zero, so small kx get a smaller krhomax."""
    shat = gkw_shat_for_kx(q, eps, kx, geom_type, miller)
    krho = GKW_KRHO
    if shat < 0.2:
        krho = GKW_KRHO * shat / 0.2
        shat = gkw_shat_for_kx(q, eps, kx, geom_type, miller, krho)
    return shat, krho


def gkw_zonal_deck(
    q,
    eps,
    kx,
    grid,
    t_end,
    dt_out,
    geom_type="circ",
    miller=None,
    dtim=GKW_DTIM,
    coll=None,
    cores=16,
    t0_run=False,
):
    """GKW zonal deck (finit zonal, mode box nx 3, nmod 2, first kx at ``kx``); returns (text, ranks)."""
    shat, krho = gkw_mode(q, eps, kx, geom_type, miller)
    geom = dict(geom_type=geom_type, q=q, shat=shat, eps=eps)
    if geom_type == "miller":
        geom.update({k.lower(): v for k, v in miller.items()})
        geom["gradp"] = 0.0
    naverage = max(1, int(round(dt_out / dtim)))
    ntime = int(round(t_end / (naverage * dtim)))
    if t0_run:
        dtim, naverage, ntime = 1e-6, 1, 1
    control = dict(dtim=dtim, ntime=ntime, naverage=naverage, disp_par=DISP_PAR, disp_vp=0.0)
    mode = dict(mode_box=True, krhomax=krho, ikxspace=1)
    spc = dict(beta=0.0, adiabatic_electrons=True, amp_init=1e-4, finit="zonal")
    species = [
        dict(mass=1.0, z=1.0, temp=1.0, dens=1.0, rlt=0.0, rln=0.0),
        dict(mass=cm.ME_D, z=-1.0, temp=1.0, dens=1.0, rlt=0.0, rln=0.0),
    ]
    g = dict(nx=3, nmod=2, nperiod=1, nsp=1, **grid)
    return cm.gkw_input(geom, species, g, control, mode, spc, collisions=coll, cores=cores)


def gkw_points(case, gname):
    """(label, deck kwargs, scan value) of every GKW run of a case."""
    pts = []
    if case == "z1":
        grid = GRIDS[gname]
        for eps in Z1["eps"] if gname == "base" else Z1["eps_fine"]:
            pts.append(
                (
                    f"eps{eps:.2f}",
                    dict(q=Z1["q"], eps=eps, kx=Z1["kx"], grid=grid, t_end=GKW_T_END, dt_out=0.1),
                    eps,
                )
            )
    elif case == "z2":
        grid = GRIDS[gname]
        for kx in Z2["kx_gkw"] if gname == "base" else Z2["kx_gkw_fine"]:
            pts.append(
                (
                    f"kx{kx:.4f}",
                    dict(q=Z2["q"], eps=Z2["eps"], kx=kx, grid=grid, t_end=GKW_T_END, dt_out=0.1),
                    kx,
                )
            )
    elif case == "z3":
        grid = GRIDS[gname]
        for kappa in Z3["kappa"] if gname == "base" else Z3["kappa_fine"]:
            mil = dict(
                kappa=kappa,
                delta=0.0,
                square=0.0,
                skappa=0.0,
                sdelta=0.0,
                ssquare=0.0,
                Zmil=0.0,
                dRmil=0.0,
                dZmil=0.0,
            )
            pts.append(
                (
                    f"kappa{kappa:.2f}",
                    dict(
                        q=Z3["q"],
                        eps=Z3["eps"],
                        kx=Z3["kx"],
                        grid=grid,
                        t_end=GKW_T_END,
                        dt_out=0.1,
                        geom_type="miller",
                        miller=mil,
                    ),
                    kappa,
                )
            )
    elif case == "z4":
        grid = GAM_GRIDS[gname]
        for q in Z4["q"] if gname == "base" else Z4["q_fine"]:
            t_end = min(gam_t_end(q, grid), 0.8 * recurrence_time(q, grid["nvpar"], grid["vpmax"]))
            pts.append(
                (
                    f"q{q:.2f}",
                    dict(
                        q=q,
                        eps=Z4["eps"],
                        kx=Z4["kx"],
                        grid=grid,
                        t_end=t_end,
                        dt_out=Z4["dt_sample"],
                    ),
                    q,
                )
            )
    return pts


def gkw_rundir(case, gname, label, t0=False):
    return cm.work("runs", "gkw", GROUP, f"{case}_{gname}", label + ("_t0" if t0 else ""))


def gkw_case(case, gname, cores):
    """Write, run (pool of ``cores``) and collect the GKW runs of one case."""
    pool = cm.CpuPool(cores)
    pts = gkw_points(case, gname)
    for label, kw, _ in pts:
        for t0 in (True, False):
            d = gkw_rundir(case, gname, label, t0)
            if cm.gkw_done(d):
                continue
            text, nr = gkw_zonal_deck(cores=16, t0_run=t0, **kw)
            cm.gkw_write(d, text)
            pool.submit(cm.gkw_command(nr), d, nr)
    pool.wait()
    gkw_collect(case, gname)


def gkw_collect(case, gname):
    pts = gkw_points(case, gname)
    ts, ys, vals, kxs = [], [], [], []
    for label, kw, val in pts:
        d0, d = gkw_rundir(case, gname, label, True), gkw_rundir(case, gname, label)
        if not (cm.gkw_done(d0) and cm.gkw_done(d)):
            print(f"  missing {d}", flush=True)
            continue
        _, p0, kx0 = cm.gkw_rhtest(d0)
        t, p, kx = cm.gkw_rhtest(d)
        ip = int(np.argmax(kx))
        assert abs(kx[ip] - kw["kx"]) < 1e-4 * kw["kx"], (kx, kw["kx"])
        ts.append(np.concatenate([[0.0], t]))
        ys.append(np.concatenate([[1.0], p[:, ip] / p0[0, ip]]))
        vals.append(val)
        kxs.append(kx[ip])
    t, y = cm.stack_traces(ts, ys)
    name = {"z1": "eps", "z2": "kx", "z3": "kappa", "z4": "q"}[case]
    grid = (GRIDS if case != "z4" else GAM_GRIDS)[gname]
    meta = dict(
        code="GKW",
        version=cm.GKW_VERSION,
        grid=grid,
        disp_par=DISP_PAR,
        dtim=GKW_DTIM,
        init="finit zonal: f = n F_M at the first kx (init.f90:1470)",
        phi0="from a 1e-6 one-step run",
        rundirs=cm.work("runs", "gkw", GROUP, f"{case}_{gname}"),
        kx=list(map(float, kxs)),
    )
    out = cm.cache_path(GROUP, f"gkw_{case}{'_fine' if gname == 'fine' else ''}.npz")
    cm.save_npz(out, t=t, y=y, meta=meta, **{name: np.array(vals)})
    print(f"wrote {out} ({len(vals)} points)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--code", required=True, choices=["gyaradax", "gkw"])
    ap.add_argument("--case", required=True, choices=["z1", "z2", "z3", "z4"])
    ap.add_argument("--grid", default="base", choices=["base", "fine", "wide"])
    ap.add_argument("--cores", type=int, default=32)
    ap.add_argument("--collect", action="store_true")
    args = ap.parse_args()

    from gyaradax.core.jax_config import enable_x64

    enable_x64()
    t0 = time.time()
    if args.code == "gyaradax":
        gyx_case(args.case, args.grid)
    elif args.collect:
        gkw_collect(args.case, args.grid)
    else:
        gkw_case(args.case, args.grid, args.cores)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
