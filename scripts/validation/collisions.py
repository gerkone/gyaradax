#!/usr/bin/env python
"""Collision cases of ``notebooks/validation/collisions.ipynb``: gyaradax and GKW runs.

Cases:

- ``c1``: collisional decay of the zonal residual (ion-ion pitch-angle scattering with
  momentum restoring; circular, q 1.4, k_x 0.01, eps 0.1 and 0.2).
- ``s1``: slowing down of a narrow fast pulse in velocity space (GKW manual, collisions
  chapter, "Direct benchmarks"), against the cold-beam ODE dU/dt = -nu_s(U) U.
- ``s2``: conservation of density, momentum and energy and relaxation to the Maxwellian
  of the null space, collisions only.

Caches: ``notebooks/validation/data/collisions/<code>_<case>[_fine].npz``.

Usage::

    python scripts/validation/collisions.py --code gyaradax --case c1 [--grid fine] [--bg ii|all]
    python scripts/validation/collisions.py --code gkw --case c1 [--grid fine] [--cores 32]
    python scripts/validation/collisions.py --code gyaradax --case s1
"""

import argparse
import os
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import erf, wofz

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm  # noqa: E402
import zonal_gam as zg  # noqa: E402

GROUP = "collisions"


def tau_ratio_xcd_brag():
    # tau_ii of xiao et al. over the braginskii tau_i
    return 2**1.5 / (3 * np.sqrt(np.pi))


def coll_xcd(t_over_tau, q, eps):
    # xcd (2007) eq. (26), t in tau_ii = m^(1/2) (2t)^(3/2) / (4 pi e^4 n lnl)
    b = eps**2 / q**2
    th = zg.theta_xcd(eps)
    gam = 0.585 * np.sqrt(eps) + 0.529 * eps
    return b / (1 + b) * (1 + (1 - th) / (th + b) * np.exp(-(1 + b) * gam / (th + b) * t_over_tau))


def tau_xcd(eps, q):
    # decay time of xcd (2007) eq. (26) in tau_ii
    b = eps**2 / q**2
    return (zg.theta_xcd(eps) + b) / ((1 + b) * (0.585 * np.sqrt(eps) + 0.529 * eps))


def coll_hr(t_over_tau_brag, q, eps):
    """Collisional part of Hinton-Rosenbluth PPCF 41 (1999) eqs. (22)-(23), (32); t in Braginskii tau_ii."""
    t = np.maximum(np.asarray(t_over_tau_brag, dtype=float), 1e-12)
    nubar = 0.61
    lam = np.log(16 * np.sqrt(eps / (nubar * t)))
    alpha = 1 + 1.6 * q**2 / np.sqrt(eps)
    beta = 3 * np.pi * q**2 * np.sqrt(nubar) / (eps * lam**1.5)
    x = beta / alpha * np.sqrt(t)
    # exp(x^2) erfc(x) without overflow
    return np.real(wofz(1j * x)) / alpha


def efold_time(t, y, q, eps, period=np.pi):
    """Time at which y, three times box-averaged over one GAM period, reaches phi_inf + (phi_R - phi_inf) / e.

    phi_R and phi_inf are the t = 0 and t = infinity values of XCD (2007) eq. (26).
    """
    b = eps**2 / q**2
    target = b / (1 + b) + (coll_xcd(0.0, q, eps) - b / (1 + b)) / np.e
    ys = cm.box_smooth(t, y, period)
    win = (t > 3 * period) & (t < t[-1] - 3 * period)
    above = np.flatnonzero(win & (ys >= target))
    # first time after which the smoothed trace stays below the target
    if len(above) == 0 or above[-1] + 1 >= len(t) or not win[above[-1] + 1]:
        return np.nan
    return float(t[above[-1] + 1])


def psi_maxwell(x):
    # maxwell integral, x = v / v_th,b (gkw manual, collisions chapter)
    return erf(x) - 2 * x / np.sqrt(np.pi) * np.exp(-(x**2))


def slowing_down_ode(t, u0, gamma, backgrounds=None):
    """Cold-beam U(t) from dU/dt = -nu_s(U) U (GKW units, Gamma = coll_freq).

    nu_s = (1 + m_a/m_b) psi(x) nu_0 with nu_0 = Gamma (v_th/v)^3 (NRL formulary; GKW manual,
    collisions chapter, "Direct benchmarks"); self collisions unless ``backgrounds`` is given
    (see :func:`nu_s_sum`).
    """
    bg = [(gamma, 1.0, 1.0)] if backgrounds is None else backgrounds
    sol = solve_ivp(
        lambda _, u: -nu_s_sum(u, bg) * u,
        (0, t[-1]),
        [u0],
        t_eval=t,
        rtol=1e-10,
        atol=1e-12,
    )
    return sol.y[0]


C1 = dict(q=1.4, kx=0.01, eps=(0.1, 0.2), nu=(1e-3, 2e-3), eps_fine=(0.1,), dt_sample=0.5)
C1_GRIDS = {
    "base": dict(ns=64, nvpar=96, nmu=16, vpmax=3.0),
    "fine": dict(ns=96, nvpar=144, nmu=24, vpmax=3.0),
}
# c1: pitch-angle scattering with the xu momentum correction; c1full: the full operator with xu terms
C1_OPS = {
    "c1": dict(
        coll_pitch_angle=True,
        coll_en_scatter=False,
        coll_friction=False,
        coll_mom_conservation=True,
        coll_ene_conservation=False,
    ),
    "c1full": dict(
        coll_pitch_angle=True,
        coll_en_scatter=True,
        coll_friction=True,
        coll_mom_conservation=True,
        coll_ene_conservation=True,
    ),
}


def c1_points(gname):
    return [
        (eps, nu) for eps in (C1["eps"] if gname == "base" else C1["eps_fine"]) for nu in C1["nu"]
    ]


def gyx_c1(gname, bg, case="c1"):
    """gyaradax c1 runs; ``bg`` 'ii' (ion-ion only, the theory model) or 'all' (adiabatic electrons too, as GKW)."""
    grid = C1_GRIDS[gname]
    coll = dict(coll_freq=0.0, **C1_OPS[case])
    if bg == "all":
        coll.update(
            coll_bg_mas=np.array([1.0, cm.ME_D]),
            coll_bg_signz=np.array([1.0, -1.0]),
            coll_bg_tmp=np.array([1.0, 1.0]),
            coll_bg_de=np.array([1.0, 1.0]),
            coll_bg_vthrat=np.array([1.0, np.sqrt(1 / cm.ME_D)]),
        )
    out = {}
    ts, ys, pts = [], [], c1_points(gname)
    for eps, nu in pts:
        coll["coll_freq"] = nu
        r = zg.zonal_run(
            C1["q"], eps, [C1["kx"]], grid, 1.2 / nu, dt_sample=C1["dt_sample"], coll=dict(coll)
        )
        ts.append(r["t"])
        ys.append(r["phi"][:, 0])
        out["dt"] = r["dt"]
        print(f"  eps={eps} nu={nu}: wall {r['wall']:.0f}s dt {r['dt']:.4f}", flush=True)
    t, y = cm.stack_traces(ts, ys)
    meta = zg._meta_gyx(
        grid,
        dict(
            q=C1["q"],
            kx=C1["kx"],
            geom="circ",
            dt=out["dt"],
            collisions=C1_OPS[case],
            background=bg,
            freq="coll_freq_override, coll_freq = nu",
        ),
    )
    tag = ("_fine" if gname == "fine" else "") + ("_bgall" if bg == "all" else "")
    path = cm.cache_path(GROUP, f"gyaradax_{case}{tag}.npz")
    cm.save_npz(path, t=t, y=y, eps=[p[0] for p in pts], nu=[p[1] for p in pts], meta=meta)
    print(f"wrote {path}", flush=True)


GKW_C1_DTIM = {"base": 0.02, "fine": 0.0125}


def gkw_c1_dir(gname, eps, nu, t0=False, case="c1"):
    return cm.work(
        "runs",
        "gkw",
        GROUP,
        f"{case}_{gname}",
        f"eps{eps:.2f}_nu{nu:g}" + ("_t0" if t0 else ""),
    )


def gkw_c1(gname, cores, case="c1"):
    """GKW c1 runs (pitch_angle + mom_conservation, freq_override); adiabatic electrons are a background in GKW."""
    pool = cm.CpuPool(cores)
    grid = C1_GRIDS[gname]
    op = C1_OPS[case]
    for eps, nu in c1_points(gname):
        coll = dict(
            freq_override=True,
            coll_freq=nu,
            pitch_angle=op["coll_pitch_angle"],
            en_scatter=op["coll_en_scatter"],
            friction_coll=op["coll_friction"],
            mom_conservation=op["coll_mom_conservation"],
            ene_conservation=op["coll_ene_conservation"],
            mass_conserve=False,
        )
        for t0 in (True, False):
            d = gkw_c1_dir(gname, eps, nu, t0, case)
            if cm.gkw_done(d):
                continue
            text, nr = zg.gkw_zonal_deck(
                C1["q"],
                eps,
                C1["kx"],
                grid,
                1.2 / nu,
                C1["dt_sample"],
                dtim=GKW_C1_DTIM[gname],
                coll=coll,
                cores=16,
                t0_run=t0,
            )
            cm.gkw_write(d, text)
            pool.submit(cm.gkw_command(nr), d, nr)
    pool.wait()
    gkw_c1_collect(gname, case)


def gkw_c1_collect(gname, case="c1"):
    ts, ys, pts = [], [], []
    for eps, nu in c1_points(gname):
        d0, d = gkw_c1_dir(gname, eps, nu, True, case), gkw_c1_dir(gname, eps, nu, False, case)
        if not (cm.gkw_done(d0) and cm.gkw_done(d)):
            print(f"  missing {d}", flush=True)
            continue
        _, p0, _ = cm.gkw_rhtest(d0)
        t, p, kx = cm.gkw_rhtest(d)
        ip = int(np.argmax(kx))
        ts.append(np.concatenate([[0.0], t]))
        ys.append(np.concatenate([[1.0], p[:, ip] / p0[0, ip]]))
        pts.append((eps, nu))
    t, y = cm.stack_traces(ts, ys)
    meta = dict(
        code="GKW",
        version=cm.GKW_VERSION,
        grid=C1_GRIDS[gname],
        dtim=GKW_C1_DTIM[gname],
        collisions=", ".join(k for k, v in C1_OPS[case].items() if v)
        + ", freq_override (coll_freq = nu)",
        background="ions and the adiabatic electrons (GKW nsps = nsp + 1, components.f90:1057)",
        rundirs=cm.work("runs", "gkw", GROUP, f"{case}_{gname}"),
    )
    path = cm.cache_path(GROUP, f"gkw_{case}{'_fine' if gname == 'fine' else ''}.npz")
    cm.save_npz(path, t=t, y=y, eps=[p[0] for p in pts], nu=[p[1] for p in pts], meta=meta)
    print(f"wrote {path}", flush=True)


def _uniform_setup(grid, coll, ns=8):
    """Geometry, params and precompute of a single kx = ky = 0 mode, near-uniform B, collisions only."""
    from gyaradax.core.params import GKParams
    from gyaradax.geometry import compute_geometry
    from gyaradax.operators.precompute import linear_precompute

    geom = compute_geometry(
        q=1.0,
        shat=0.01,
        eps=1e-6,
        ns=ns,
        nkx=1,
        nky=1,
        nvpar=grid["nvpar"],
        nmu=grid["nmu"],
        vpar_max=grid["vpmax"],
        kxmax=0.0,
        krhomax=0.0,
        Rref=1.0,
    )
    params = GKParams(
        dt=0.01,
        naverage=10**8,
        non_linear=False,
        disable_per_ky_norm=True,
        adiabatic_electrons=True,
        mas=1.0,
        signz=1.0,
        tmp=1.0,
        de=1.0,
        vthrat=1.0,
        rlt=0.0,
        rln=0.0,
        disp_par=0.0,
        disp_vp=0.0,
        disp_x=0.0,
        disp_y=0.0,
        backend="jax",
        sgr_dist=float(geom["sgr_dist"]),
        dvp=float(geom["dvp"]),
        kxmax=0.0,
        kymax=0.0,
        q=1.0,
        eps=1e-6,
        shat=0.01,
        collisions=True,
        coll_freq_override=True,
        **coll,
    )
    return geom, params, linear_precompute(geom, params)


def _moments(geom, df):
    vp = np.asarray(geom["vpgr"])[:, None, None]
    mu = np.asarray(geom["mugr"])[None, :, None]
    bn = np.asarray(geom["bn"])[None, None, :]
    w = np.asarray(geom["intvp"])[:, None, None] * np.asarray(geom["intmu"])[None, :, None] * bn
    f = np.asarray(df)[:, :, :, 0, 0].real
    vsq = vp**2 + 2 * mu * bn
    n = (w * f).sum((0, 1)).mean()
    p = (w * vp * f).sum((0, 1)).mean()
    e = (w * vsq * f).sum((0, 1)).mean()
    return n, p, e


S1 = dict(
    u0=3.0,
    width=0.2,
    gamma=0.01,
    t_end=600.0,
    dt_sample=2.0,
    dt_snap=50.0,
    grid=dict(nvpar=288, nmu=72, vpmax=4.5),
    grid_fine=dict(nvpar=384, nmu=96, vpmax=4.5),
)
S1_OPS = {
    "test_particle": dict(
        coll_pitch_angle=True,
        coll_en_scatter=True,
        coll_friction=True,
        coll_mom_conservation=False,
        coll_ene_conservation=False,
    ),
}


def gyx_s1(gname):
    """Narrow pulse at v_par = u0, v_perp = 0, test-particle operator; tracks U = <v_par> and the peak."""
    from dataclasses import replace

    import jax.numpy as jnp

    from gyaradax.solver.cfl import estimate_linear_timestep
    from gyaradax.solver.driver import gk_run
    from gyaradax.solver.rk4 import default_state

    grid = S1["grid"] if gname == "base" else S1["grid_fine"]
    geom, params, pre = _uniform_setup(grid, dict(coll_freq=S1["gamma"], **S1_OPS["test_particle"]))
    dt = min(0.5, 0.9 * float(estimate_linear_timestep(pre, params=params)))
    nsub = max(1, int(np.ceil(S1["dt_sample"] / dt)))
    dt = S1["dt_sample"] / nsub
    params = replace(params, dt=dt)
    vp = np.asarray(geom["vpgr"])[:, None, None]
    mu = np.asarray(geom["mugr"])[None, :, None]
    bn = np.asarray(geom["bn"])[None, None, :]
    vperp2 = 2 * mu * bn
    f0 = np.exp(-((vp - S1["u0"]) ** 2 + vperp2) / S1["width"] ** 2) * np.ones_like(bn)
    df = jnp.asarray(f0[:, :, :, None, None].astype(complex))
    state = default_state(nky=1)
    ts, us, peaks, mom, snaps, tsnap = [], [], [], [], [], []
    vpg = np.asarray(geom["vpgr"])
    t0 = time.time()
    for i in range(int(round(S1["t_end"] / S1["dt_sample"])) + 1):
        n, p, e = _moments(geom, df)
        ts.append(float(state.time))
        us.append(p / n)
        mom.append((n, p, e))
        # peak of the v_par profile at the lowest v_perp
        prof = np.asarray(df)[:, 0, 0, 0, 0].real
        j = int(np.argmax(prof))
        if 0 < j < len(vpg) - 1:
            a, b, c = prof[j - 1], prof[j], prof[j + 1]
            peaks.append(vpg[j] + 0.5 * (a - c) / (a - 2 * b + c) * (vpg[1] - vpg[0]))
        else:
            peaks.append(vpg[j])
        if i % int(round(S1["dt_snap"] / S1["dt_sample"])) == 0:
            snaps.append(np.asarray(df)[:, :, 0, 0, 0].real.astype(np.float32))
            tsnap.append(float(state.time))
        if i * S1["dt_sample"] >= S1["t_end"]:
            break
        df, _, _, state = gk_run(df, geom, params, state, nsub, pre=pre)
    meta = dict(
        code="gyaradax",
        grid=grid,
        ns=8,
        dt=dt,
        op=S1_OPS["test_particle"],
        gamma=S1["gamma"],
        u0=S1["u0"],
        width=S1["width"],
        geometry="circ q 1 eps 1e-6, kx = ky = 0",
        init="f = exp(-((v_par - u0)^2 + v_perp^2) / width^2)",
        wall=time.time() - t0,
    )
    path = cm.cache_path(GROUP, f"gyaradax_s1{'_fine' if gname == 'fine' else ''}.npz")
    cm.save_npz(
        path,
        t=ts,
        u=us,
        peak=peaks,
        mom=np.array(mom),
        f=np.array(snaps),
        t_f=tsnap,
        vpar=vpg,
        vperp=np.sqrt(2 * np.asarray(geom["mugr"])),
        meta=meta,
    )
    print(f"wrote {path}", flush=True)


S2 = dict(gamma=0.05, t_end=400.0, dt_sample=1.0, grid=dict(nvpar=64, nmu=32, vpmax=4.0))
S2_OPS = {
    "pitch": dict(
        coll_pitch_angle=True,
        coll_en_scatter=False,
        coll_friction=False,
        coll_mom_conservation=False,
        coll_ene_conservation=False,
    ),
    "test_particle": dict(
        coll_pitch_angle=True,
        coll_en_scatter=True,
        coll_friction=True,
        coll_mom_conservation=False,
        coll_ene_conservation=False,
    ),
    "conserving": dict(
        coll_pitch_angle=True,
        coll_en_scatter=True,
        coll_friction=True,
        coll_mom_conservation=True,
        coll_ene_conservation=True,
    ),
}


def gyx_s2():
    """Collisions-only relaxation of a non-Maxwellian perturbation under three operator variants."""
    from dataclasses import replace

    import jax.numpy as jnp

    from gyaradax.solver.cfl import estimate_linear_timestep
    from gyaradax.solver.driver import gk_run
    from gyaradax.solver.rk4 import default_state

    res = {}
    for name, op in S2_OPS.items():
        geom, params, pre = _uniform_setup(S2["grid"], dict(coll_freq=S2["gamma"], **op))
        dt = min(0.2, 0.9 * float(estimate_linear_timestep(pre, params=params)))
        nsub = max(1, int(np.ceil(S2["dt_sample"] / dt)))
        params = replace(params, dt=S2["dt_sample"] / nsub)
        vp = np.asarray(geom["vpgr"])[:, None, None]
        mu = np.asarray(geom["mugr"])[None, :, None]
        bn = np.asarray(geom["bn"])[None, None, :]
        vperp2 = 2 * mu * bn
        fm = np.exp(-(vp**2 + vperp2)) / np.pi**1.5
        # density, flow, temperature, anisotropy and skewness parts
        h = (
            0.3
            + 0.5 * vp
            + 0.2 * (vp**2 + vperp2 - 1.5)
            + 0.4 * (vp**2 - 0.5 * vperp2)
            + 0.2 * vp**3
        )
        df = jnp.asarray((h * fm)[:, :, :, None, None].astype(complex))
        state = default_state(nky=1)
        ts, mom, dist = [], [], []
        w = np.asarray(geom["intvp"])[:, None, None] * np.asarray(geom["intmu"])[None, :, None] * bn
        vsq = vp**2 + vperp2
        # null space: f_m (test particle) or f_m, v_par f_m, v^2 f_m (conserving)
        basis = [fm, vp * fm, vsq * fm] if name == "conserving" else [fm]
        gram = np.array([[np.sum(w * bi * bj / fm) for bj in basis] for bi in basis])
        for i in range(int(round(S2["t_end"] / S2["dt_sample"])) + 1):
            f = np.asarray(df)[:, :, :, 0, 0].real
            ts.append(float(state.time))
            mom.append(_moments(geom, df))
            if i == 0:
                rhs = np.array([np.sum(w * f * b / fm) for b in basis])
                f_null = sum(c * b for c, b in zip(np.linalg.solve(gram, rhs), basis))
            if name == "pitch":
                dist.append(np.nan)
            else:
                dist.append(np.sqrt(np.sum(w * (f - f_null) ** 2) / np.sum(w * f_null**2)))
            if i * S2["dt_sample"] >= S2["t_end"]:
                break
            df, _, _, state = gk_run(df, geom, params, state, nsub, pre=pre)
        res[name] = dict(t=np.array(ts), mom=np.array(mom), dist=np.array(dist))
        print(
            f"  {name}: final dist {dist[-1]:.3e}, moments {np.array(mom[-1]) - np.array(mom[0])}",
            flush=True,
        )
    meta = dict(
        code="gyaradax",
        grid=S2["grid"],
        ns=8,
        gamma=S2["gamma"],
        ops=S2_OPS,
        init="(0.3 + 0.5 v_par + 0.2 (v^2 - 1.5) + 0.4 (v_par^2 - v_perp^2 / 2) + 0.2 v_par^3) F_M",
    )
    arrays = {}
    for name, r in res.items():
        for k, v in r.items():
            arrays[f"{name}_{k}"] = v
    path = cm.cache_path(GROUP, "gyaradax_s2.npz")
    cm.save_npz(path, meta=meta, **arrays)
    print(f"wrote {path}", flush=True)


def nu_s_sum(v, backgrounds):
    # slowing-down frequency of an ion at speed v (ion thermal units) summed over backgrounds
    v = np.asarray(v, float)
    return sum((1 + mr) * psi_maxwell(v * vr) * g / v**3 for g, mr, vr in backgrounds)


GKW_S1 = dict(dtim=0.02, t_seg=10.0, snap_every=5, grid=S1["grid"])


def gkw_s1(cores=16):
    """GKW S1: the pulse written to a restart file at (kx, ky) = (0, 0), run in segments of t_seg.

    GKW needs the adiabatic-electron species block, which is also a collision background;
    its Gamma^(i/e) is read from GKW's CollFreqs output.
    """
    import subprocess

    g = GKW_S1["grid"]
    nv, nm, ns = g["nvpar"], g["nmu"], 8
    d = cm.work("runs", "gkw", GROUP, "s1_base")
    geom = dict(geom_type="circ", q=1.0, shat=1.0, eps=1e-4)
    sp = [
        dict(mass=1.0, z=1.0, temp=1.0, dens=1.0, rlt=0.0, rln=0.0),
        dict(mass=cm.ME_D, z=-1.0, temp=1.0, dens=1.0, rlt=0.0, rln=0.0),
    ]
    op = S1_OPS["test_particle"]
    coll = dict(
        freq_override=True,
        coll_freq=S1["gamma"],
        pitch_angle=op["coll_pitch_angle"],
        en_scatter=op["coll_en_scatter"],
        friction_coll=op["coll_friction"],
        mom_conservation=False,
        ene_conservation=False,
        mass_conserve=False,
    )
    nseg = int(round(GKW_S1["t_seg"] / GKW_S1["dtim"]))
    ctrl = dict(dtim=GKW_S1["dtim"], ntime=1, naverage=nseg, disp_par=0.0)
    grid = dict(ns=ns, nvpar=nv, nmu=nm, nx=1, nmod=2, nsp=1, vpmax=g["vpmax"])
    text, nr = cm.gkw_input(
        geom,
        sp,
        grid,
        ctrl,
        dict(mode_box=True, krhomax=0.05, ikxspace=1),
        dict(beta=0.0, adiabatic_electrons=True, amp_init=1e-4, finit="zero"),
        collisions=coll,
        cores=cores,
    )
    probe = d + "_probe"
    if not os.path.exists(os.path.join(probe, "vperp.dat")):
        cm.gkw_write(probe, text.replace(f"naverage = {nseg}", "naverage = 1"))
        subprocess.run(["bash", "-c", cm.gkw_command(nr)], cwd=probe, check=True)
    vperp = np.loadtxt(os.path.join(probe, "vperp.dat"), ndmin=2)[:, 0]
    freqs = np.loadtxt(os.path.join(probe, "CollFreqs"), ndmin=2)
    gam_ie = float(freqs[(freqs[:, 0] == 1) & (freqs[:, 1] == 2), 2][0])
    vp = -g["vpmax"] + (np.arange(nv) + 0.5) * 2 * g["vpmax"] / nv
    f0 = np.exp(-((vp[:, None] - S1["u0"]) ** 2 + vperp[None, :] ** 2) / S1["width"] ** 2)
    fds = np.zeros((nv, nm, ns, 1, 2, 1), complex)
    fds[:, :, :, 0, 0, 0] = f0[:, :, None]
    cm.gkw_write(d, text.replace("read_file = .false.", "read_file = .true."))
    w = vperp[None, :] * np.ones((nv, 1))
    ts, us, snaps, tsnap = [], [], [], []
    nsteps = int(round(S1["t_end"] / GKW_S1["t_seg"]))
    for k in range(nsteps + 1):
        f = fds[:, :, 0, 0, 0, 0].real
        ts.append(k * GKW_S1["t_seg"])
        us.append((w * f * vp[:, None]).sum() / (w * f).sum())
        if k % GKW_S1["snap_every"] == 0:
            snaps.append(f.astype(np.float32))
            tsnap.append(ts[-1])
        if k == nsteps:
            break
        fds.reshape(-1, order="F").astype("<c16").tofile(os.path.join(d, "FDS"))
        with open(os.path.join(d, "FDS.dat"), "w") as fh:
            fh.write(
                f"&RESTART\n DTIM= {GKW_S1['dtim']!r},\n TIME= {ts[-1]!r},\n NT_COMPLETE={k},\n"
                f" NT_REMAIN=1,\n NX_RST=1,\n NMOD_RST=2,\n NUMBER_OF_SPECIES_RST=1,\n FILE_COUNT={k},\n /\n"
            )
        subprocess.run(["bash", "-c", cm.gkw_command(nr)], cwd=d, check=True)
        fds = np.fromfile(os.path.join(d, "FDS"), "<c16").reshape(nv, nm, ns, 1, 2, 1, order="F")
        print(f"  t={ts[-1] + GKW_S1['t_seg']:.0f} U={us[-1]:.4f}", flush=True)
    meta = dict(
        code="GKW",
        version=cm.GKW_VERSION,
        grid=dict(g, nmu_vperp_max=float(vperp[-1] + vperp[0])),
        ns=ns,
        dt=GKW_S1["dtim"],
        op=op,
        gamma=S1["gamma"],
        gamma_ie=gam_ie,
        u0=S1["u0"],
        width=S1["width"],
        backgrounds="ions (Gamma) and the adiabatic electrons (Gamma^(i/e) from CollFreqs)",
        init="pulse written to the restart file FDS at kx = ky = 0, run in segments of t_seg",
        rundir=d,
    )
    path = cm.cache_path(GROUP, "gkw_s1.npz")
    cm.save_npz(path, t=ts, u=us, f=np.array(snaps), t_f=tsnap, vpar=vp, vperp=vperp, meta=meta)
    print(f"wrote {path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--code", required=True, choices=["gyaradax", "gkw"])
    ap.add_argument("--case", required=True, choices=["c1", "c1full", "s1", "s2"])
    ap.add_argument("--grid", default="base", choices=["base", "fine"])
    ap.add_argument("--bg", default="ii", choices=["ii", "all"])
    ap.add_argument("--cores", type=int, default=32)
    ap.add_argument("--collect", action="store_true")
    args = ap.parse_args()

    from gyaradax.core.jax_config import enable_x64

    enable_x64()
    t0 = time.time()
    if args.code == "gyaradax":
        if args.case in C1_OPS:
            gyx_c1(args.grid, args.bg, args.case)
        else:
            {"s1": lambda: gyx_s1(args.grid), "s2": gyx_s2}[args.case]()
    elif args.case == "s1":
        gkw_s1()
    elif args.case not in C1_OPS:
        raise SystemExit("s2 runs in gyaradax only")
    elif args.collect:
        gkw_c1_collect(args.grid, args.case)
    else:
        gkw_c1(args.grid, args.cores, args.case)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
