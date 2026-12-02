#!/usr/bin/env python
"""Kinetic-species cases of ``notebooks/validation/kinetic.ipynb``: the ion acoustic wave.

Case ``k1``: ion acoustic wave with ion Landau damping in a near-uniform plasma (ky = 0,
k_x = k_perp, periodic in s, k_par = 1/(q R) for the m = 1 harmonic), kinetic ions and
adiabatic electrons, electrostatic, against the exact dispersion relation
1/tau + Gamma_0(b) [1 + xi Z(xi)] + 1 - Gamma_0(b) = 0. Two scans: k_x at T_e = T_i
(``k1kx``) and T_e / T_i (``k1``; gyaradax runs only T_e = T_i, see the notebook).

The module also holds the uniform-plasma dispersion relation and run used by
``electromagnetic.py``.

Usage::

    python scripts/validation/kinetic.py --case k1kx [--grid fine]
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

GROUP = "kinetic"


def zfun(x):
    return 1j * np.sqrt(np.pi) * wofz(x)


def uniform_dispersion(om, kperp, kpar, beta, species, tau_ad=None):
    """Uniform-plasma gyrokinetic dispersion function in GKW units.

    With ``P = sum Z^2 n/T Gamma_0 (1 + xi Z(xi))`` and ``Q = sum Z^2 n/T (1 - Gamma_0)``,
    ``xi = omega / (k_par sqrt(T/m))``, ``b = k_perp^2 m T / (2 Z^2)``:
    ``beta = 0``: ``P + Q (+ n_e/T_e for adiabatic electrons)``;
    ``beta > 0``: ``2 beta omega^2 P Q - k_perp^2 k_par^2 (P + Q)`` (A_par, derived in the notebook).

    Args:
        om: Complex frequency in v_th,ref / R_ref.
        kperp, kpar: Wavenumbers in 1/rho_ref and 1/R_ref.
        beta: Reference beta.
        species: list of ``(mass, charge, temperature, density)``.
        tau_ad: T_e / T_ref of adiabatic electrons (density = sum Z n), or None.

    Returns:
        D(omega).
    """
    p, qq = 0j, 0.0
    for m, z, t, n in species:
        vr = np.sqrt(t / m)
        g0 = i0e(0.5 * kperp**2 * m * t / z**2)
        xi = om / (kpar * vr)
        p = p + z * z * n / t * g0 * (1 + xi * zfun(xi))
        qq = qq + z * z * n / t * (1 - g0)
    if beta == 0:
        ad = 0.0 if tau_ad is None else sum(z * n for _, z, _, n in species) / tau_ad
        return p + qq + ad
    return 2 * beta * om**2 * p * qq - kperp**2 * kpar**2 * (p + qq)


def dispersion_root(kperp, kpar, beta, species, guess, tau_ad=None):
    """Complex root of :func:`uniform_dispersion` near ``guess``."""
    scale = 1.0 if beta == 0 else kperp**2 * kpar**2

    def f(x):
        d = uniform_dispersion(x[0] + 1j * x[1], kperp, kpar, beta, species, tau_ad) / scale
        return [d.real, d.imag]

    sol = fsolve(f, [guess.real, guess.imag], xtol=1e-13)
    return sol[0] + 1j * sol[1]


def iaw_root(kx, tau, kpar=1.0):
    """Least-damped ion acoustic root (kinetic ions, adiabatic electrons), followed from tau = 30 down to ``tau``."""
    ions = [(1.0, 1.0, 1.0, 1.0)]
    taus = np.geomspace(30.0, tau, 40) if tau < 30 else [tau]
    g = kpar * np.sqrt(30.0 / 2 + 1.5) * (1 - 1e-3j)
    for t in taus:
        g = dispersion_root(kx, kpar, 0.0, ions, g, tau_ad=t)
    return g


def iaw_root_kx(kx_list, tau, kpar=1.0):
    """IAW root along a k_x scan, followed from the smallest k_x."""
    out = []
    g = iaw_root(kx_list[0], tau, kpar)
    prev = kx_list[0]
    for kx in kx_list:
        for kk in np.linspace(prev, kx, 10):
            g = dispersion_root(kk, kpar, 0.0, [(1.0, 1.0, 1.0, 1.0)], g, tau_ad=tau)
        out.append(g)
        prev = kx
    return np.array(out)


def fit_wave(t, a, t0, t_max, m=4):
    _, g = cm.fit_oscillation(t, a, t0, t_max, m=m)
    t1 = min(t_max, t0 + 10.0 / max(abs(g), 1e-12))
    return cm.fit_oscillation(t, a, t0, max(t1, t0 + 0.4 * (t_max - t0)), m=m)


def uniform_run(
    kx,
    grid,
    t_end,
    dt_sample,
    species,
    adiabatic,
    beta=0.0,
    init="ion_density",
    q=1.0,
    eps=1e-3,
    shat=0.01,
    disp_par=1.0,
    dt_safety=0.9,
):
    """gyaradax run at ky = 0, one k_x (nkx 3), periodic in s; returns the m = 1 projections of phi and A_par.

    Args:
        kx: Radial wavenumber (= k_perp, |grad psi| = 1) in 1/rho_ref.
        grid: ``ns``, ``nvpar``, ``nmu``, ``vpmax``.
        t_end: Final time.
        dt_sample: Sampling interval (rounded to a whole number of steps).
        species: list of dicts ``mass``, ``z``, ``temp``, ``dens`` (ions first).
        adiabatic: Adiabatic electrons (then ``species`` holds the ions only).
        beta: Reference beta; A_par is evolved when > 0.
        init: ``ion_density`` (n_i F_M exp(2 pi i s)) or ``electron_current`` (v_par F_M exp(2 pi i s)).
        q, eps, shat: Circular geometry (eps small: near-uniform B).
        disp_par: Parallel dissipation.
        dt_safety: Fraction of the linear CFL estimate.

    Returns:
        Dict with ``t``, ``phi``, ``apar`` (complex projections), ``kpar``, ``kperp``, ``dt`` and ``wall``.
    """
    from dataclasses import replace

    import jax.numpy as jnp

    from gyaradax.core.params import GKParams
    from gyaradax.geometry import compute_geometry
    from gyaradax.operators.fields import _compute_fields
    from gyaradax.operators.precompute import linear_precompute
    from gyaradax.solver.cfl import estimate_linear_timestep
    from gyaradax.solver.driver import _ensure_species_arrays, gk_run
    from gyaradax.solver.rk4 import default_state

    ns = grid["ns"]
    geom = compute_geometry(
        q=q,
        shat=shat,
        eps=eps,
        ns=ns,
        nkx=3,
        nky=1,
        nvpar=grid["nvpar"],
        nmu=grid["nmu"],
        vpar_max=grid["vpmax"],
        kxmax=kx,
        krhomax=0.0,
        Rref=1.0,
    )
    arr = (
        (lambda k: jnp.array([float(s[k]) for s in species]))
        if not adiabatic
        else (lambda k: float(species[0][k]))
    )
    mas, z, tmp, de = arr("mass"), arr("z"), arr("temp"), arr("dens")
    vth = jnp.sqrt(tmp / mas) if not adiabatic else float(np.sqrt(tmp / mas))
    zero = jnp.zeros(len(species)) if not adiabatic else 0.0
    kw = dict(
        dt=1e-3,
        naverage=10**8,
        non_linear=False,
        disable_per_ky_norm=True,
        adiabatic_electrons=adiabatic,
        nlapar=beta > 0,
        beta=beta,
        mas=mas,
        signz=z,
        tmp=tmp,
        de=de,
        vthrat=vth,
        rlt=zero,
        rln=zero,
        disp_par=disp_par,
        disp_vp=0.0,
        disp_x=0.0,
        disp_y=0.0,
        idisp=2,
        backend="jax",
        sgr_dist=float(geom["sgr_dist"]),
        dvp=float(geom["dvp"]),
        kxmax=kx,
        kymax=0.0,
        q=q,
        eps=eps,
        shat=shat,
    )
    params = GKParams(**kw)
    if not adiabatic:
        geom = _ensure_species_arrays(geom, params)
    pre = linear_precompute(geom, params)
    dt = dt_safety * float(estimate_linear_timestep(pre, params=params))
    nsub = max(1, int(np.ceil(dt_sample / dt)))
    dt = dt_sample / nsub
    params = replace(params, dt=dt)
    pre = linear_precompute(geom, params)

    s = np.asarray(geom["sgrid"])
    vp = np.asarray(geom["vpgr"])
    mu = np.asarray(geom["mugr"])
    bn = np.asarray(geom["bn"])
    fm = np.exp(-(vp[:, None, None] ** 2 + 2 * mu[None, :, None] * bn[None, None, :])) / np.pi**1.5
    mode = np.exp(2j * np.pi * s)[None, None, :]
    shape = (len(vp), len(mu), ns, 3, 1)
    if adiabatic:
        df = np.zeros(shape, complex)
        df[:, :, :, 2, 0] = 1e-4 * fm * mode
    else:
        df = np.zeros((len(species),) + shape, complex)
        if init == "ion_density":
            df[0, :, :, :, 2, 0] = 1e-4 * fm * mode
        else:
            df[1, :, :, :, 2, 0] = 1e-3 * vp[:, None, None] * fm * mode
    df = jnp.asarray(df)
    proj = jnp.asarray(np.exp(-2j * np.pi * s) * float(np.asarray(geom["ints"])[0]))
    state = default_state(nky=1)
    nsamp = int(round(t_end / dt_sample))
    ts, ph, ap = [], [], []
    t0 = time.time()
    for i in range(nsamp + 1):
        phi, apar, _ = _compute_fields(df, geom, params, pre)
        ts.append(float(state.time))
        ph.append(complex(jnp.sum(phi[:, 2, 0] * proj)))
        ap.append(complex(jnp.sum(apar[:, 2, 0] * proj)) if apar is not None else 0j)
        if i == nsamp:
            break
        df, _, _, state = gk_run(df, geom, params, state, nsub, pre=pre)
    kpar = 2 * np.pi * float(np.mean(np.asarray(geom["ffun"])))
    kperp = float(np.sqrt(np.mean(np.asarray(geom["little_g"])[:, 2]))) * kx
    return dict(
        t=np.array(ts),
        phi=np.array(ph),
        apar=np.array(ap),
        kpar=kpar,
        kperp=kperp,
        dt=dt,
        wall=time.time() - t0,
    )


def meta_gyx(grid, extra):
    import gyaradax

    root = os.path.dirname(os.path.dirname(os.path.abspath(gyaradax.__file__)))
    return dict(code="gyaradax", path=root, grid=grid, backend="jax", **extra)


K1_GRIDS = {
    "base": dict(ns=32, nvpar=128, nmu=16, vpmax=4.0),
    "fine": dict(ns=64, nvpar=256, nmu=24, vpmax=5.0),
}
K1 = dict(
    kx_scan=(0.05, 0.3, 0.6, 1.0, 1.5),
    kx_fine=(0.05, 1.0),
    tau_scan=(1.0, 2.0, 3.0, 5.0, 10.0),
    tau_fine=(3.0,),
    kx_tau=0.05,
    q=0.05,
    t_end=2.0,
    dt_sample=0.0025,
)
ION = [dict(mass=1.0, z=1.0, temp=1.0, dens=1.0)]


def gyx_k1tau(gname):
    """T_e/T_i scan: gyaradax adiabatic electrons take T_e = T_i, so the ions get charge Z = tau and k_x Z.

    The dispersion relation Z n/T + Z^2 n/T [Gamma_0(b)(1 + xi Z(xi)) + 1 - Gamma_0(b)] = 0 of that
    run, with b = k_x^2 m T / (2 Z^2) and xi independent of Z, is the tau = Z relation at k_x.
    """
    grid = K1_GRIDS[gname]
    taus = K1["tau_scan"] if gname == "base" else K1["tau_fine"]
    ts, ys, kpar = [], [], []
    for tau in taus:
        ion = [dict(mass=1.0, z=tau, temp=1.0, dens=1.0)]
        r = uniform_run(
            K1["kx_tau"] * tau, grid, K1["t_end"], K1["dt_sample"], ion, adiabatic=True, q=K1["q"]
        )
        ts.append(r["t"])
        ys.append(r["phi"] / r["phi"][0])
        kpar.append(r["kpar"])
        print(
            f"  tau={tau}: wall {r['wall']:.0f}s dt {r['dt']:.2e} kpar {r['kpar']:.6f}", flush=True
        )
    t, y = cm.stack_traces(ts, ys)
    meta = meta_gyx(
        grid,
        dict(
            q=K1["q"],
            eps=1e-3,
            kx=K1["kx_tau"],
            disp_par=1.0,
            kpar=kpar,
            init="ion density F_M exp(2 pi i s) at +kx",
            electrons="adiabatic; tau through ion charge Z = tau and k_x Z (docstring)",
        ),
    )
    path = cm.cache_path(GROUP, f"gyaradax_k1{'_fine' if gname == 'fine' else ''}.npz")
    cm.save_npz(path, t=t, y=y, te_ti=taus, meta=meta)
    print(f"wrote {path}", flush=True)


def gyx_k1kx(gname):
    grid = K1_GRIDS[gname]
    kxs = K1["kx_scan"] if gname == "base" else K1["kx_fine"]
    ts, ys, kpar, kperp = [], [], [], []
    for kx in kxs:
        r = uniform_run(kx, grid, K1["t_end"], K1["dt_sample"], ION, adiabatic=True, q=K1["q"])
        ts.append(r["t"])
        ys.append(r["phi"] / r["phi"][0])
        kpar.append(r["kpar"])
        kperp.append(r["kperp"])
        print(f"  kx={kx}: wall {r['wall']:.0f}s dt {r['dt']:.5f} kpar {r['kpar']:.6f}", flush=True)
    t, y = cm.stack_traces(ts, ys)
    meta = meta_gyx(
        grid,
        dict(
            q=K1["q"],
            eps=1e-3,
            tau=1.0,
            disp_par=1.0,
            init="ion density F_M exp(2 pi i s) at +kx",
            electrons="adiabatic (T_e = T_i)",
            kpar=kpar,
            kperp=kperp,
        ),
    )
    path = cm.cache_path(GROUP, f"gyaradax_k1kx{'_fine' if gname == 'fine' else ''}.npz")
    cm.save_npz(path, t=t, y=y, kx=kxs, meta=meta)
    print(f"wrote {path}", flush=True)


def gkw_kykxs(rundir, field="Phi"):
    """Complex (nmod, nx, ns) fields of every output window from GKW's binary ``<field>_kykxs`` files."""
    import glob

    files = sorted(glob.glob(os.path.join(rundir, f"{field}_kykxs*_real")))
    out = []
    for fr in files:
        re = np.fromfile(fr, "<f8")
        im = np.fromfile(fr.replace("_real", "_imag"), "<f8")
        out.append(re + 1j * im)
    return np.array(out)


def _per_window(f, ns):
    # fortran order (nmod, nx, ns) of each window
    return np.array([w.reshape(2, 3, ns, order="F") for w in f])


def gkw_uniform_deck(
    kx, grid, t_end, dt_out, dtim, species, adiabatic, beta=0.0, q=K1["q"], te=1.0, cores=16
):
    """GKW deck of the near-uniform ky = 0 case with binary kykxs field output; returns (text, ranks).

    The deck carries ``finit = gam``; the runs start from a restart file instead (:func:`gkw_restart_start`),
    since GKW's s-dependent starts are flat in velocity.
    """
    import zonal_gam as zg

    shat, krho = zg.gkw_mode(q, 1e-3, kx, "circ")
    geom = dict(geom_type="circ", q=q, shat=shat, eps=1e-3)
    naverage = max(1, int(round(dt_out / dtim)))
    ntime = int(round(t_end / (naverage * dtim)))
    control = dict(
        dtim=dtim,
        ntime=ntime,
        naverage=naverage,
        disp_par=1.0,
        disp_vp=0.0,
        nlapar=beta > 0,
        io_format="binary",
    )
    spc = dict(beta=beta, adiabatic_electrons=adiabatic, amp_init=1e-4, finit="gam")
    sp = [
        dict(mass=s["mass"], z=s["z"], temp=s["temp"], dens=s["dens"], rlt=0.0, rln=0.0)
        for s in species
    ]
    nsp = len(sp)
    if adiabatic:
        sp.append(dict(mass=cm.ME_D, z=-1.0, temp=te, dens=1.0, rlt=0.0, rln=0.0))
    g = dict(nx=3, nmod=2, nperiod=1, nsp=nsp, **grid)
    diag = dict(kykxs_phi=True, kykxs_apar=beta > 0, out3d_interval=1)
    return cm.gkw_input(
        geom,
        sp,
        g,
        control,
        dict(mode_box=True, krhomax=krho, ikxspace=1),
        spc,
        cores=cores,
        extra={"diagnostic": diag},
    )


def gkw_project(rundir, ns, field="Phi"):
    f = _per_window(gkw_kykxs(rundir, field), ns)
    # gkw s grid for nperiod 1
    s = (np.arange(ns) + 0.5) / ns - 0.5
    return (f[:, 0, 2, :] * np.exp(-2j * np.pi * s)[None, :]).mean(1)


def gkw_restart_start(rundir, text, nsp, grid, init, amp=1e-4, cores=16):
    """GKW run from a written restart file: an m = 1 start with the code's own F_M.

    A one-step ``finit = zonal`` probe gives F_M (GKW fills the ions at the first kx with
    i amp F_M / 2). The start ``init`` (``ion_density`` or ``electron_current``) is written
    to ``FDS`` (restart_file_version 2: global complex array in Fortran order
    (nvpar, nmu, ns, nx, nmod, nsp), checked against GKW's own dumps) with ``FDS.dat`` at
    t = 0, and the run reads it with ``read_file``.
    """
    import re
    import subprocess

    ns, nv, nm = grid["ns"], grid["nvpar"], grid["nmu"]
    probe = rundir + "_probe"
    ptext = re.sub(r" finit = '\w+'", " finit = 'zonal'", text)
    ptext = re.sub(r" ntime = \d+", " ntime = 1", ptext)
    ptext = re.sub(r" naverage = \d+", " naverage = 1", ptext)
    ptext = re.sub(r" dtim = [0-9.e-]+", " dtim = 1e-12", ptext)
    ptext = ptext.replace("io_format = 'binary'", "io_format = 'ascii'")
    ptext = re.sub(r" kykxs_\w+ = \.true\.", " kykxs_phi = .false.", ptext)
    if not os.path.exists(os.path.join(probe, "FDS")):
        cm.gkw_write(probe, ptext)
        nr = int(re.search(r"n_procs_s = (\d+)", ptext).group(1)) * int(
            re.search(r"n_procs_vpar = (\d+)", ptext).group(1)
        )
        nr *= int(re.search(r"n_procs_mu = (\d+)", ptext).group(1))
        m = re.search(r"n_procs_sp = (\d+)", ptext)
        nr *= int(m.group(1)) if m else 1
        subprocess.run(["bash", "-c", cm.gkw_command(nr)], cwd=probe, check=True)
    f = np.fromfile(os.path.join(probe, "FDS"), "<c16").reshape(nv, nm, ns, 3, 2, nsp, order="F")
    fm = np.abs(f[:, :, :, 2, 0, 0]) / (amp / 2)
    sgr = (np.arange(ns) + 0.5) / ns - 0.5
    mode = np.exp(2j * np.pi * sgr)[None, None, :]
    new = np.zeros_like(f)
    if init == "ion_density":
        new[:, :, :, 2, 0, 0] = amp * fm * mode
    else:
        vp = (-grid["vpmax"] + (np.arange(nv) + 0.5) * 2 * grid["vpmax"] / nv)[:, None, None]
        new[:, :, :, 2, 0, 1] = 10 * amp * vp * fm * mode
    cm.gkw_write(rundir, text.replace("read_file = .false.", "read_file = .true."))
    new.reshape(-1, order="F").astype("<c16").tofile(os.path.join(rundir, "FDS"))
    dtim = float(re.search(r" dtim = ([0-9.e-]+)", text).group(1))
    ntime = int(re.search(r" ntime = (\d+)", text).group(1))
    with open(os.path.join(rundir, "FDS.dat"), "w") as fh:
        fh.write(
            f"&RESTART\n DTIM= {dtim!r},\n TIME= 0.0,\n NT_COMPLETE=0,\n NT_REMAIN={ntime},\n NX_RST=3,\n"
            f" NMOD_RST=2,\n NUMBER_OF_SPECIES_RST={nsp},\n FILE_COUNT=0,\n /\n"
        )


GKW_K1_DTIM = {"base": 0.00125, "fine": 0.000625}


def gkw_k1(case, gname, cores=32):
    """GKW K1 runs (k_x scan or tau scan with the ion charge mapping), then the cache."""
    grid = K1_GRIDS[gname]
    if case == "k1kx":
        pts = [
            (f"kx{kx:.3f}", kx, 1.0) for kx in (K1["kx_scan"] if gname == "base" else K1["kx_fine"])
        ]
    else:
        pts = [
            (f"tau{t:.1f}", K1["kx_tau"], t)
            for t in (K1["tau_scan"] if gname == "base" else K1["tau_fine"])
        ]
    pool = cm.CpuPool(cores)
    dirs = []
    for label, kx, te in pts:
        d = cm.work("runs", "gkw", GROUP, f"{case}_{gname}", label)
        dirs.append(d)
        if cm.gkw_done(d):
            continue
        text, nr = gkw_uniform_deck(
            kx, grid, K1["t_end"], K1["dt_sample"], GKW_K1_DTIM[gname], ION, adiabatic=True, te=te
        )
        gkw_restart_start(d, text, 1, grid, "ion_density")
        pool.submit(cm.gkw_command(nr), d, nr)
    pool.wait()
    ys = []
    for d in dirs:
        p = gkw_project(d, grid["ns"])
        ys.append(p / p[0])
    n = min(len(y) for y in ys)
    dt_out = K1["dt_sample"]
    t = dt_out * np.arange(1, n + 1)
    key = "kx" if case == "k1kx" else "te_ti"
    vals = [p[1] for p in pts] if case == "k1kx" else [p[2] for p in pts]
    meta = dict(
        code="GKW",
        version=cm.GKW_VERSION,
        grid=grid,
        dtim=GKW_K1_DTIM[gname],
        q=K1["q"],
        eps=1e-3,
        init="ion density F_M exp(2 pi i s) at +kx, written to the restart file FDS (gkw_restart_start)",
        electrons="adiabatic, T_e from the electron species block",
        normalisation="y = m = 1 projection over its value at the first output window (t = dt_out)",
        rundirs=os.path.dirname(dirs[0]),
    )
    path = cm.cache_path(GROUP, f"gkw_{case}{'_fine' if gname == 'fine' else ''}.npz")
    cm.save_npz(path, t=t, y=np.array([y[:n] for y in ys]), meta=meta, **{key: np.array(vals)})
    print(f"wrote {path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--case", required=True, choices=["k1kx", "k1"])
    ap.add_argument("--grid", default="base", choices=["base", "fine"])
    ap.add_argument("--code", default="gyaradax", choices=["gyaradax", "gkw"])
    ap.add_argument("--cores", type=int, default=32)
    args = ap.parse_args()

    from gyaradax.core.jax_config import enable_x64

    enable_x64()
    t0 = time.time()
    if args.code == "gkw":
        gkw_k1(args.case, args.grid, args.cores)
    else:
        (gyx_k1kx if args.case == "k1kx" else gyx_k1tau)(args.grid)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
