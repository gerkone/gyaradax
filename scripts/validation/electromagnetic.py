#!/usr/bin/env python
"""Electromagnetic cases of ``notebooks/validation/electromagnetic.ipynb``: the kinetic shear Alfven wave.

Case ``e1``: shear Alfven wave of a near-uniform plasma across k_perp d_e (ky = 0,
k_x = k_perp, periodic in s, kinetic ions and electrons, A_par only), against the exact
uniform-plasma gyrokinetic dispersion relation ``2 beta omega^2 P Q = k_perp^2 k_par^2 (P + Q)``
(``kinetic.uniform_dispersion``). Two betas: m_e/m_i and 0.1 m_e/m_i.

Usage::

    python scripts/validation/electromagnetic.py --case e1 --beta 2.7244e-4 [--grid conv]
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm  # noqa: E402
import kinetic as kn  # noqa: E402

GROUP = "electromagnetic"
ME = cm.ME_D


def kaw_theory_curve(kde, beta, kpar=1.0, me=ME):
    """omega(k_perp d_e) of the kinetic-ion, kinetic-electron Alfven branch, followed up from the MHD limit."""
    species = [(1.0, 1.0, 1.0, 1.0), (me, -1.0, 1.0, 1.0)]
    de = np.sqrt(me / beta)
    out = []
    guess = kpar / np.sqrt(beta) * (1 - 1e-4j)
    prev = None
    for k in np.atleast_1d(kde):
        # small steps from the previous point keep the solver on the branch
        sub = np.geomspace(max(1e-3, k / 4) if prev is None else prev, k, 8)
        prev = k
        for kk in sub:
            guess = kn.dispersion_root(kk / de, kpar, beta, species, guess)
        out.append(guess)
    return np.array(out)


def fit_kaw(t, a, t0=0.12):
    """Wave pole (omega, gamma) of an A_par trace: four poles on [t0, t1], t1 set by the first estimate."""
    t_end = t[np.isfinite(a)][-1]
    _, g = cm.fit_oscillation(t, a, t0, min(t_end, 0.6), m=4)
    t1 = min(t_end, t0 + 10.0 / max(abs(g), 1e-12))
    t1 = max(t1, min(t_end, t0 + 0.3))
    return cm.fit_oscillation(t, a, t0, t1, m=4)


E1_GRIDS = {
    "base": dict(ns=32, nvpar=256, nmu=16, vpmax=4.0),
    "conv": dict(ns=64, nvpar=256, nmu=32, vpmax=4.0),
    "fine": dict(ns=128, nvpar=384, nmu=48, vpmax=5.0),
}
E1 = dict(
    kde=np.unique(np.concatenate([np.geomspace(0.03, 3.0, 12), [0.1, 0.3, 1.0]])),
    kde_fine=(0.03, 0.3),
    betas=(ME, 0.1 * ME),
    samples_per_period=16,
)
SPECIES = [dict(mass=1.0, z=1.0, temp=1.0, dens=1.0), dict(mass=ME, z=-1.0, temp=1.0, dens=1.0)]


def gyx_e1(beta, gname):
    grid = E1_GRIDS[gname]
    kdes = E1["kde"] if gname != "fine" else np.array(E1["kde_fine"])
    de_len = np.sqrt(ME / beta)
    period = 2 * np.pi * np.sqrt(beta)
    # transit recurrence of the electron v_par grid, 2 pi / (k_par v_te dv)
    t_rec = 2 * np.pi / (np.sqrt(1 / ME) * 2 * grid["vpmax"] / grid["nvpar"])
    t_end = 0.9 * t_rec
    ts, ys, kpar, kperp, dts = [], [], [], [], []
    for kde in kdes:
        r = kn.uniform_run(
            kde / de_len,
            grid,
            t_end,
            period / E1["samples_per_period"],
            SPECIES,
            adiabatic=False,
            beta=beta,
            init="electron_current",
        )
        ts.append(r["t"])
        ys.append(r["apar"])
        kpar.append(r["kpar"])
        kperp.append(r["kperp"])
        dts.append(r["dt"])
        w, g = fit_kaw(r["t"], r["apar"])
        print(
            f"  kde={kde:.4f}: omega {w:.5f} gamma {g:.6f} wall {r['wall']:.0f}s dt {r['dt']:.2e}",
            flush=True,
        )
    t, y = cm.stack_traces(ts, ys)
    meta = kn.meta_gyx(
        grid,
        dict(
            q=1.0,
            eps=1e-3,
            beta=beta,
            me=ME,
            disp_par=1.0,
            t_rec=t_rec,
            dt=dts,
            init="electron current v_par F_M exp(2 pi i s) at +kx",
            kpar=kpar,
            kperp=kperp,
        ),
    )
    tag = f"_beta{beta:.3e}" + ("" if gname == "base" else f"_{gname}")
    path = cm.cache_path(GROUP, f"gyaradax_e1{tag}.npz")
    cm.save_npz(path, t=t, y=y, kde=kdes, meta=meta)
    print(f"wrote {path}", flush=True)


GKW_E1 = dict(kde=(0.03, 0.1, 0.3, 1.0, 3.0), kde_fine=(0.3,), grid="conv", grid_fine="fine")


def gkw_e1(beta, gname, cores=32):
    """GKW E1 runs: kinetic ions and electrons, A_par, the electron-current start written to the restart file."""
    grid = E1_GRIDS[GKW_E1["grid"] if gname == "base" else GKW_E1["grid_fine"]]
    kdes = GKW_E1["kde"] if gname == "base" else GKW_E1["kde_fine"]
    de_len = np.sqrt(ME / beta)
    period = 2 * np.pi * np.sqrt(beta)
    t_rec = 2 * np.pi / (np.sqrt(1 / ME) * 2 * grid["vpmax"] / grid["nvpar"])
    t_end = 0.9 * t_rec
    # electron transit limit of the rk4 step on these grids
    dtim = {32: 8e-4, 64: 4e-4, 128: 1.5e-4}[grid["ns"]]
    dt_out = period / E1["samples_per_period"]
    dtim = dt_out / int(np.ceil(dt_out / dtim))
    pool = cm.CpuPool(cores)
    dirs = []
    for kde in kdes:
        d = cm.work("runs", "gkw", GROUP, f"e1_beta{beta:.3e}_{gname}", f"kde{kde:.3f}")
        dirs.append(d)
        if cm.gkw_done(d):
            continue
        text, nr = kn.gkw_uniform_deck(
            kde / de_len,
            grid,
            t_end,
            dt_out,
            dtim,
            SPECIES,
            adiabatic=False,
            beta=beta,
            q=1.0,
            cores=16,
        )
        kn.gkw_restart_start(d, text, 2, grid, "electron_current")
        pool.submit(cm.gkw_command(nr), d, nr)
    pool.wait()
    ts, ys = [], []
    for d in dirs:
        a = kn.gkw_project(d, grid["ns"], field="Apa")
        ts.append(dt_out * np.arange(1, len(a) + 1))
        ys.append(a / a[0])
    t, y = cm.stack_traces(ts, ys)
    meta = dict(
        code="GKW",
        version=cm.GKW_VERSION,
        grid=grid,
        dtim=dtim,
        beta=beta,
        me=ME,
        q=1.0,
        eps=1e-3,
        disp_par=1.0,
        t_rec=t_rec,
        init="electron current v_par F_M exp(2 pi i s) at +kx, restart file FDS",
        normalisation="y = A_par m = 1 projection over its value at t = dt_out",
        rundirs=os.path.dirname(dirs[0]),
    )
    tag = f"_beta{beta:.3e}" + ("" if gname == "base" else "_fine")
    path = cm.cache_path(GROUP, f"gkw_e1{tag}.npz")
    cm.save_npz(path, t=t, y=y, kde=np.array(kdes), meta=meta)
    print(f"wrote {path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--case", required=True, choices=["e1"])
    ap.add_argument("--beta", type=float, default=ME)
    ap.add_argument("--grid", default="base", choices=list(E1_GRIDS))
    ap.add_argument("--code", default="gyaradax", choices=["gyaradax", "gkw"])
    ap.add_argument("--cores", type=int, default=32)
    args = ap.parse_args()

    from gyaradax.core.jax_config import enable_x64

    enable_x64()
    t0 = time.time()
    if args.code == "gkw":
        gkw_e1(args.beta, args.grid, args.cores)
    else:
        gyx_e1(args.beta, args.grid)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
