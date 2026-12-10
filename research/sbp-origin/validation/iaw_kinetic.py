"""Ion acoustic wave on the Fourier origin (kx = ky = 0) with kinetic electrons, against theory.

Kinetic ions and electrons, near-uniform circular geometry (eps 1e-3, q 0.05), m = 1 ion density
start along s (electrons follow quasineutrally after the projection), collisionless, no numerical
dissipation. Theory at k_perp = 0: sum_s Z_s^2 n_s / T_s (1 + xi_s Z(xi_s)) = 0, followed from the
adiabatic root. The signal is the m = 1 projection of the ion density (phi is a multiplier here).
The fit ends before the electron recurrence time 2 pi / (k_par v_te dv).
Usage: PYTHONPATH=<code>:<repo>/scripts/validation python iaw_kinetic.py SCHEME NS ME NVPAR [TAU ...]
"""

import json
import os
import sys
import time

import numpy as np

import common as cm
from kinetic import dispersion_root, fit_wave, iaw_root

GRID = dict(nvpar=128, nmu=16, vpmax=4.0)
T_END, DT_SAMPLE, Q = 2.0, 0.0025, 0.05
# electromagnetic variant from the environment: IAW_BETA > 0 evolves A_par, IAW_BPAR=1 adds B_par
BETA = float(os.environ.get("IAW_BETA", "0"))
BPAR = os.environ.get("IAW_BPAR", "0") == "1"


def theory(tau, me, kpar):
    g = iaw_root(0.0, tau, kpar)
    # continuation from the adiabatic limit (light electrons) up to the run's mass
    for m in np.geomspace(1e-8, me, 40):
        g = dispersion_root(0.0, kpar, 0.0, [(1.0, 1.0, 1.0, 1.0), (m, -1.0, tau, 1.0)], g)
    return g


def run(scheme, ns, me, tau):
    t_end = T_END
    from dataclasses import replace

    import jax.numpy as jnp

    from gyaradax import interop
    from gyaradax.operators.precompute import linear_precompute
    from gyaradax.solver.cfl import estimate_linear_timestep
    from gyaradax.solver.driver import gk_run
    from gyaradax.solver.rk4 import default_state

    case = interop.Case(
        name="iawk0",
        species=(interop.Species(mass=1.0, z=1.0, temp=1.0, dens=1.0, rlt=0.0, rln=0.0),
                 interop.Species(mass=me, z=-1.0, temp=tau, dens=1.0, rlt=0.0, rln=0.0)),
        adiabatic=False, te_ad=1.0, ne_ad=1.0, model="circ", q=Q, shat=0.01, eps=1e-3,
        ns=ns, nvpar=GRID["nvpar"], nmu=GRID["nmu"], vpar_max=GRID["vpmax"],
        nkx=1, nky=1, kxmax=0.0, krhomax=0.0, beta=BETA, nlapar=BETA > 0, nlbpar=BPAR, dt=1e-3, naverage=10**8,
        dissipation=dict(disp_par=0.0, disp_vp=0.0, disp_x=0.0, disp_y=0.0),
    )
    extra = {} if scheme == "native" else dict(parallel_closure=scheme, sbp_origin="constrained")
    params, geom, pre = cm.gyaradax_setup(case, **extra)
    dt = 0.9 * float(estimate_linear_timestep(pre, params=params))
    nsub = max(1, int(np.ceil(DT_SAMPLE / dt)))
    params = replace(params, dt=DT_SAMPLE / nsub)
    pre = linear_precompute(geom, params)
    s, vp, mu, bn = (np.asarray(geom[k]) for k in ("sgrid", "vpgr", "mugr", "bn"))
    intvp, intmu = np.asarray(geom["intvp"]).ravel(), np.asarray(geom["intmu"]).ravel()
    fm = np.exp(-(vp[:, None, None] ** 2 + 2 * mu[None, :, None] * bn[None, None, :])) / np.pi**1.5
    mode = np.exp(2j * np.pi * s)[None, None, :]
    df = np.zeros((2, len(vp), len(mu), ns, 1, 1), complex)
    df[0, ..., 0, 0] = 1e-4 * fm * mode
    df = jnp.asarray(df)
    if scheme != "native":
        from gyaradax.operators.sbp_origin import project_origin
        df = project_origin(df, params, pre["sbp"]["origin"])
    w = jnp.asarray(intvp[:, None, None] * intmu[None, :, None] * bn[None, None, :])
    proj = jnp.asarray(np.exp(-2j * np.pi * s) * float(np.asarray(geom["ints"])[0]))
    state = default_state(nky=1)
    ts, dens = [], []
    t0 = time.time()
    dv = 2 * GRID["vpmax"] / GRID["nvpar"]
    kpar0 = 2 * np.pi * float(np.mean(np.asarray(geom["ffun"])))
    recurrence = 2 * np.pi / (kpar0 * np.sqrt(tau / me) * dv)
    t_end = min(T_END, 0.8 * recurrence)
    nsamp = int(round(t_end / DT_SAMPLE))
    for i in range(nsamp + 1):
        ts.append(float(state.time))
        dens.append(complex(jnp.sum(jnp.sum(w * df[0, ..., 0, 0], axis=(0, 1)) * proj)))
        if i == nsamp:
            break
        df, _, _, state = gk_run(df, geom, params, state, nsub, pre=pre)
    t, y = np.array(ts), np.array(dens)
    y = y / y[0]
    kpar = 2 * np.pi * float(np.mean(np.asarray(geom["ffun"])))
    th = theory(tau, me, kpar)
    om, g = fit_wave(t, y, min(0.2, 0.1 * t_end), t_end)
    return dict(beta=BETA, bpar=BPAR, scheme=scheme, ns=ns, me=me, tau=tau, nvpar=GRID["nvpar"], t_end=t_end, recurrence=recurrence, kpar=kpar, omega=om, gamma=g,
                omega_theory=abs(th.real), gamma_theory=th.imag,
                omega_err=om / abs(th.real) - 1, gamma_err=g / th.imag - 1,
                dt=float(params.dt), wall=time.time() - t0, finite=bool(np.all(np.isfinite(y))))


if __name__ == "__main__":
    from gyaradax.core.jax_config import enable_x64
    enable_x64()
    scheme, ns, me = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    GRID["nvpar"] = int(sys.argv[4])
    taus = [float(x) for x in sys.argv[5:]] or [1.0, 3.0, 10.0]
    for tau in taus:
        print(json.dumps(run(scheme, ns, me, tau)), flush=True)
