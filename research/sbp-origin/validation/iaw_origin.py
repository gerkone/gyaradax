"""Ion acoustic wave on the Fourier origin (kx = ky = 0) against the uniform-plasma dispersion relation.

Kinetic ions, adiabatic electrons, near-uniform circular geometry (eps 1e-3, q 0.05), m = 1 density
start along s, collisionless, no numerical dissipation. Theory with b = 0: 1/tau + 1 + xi Z(xi) = 0.
Runs the constrained SBP origin and, as a cross-code reference, the native closure.
Usage: PYTHONPATH=<worktree>:<repo>/scripts/validation python iaw_origin.py SCHEME NS [TAU ...]
"""

import json
import sys
import time

import numpy as np

import common as cm
from kinetic import iaw_root

GRID = dict(nvpar=128, nmu=16, vpmax=4.0)
T_END, DT_SAMPLE, Q = 2.0, 0.0025, 0.05


def run(scheme, ns, tau):
    from dataclasses import replace

    import jax.numpy as jnp

    from gyaradax import interop
    from gyaradax.operators.fields import _compute_fields
    from gyaradax.operators.precompute import linear_precompute
    from gyaradax.solver.cfl import estimate_linear_timestep
    from gyaradax.solver.driver import gk_run
    from gyaradax.solver.rk4 import default_state

    case = interop.Case(
        name="iaw0", species=(interop.Species(mass=1.0, z=1.0, temp=1.0, dens=1.0, rlt=0.0, rln=0.0),),
        adiabatic=True, te_ad=tau, ne_ad=1.0, model="circ", q=Q, shat=0.01, eps=1e-3,
        ns=ns, nvpar=GRID["nvpar"], nmu=GRID["nmu"], vpar_max=GRID["vpmax"],
        nkx=1, nky=1, kxmax=0.0, krhomax=0.0, beta=0.0, nlapar=False, dt=1e-3, naverage=10**8,
        dissipation=dict(disp_par=0.0, disp_vp=0.0, disp_x=0.0, disp_y=0.0),
    )
    extra = {} if scheme == "native" else dict(parallel_closure=scheme, sbp_origin="constrained")
    params, geom, pre = cm.gyaradax_setup(case, **extra)
    assert abs(float(np.asarray(geom["kxrh"]).ravel()[0])) == 0 and abs(float(np.asarray(geom["krho"]).ravel()[0])) == 0
    dt = 0.9 * float(estimate_linear_timestep(pre, params=params))
    nsub = max(1, int(np.ceil(DT_SAMPLE / dt)))
    params = replace(params, dt=DT_SAMPLE / nsub)
    pre = linear_precompute(geom, params)
    s, vp, mu, bn = (np.asarray(geom[k]) for k in ("sgrid", "vpgr", "mugr", "bn"))
    fm = np.exp(-(vp[:, None, None] ** 2 + 2 * mu[None, :, None] * bn[None, None, :])) / np.pi**1.5
    mode = np.exp(2j * np.pi * s)[None, None, :]
    df = np.zeros((len(vp), len(mu), ns, 1, 1), complex)
    df[..., 0, 0] = 1e-4 * fm * mode
    df = jnp.asarray(df)
    proj = np.exp(-2j * np.pi * s) * float(np.asarray(geom["ints"])[0])
    state = default_state(nky=1)
    ts, ph = [], []
    t0 = time.time()
    nsamp = int(round(T_END / DT_SAMPLE))
    for i in range(nsamp + 1):
        phi, _, _ = _compute_fields(df, geom, params, pre)
        ts.append(float(state.time))
        ph.append(complex(np.sum(np.asarray(phi)[:, 0, 0] * proj)))
        if i == nsamp:
            break
        df, _, _, state = gk_run(df, geom, params, state, nsub, pre=pre)
    t, y = np.array(ts), np.array(ph)
    y = y / y[0]
    kpar = 2 * np.pi * float(np.mean(np.asarray(geom["ffun"])))
    theory = iaw_root(0.0, tau, kpar)
    from kinetic import fit_wave
    w, g = fit_wave(t, y, 0.2, T_END)
    return dict(scheme=scheme, ns=ns, tau=tau, kpar=kpar, omega=w, gamma=g,
                omega_theory=abs(theory.real), gamma_theory=theory.imag,
                omega_err=w / abs(theory.real) - 1, gamma_err=g / theory.imag - 1,
                dt=float(params.dt), wall=time.time() - t0, finite=bool(np.all(np.isfinite(y))))


if __name__ == "__main__":
    from gyaradax.core.jax_config import enable_x64
    enable_x64()
    scheme, ns = sys.argv[1], int(sys.argv[2])
    taus = [float(x) for x in sys.argv[3:]] or [1.0, 2.0, 3.0, 5.0, 10.0]
    for tau in taus:
        print(json.dumps(run(scheme, ns, tau)), flush=True)
