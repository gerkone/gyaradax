"""Zonal relaxation (Rosenbluth-Hinton setup) at small finite kx: native against the production SBP orbit.

Kinetic ions, adiabatic electrons, circular geometry q 1.4, shat 0.8, eps 0.19, ky = 0, kx = KX,
rlt = rln = 0, all dissipation off, density start uniform in s. The origin is not involved: this
checks the SBP orbit that every k != 0 mode keeps. TEST grid.
Usage: t6_zonal_kx.py CODE SCHEME NS NVPAR NMU OUT.npz [KX] [T_END]
"""
import json
import sys
import time
from dataclasses import replace

import numpy as np

code = sys.argv[1]
sys.path[:0] = [code, code + "/scripts/validation"]
import common as cm

DT_SAMPLE = 0.1


def main(scheme, ns, nvpar, nmu, out, kx, T_END=120.0):
    import jax.numpy as jnp

    from gyaradax import interop
    from gyaradax.core.jax_config import enable_x64
    from gyaradax.operators.fields import _compute_fields
    from gyaradax.operators.precompute import linear_precompute
    from gyaradax.solver.cfl import estimate_linear_timestep
    from gyaradax.solver.driver import gk_run
    from gyaradax.solver.rk4 import default_state

    enable_x64()
    case = interop.Case(
        name="rh", species=(interop.Species(mass=1.0, z=1.0, temp=1.0, dens=1.0, rlt=0.0, rln=0.0),),
        adiabatic=True, te_ad=1.0, ne_ad=1.0, model="circ", q=1.4, shat=0.8, eps=0.19,
        ns=ns, nvpar=nvpar, nmu=nmu, vpar_max=3.0, nkx=3, nky=1, kxmax=kx, krhomax=0.0,
        beta=0.0, nlapar=False, dt=1e-3, naverage=10**8,
        dissipation=dict(disp_par=0.0, disp_vp=0.0, disp_x=0.0, disp_y=0.0))
    extra = {} if scheme == "native" else dict(parallel_closure=scheme)
    params, geom, pre = cm.gyaradax_setup(case, **extra)
    dt = 0.9 * float(estimate_linear_timestep(pre, params=params))
    nsub = max(1, int(np.ceil(DT_SAMPLE / dt)))
    params = replace(params, dt=DT_SAMPLE / nsub)
    pre = linear_precompute(geom, params)
    vp, mu, bn = (np.asarray(geom[k]) for k in ("vpgr", "mugr", "bn"))
    kxs = np.asarray(geom["kxrh"]).ravel()
    ik = int(np.argmax(kxs))
    fm = np.exp(-(vp[:, None, None] ** 2 + 2 * mu[None, :, None] * bn[None, None, :])) / np.pi**1.5
    df = np.zeros((len(vp), len(mu), ns, 3, 1), complex)
    df[..., ik, 0] = 1e-4 * fm
    df = jnp.asarray(df)
    w = np.asarray(geom["ints"]).ravel()
    w = w / w.sum()
    state = default_state(nky=1)
    rows, t0 = [], time.time()
    nsamp = int(round(T_END / DT_SAMPLE))
    for i in range(nsamp + 1):
        phi = np.asarray(_compute_fields(df, geom, params, pre)[0])[:, ik, 0]
        rows.append([float(state.time), complex(np.sum(phi * w))])
        if i == nsamp or not np.all(np.isfinite(phi)):
            break
        df, _, _, state = gk_run(df, geom, params, state, nsub, pre=pre)
    rows = np.array(rows)
    t, y = rows[:, 0].real, rows[:, 1] / rows[0, 1]
    late = t >= 0.7 * t[-1]
    np.savez(out, t=t, phi=y)
    print(json.dumps(dict(scheme=scheme, ns=ns, nvpar=nvpar, nmu=nmu, kx=float(kxs[ik]), dt=float(params.dt),
                          t_end=float(t[-1]), residual_last30=float(y.real[late].mean()),
                          residual_std_last30=float(y.real[late].std()), finite=bool(np.all(np.isfinite(y))),
                          wall=time.time() - t0)), flush=True)


if __name__ == "__main__":
    main(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6],
         float(sys.argv[7]) if len(sys.argv) > 7 else 0.05, float(sys.argv[8]) if len(sys.argv) > 8 else 120.0)
