"""Collisionless origin relaxation at finite eps: constrained SBP origin against the native closure.

Kinetic ions, adiabatic electrons, circular geometry (q 1.4, shat 0.8, eps 0.19), m = 1 ion density start
on kx = ky = 0, no dissipation. Saves the m = 0 and m = 1 projections of phi and the origin density.
Usage: PYTHONPATH=<code>:<repo>/scripts/validation python mirror_origin.py SCHEME NS NVPAR NMU
"""

import json
import sys
import time

import numpy as np

import common as cm

T_END, DT_SAMPLE = 60.0, 0.05


def main(scheme, ns, nvpar, nmu):
    from dataclasses import replace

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
        name="mirror0", species=(interop.Species(mass=1.0, z=1.0, temp=1.0, dens=1.0, rlt=0.0, rln=0.0),),
        adiabatic=True, te_ad=1.0, ne_ad=1.0, model="circ", q=1.4, shat=0.8, eps=0.19,
        ns=ns, nvpar=nvpar, nmu=nmu, vpar_max=4.0, nkx=1, nky=1, kxmax=0.0, krhomax=0.0,
        beta=0.0, nlapar=False, dt=1e-3, naverage=10**8,
        dissipation=dict(disp_par=0.0, disp_vp=0.0, disp_x=0.0, disp_y=0.0),
    )
    extra = {} if scheme == "native" else dict(parallel_closure=scheme, sbp_origin="constrained")
    params, geom, pre = cm.gyaradax_setup(case, **extra)
    dt = 0.9 * float(estimate_linear_timestep(pre, params=params))
    nsub = max(1, int(np.ceil(DT_SAMPLE / dt)))
    params = replace(params, dt=DT_SAMPLE / nsub)
    pre = linear_precompute(geom, params)
    s, vp, mu, bn = (np.asarray(geom[k]) for k in ("sgrid", "vpgr", "mugr", "bn"))
    fm = np.exp(-(vp[:, None, None] ** 2 + 2 * mu[None, :, None] * bn[None, None, :])) / np.pi**1.5
    df = np.zeros((len(vp), len(mu), ns, 1, 1), complex)
    df[..., 0, 0] = 1e-4 * fm * np.cos(2 * np.pi * s)[None, None, :]
    df = jnp.asarray(df)
    w = np.asarray(geom["ints"])
    proj = {m: np.exp(-2j * np.pi * m * s) * w for m in (0, 1, 2)}
    state = default_state(nky=1)
    rows = []
    t0 = time.time()
    nsamp = int(round(T_END / DT_SAMPLE))
    for i in range(nsamp + 1):
        phi = np.asarray(_compute_fields(df, geom, params, pre)[0])[:, 0, 0]
        rows.append([float(state.time)] + [complex(np.sum(phi * proj[m])) for m in (0, 1, 2)])
        if i == nsamp:
            break
        df, _, _, state = gk_run(df, geom, params, state, nsub, pre=pre)
        if not np.all(np.isfinite(np.asarray(df))):
            break
    rows = np.array(rows)
    tag = f"mirror-{scheme}-{ns}-{nvpar}-{nmu}"
    np.savez(f"{tag}.npz", t=rows[:, 0].real, phi_m=rows[:, 1:], phi_s_final=phi, s=s)
    print(json.dumps(dict(scheme=scheme, ns=ns, nvpar=nvpar, nmu=nmu, dt=float(params.dt),
                          steps=len(rows) - 1, wall=time.time() - t0,
                          finite=bool(np.all(np.isfinite(rows[:, 1:]))))), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:5]))
