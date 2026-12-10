"""Collisional relaxation of a uniform electron drift on the Fourier origin, kinetic ions and electrons.

Near-uniform B, kx = ky = 0, odd ns, no numerical dissipation. Electrons start with a uniform drift
(1 + A v_par) F_M, ions Maxwellian. Full test-particle collisions with self momentum and energy
conservation; the electron momentum decays by electron-ion friction. Records species moments.
Scheme native_kx runs the native closure at kx = 0.02 instead of the origin, as a reference.
Usage: PYTHONPATH=<code>:<repo>/scripts/validation python current_relax.py SCHEME ME OUT.npz [NVPAR NMU]
"""

import sys
import time
from dataclasses import replace

import numpy as np

import common as cm

GRID = dict(nvpar=64, nmu=32, vpmax=4.5)
NS, GAMMA, T_END, DT_SAMPLE, AMP = 9, 0.002, 40.0, 0.2, 0.3
VARIANTS = dict(
    full=dict(coll_pitch_angle=True, coll_en_scatter=True, coll_friction=True,
              coll_mom_conservation=True, coll_ene_conservation=True),
    tp=dict(coll_pitch_angle=True, coll_en_scatter=True, coll_friction=True,
            coll_mom_conservation=False, coll_ene_conservation=False),
    pitch=dict(coll_pitch_angle=True, coll_en_scatter=False, coll_friction=False,
               coll_mom_conservation=False, coll_ene_conservation=False),
)
OPS = VARIANTS["full"]


def main(scheme, me, out):
    import jax.numpy as jnp

    from gyaradax import interop
    from gyaradax.operators.precompute import linear_precompute
    from gyaradax.solver.cfl import estimate_linear_timestep
    from gyaradax.solver.driver import gk_run
    from gyaradax.solver.rk4 import default_state

    case = interop.Case(
        name="current_relax",
        species=(interop.Species(z=1.0, mass=1.0, temp=1.0, dens=1.0, rlt=0.0, rln=0.0), interop.Species(z=-1.0, mass=me, temp=1.0, dens=1.0, rlt=0.0, rln=0.0)),
        adiabatic=False, te_ad=1.0, ne_ad=1.0, model="circ", q=1.0, shat=0.01, eps=1e-6,
        ns=NS, nvpar=GRID["nvpar"], nmu=GRID["nmu"], vpar_max=GRID["vpmax"],
        nky=1, krhomax=0.0, naverage=10**8, **({"nkx": 3, "kxmax": 0.02} if scheme == "native_kx" else {}),
        dissipation=dict(disp_par=0.0, disp_vp=0.0, disp_x=0.0, disp_y=0.0),
    )
    extra = {} if scheme.startswith("native") else dict(parallel_closure=scheme, sbp_origin="constrained")
    params, geom, pre = cm.gyaradax_setup(case, collisions=True, coll_freq_override=True,
                                          coll_freq=GAMMA, **OPS, **extra)
    dt = min(0.05, 0.9 * float(estimate_linear_timestep(pre, params=params)))
    nsub = max(1, int(np.ceil(DT_SAMPLE / dt)))
    params = replace(params, dt=DT_SAMPLE / nsub)
    pre = linear_precompute(geom, params)
    vp = np.asarray(geom["vpgr"])[:, None, None]
    mu = np.asarray(geom["mugr"])[None, :, None]
    bn = np.asarray(geom["bn"])[None, None, :]
    fm = np.exp(-(vp**2 + 2 * mu * bn)) / np.pi**1.5
    ik = 2 if scheme == "native_kx" else 0
    nk = 3 if scheme == "native_kx" else 1
    df = np.zeros((2, *fm.shape, nk, 1), complex)
    df[1, ..., ik, 0] = AMP * vp * fm
    df = jnp.asarray(df)
    if not scheme.startswith("native"):
        from gyaradax.operators.sbp_origin import project_origin
        df = project_origin(df, params, pre["sbp"]["origin"])
    w = np.asarray(geom["intvp"])[:, None, None] * np.asarray(geom["intmu"])[None, :, None] * bn
    vsq = vp**2 + 2 * mu * bn
    state = default_state(nky=1)
    rows, t0 = [], time.time()
    nsamp = int(round(T_END / DT_SAMPLE))
    for i in range(nsamp + 1):
        f = np.asarray(df)[..., ik, 0].real
        rows.append([float(state.time)] + [float((w * m * f[sp]).sum((0, 1)).mean())
                                           for sp in (0, 1) for m in (1.0, vp, vsq)])
        if i == nsamp or not np.all(np.isfinite(f)):
            break
        df, _, _, state = gk_run(df, geom, params, state, nsub, pre=pre)
    rows = np.array(rows)
    np.savez(out, rows=rows, columns="t n_i p_i e_i n_e p_e e_e", dt=float(params.dt), wall=time.time() - t0)
    p = rows[:, 5]
    print(scheme, me, "dt", params.dt, "p_e(0)", p[0], "p_e(end)", p[-1], "finite", np.all(np.isfinite(rows)), flush=True)


if __name__ == "__main__":
    from gyaradax.core.jax_config import enable_x64
    enable_x64()
    import os
    OPS = VARIANTS[os.environ.get("RELAX_OPS", "full")]
    if len(sys.argv) > 4:
        GRID.update(nvpar=int(sys.argv[4]), nmu=int(sys.argv[5]))
    main(sys.argv[1], float(sys.argv[2]), sys.argv[3])
