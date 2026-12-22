"""Produce kinetic and electromagnetic linear scan traces."""

import os
from pathlib import Path

import numpy as np

from workflows.core import digest, solver_windows

EM = ("waltz", "eigenmode")


def _kinetic(point):
    import jax.numpy as jnp

    from gyaradax import GKParams, compute_geometry

    k = point.coordinate
    drift = point.scan == "drift"
    adiabatic = point.scan == "cbc-adiabatic"
    geometry = compute_geometry(
        q=1.4,
        shat=0.0 if drift else 0.8,
        eps=0.18,
        ns=32,
        nvpar=32,
        nmu=16 if point.scan == "tem" else 8,
        vpar_max=3.0,
        nkx=1,
        nky=1,
        nperiod=2,
        kxmax=k,
        krhomax=k,
        signB=1.0,
        Rref=1.0,
        geom_type="s-alpha",
    )
    mass = jnp.array([1.0] if adiabatic else [1.0, 0.01])
    gradients = [6.9 if point.scan.startswith("cbc") else 0.0, 0.0 if drift else 6.9]
    params = GKParams(
        dt=0.01,
        naverage=point.steps,
        non_linear=False,
        adaptive_dt=True,
        adiabatic_electrons=adiabatic,
        disp_par=1.0,
        disp_vp=0.1,
        disp_x=0.0,
        disp_y=0.0,
        finit="cosine2",
        amp_init=1e-3,
        mas=mass,
        tmp=jnp.ones_like(mass),
        de=jnp.ones_like(mass),
        signz=jnp.array([1.0, -1.0][: len(mass)]),
        vthrat=jnp.sqrt(1.0 / mass),
        rlt=jnp.array(gradients[: len(mass)]),
        rln=jnp.full_like(mass, 1.0 if drift else 2.2),
        kxmax=float(np.max(np.abs(geometry["kxrh"]))) or 1.0,
        kymax=float(np.max(geometry["krho"])) or 1.0,
        nlapar=False,
        nlbpar=False,
        beta=0.0,
        drive_scale=1.0,
        idisp=2,
        fac_dtim_nl=0.9,
        mixed_precision=False,
        backend="jax",
        parallel_closure="native",
    )
    return geometry, params


def _waltz(point, path):
    from gyaradax import compute_geometry_from_input, gkparams_from_input_and_geometry
    from gyaradax.io.gkw import parse_input_dat

    sections = parse_input_dat(path)
    geometry = compute_geometry_from_input(str(path))
    params = gkparams_from_input_and_geometry(
        sections,
        geometry,
        backend="jax",
        parallel_closure="native",
        beta=point.coordinate,
        non_linear=False,
        adaptive_dt=False,
        dt=0.001,
        naverage=point.steps,
        finit="cosine2",
    )
    if (
        not params.nlapar
        or params.nlbpar
        or params.adiabatic_electrons
        or int(sections["gridsize"]["nperiod"]) != 4
        or len(geometry["sgrid"]) != 112
        or len(geometry["kxrh"]) != 1
        or len(geometry["krho"]) != 1
        or float(sections["mode"]["kthrho"]) != 0.42426
    ):
        raise ValueError(f"{path}: expected the single-mode A-parallel Waltz input")
    return geometry, params


def run(point):
    from gyaradax import default_state, init_f, prepare_solver
    from gyaradax.operators.fields import _compute_fields
    from gyaradax.solver.prepare import SolverState

    meta = {}
    if point.scan in EM:
        root = os.getenv("GKW_EM_DATA_ROOT")
        if not root:
            raise RuntimeError("EM points need GKW_EM_DATA_ROOT with em_apar_waltz/input.dat")
        path = Path(root) / "em_apar_waltz/input.dat"
        meta["input_sha256"] = digest(path)
        geometry, params = _waltz(point, path)
    else:
        geometry, params = _kinetic(point)
    solver = prepare_solver(geometry, params)
    # Start with the notebook's empty growth history and unnormalized cosine.
    df = init_f(geometry, finit="cosine2", amp_init_real=params.amp_init, params=params)
    state = SolverState(df, default_state(nky=1))
    ix = int(np.argmin(np.abs(geometry["kxrh"])))
    t, midplane, growth = [], [], []
    for result in solver_windows(solver, state, point.windows, point.steps):
        state = result.state
        t.append(float(state.time_state.time))
        midplane.append(complex(result.phi[result.phi.shape[0] // 2, ix, 0]))
        growth.append(float(np.max(state.time_state.last_growth_rate)))
    meta.update(
        grid=dict(solver.grid._asdict()),
        plan=str(solver.plan),
        backend=params.backend,
        dt=float(params.dt),
        adaptive=bool(params.adaptive_dt),
        finit="cosine2",
        amplitude=float(params.amp_init),
        mass=np.asarray(params.mas).tolist(),
        rlt=np.asarray(params.rlt).tolist(),
        rln=np.asarray(params.rln).tolist(),
    )
    data = {
        "meta": meta,
        "t": np.array(t),
        "midplane": np.array(midplane),
        "growth": np.array(growth),
    }
    if point.scan == "eigenmode":
        phi, apar, _ = _compute_fields(state.df, solver.geometry, params, solver.pre)
        data.update(
            s=np.asarray(geometry["sgrid"]),
            phi=np.asarray(phi[:, ix, 0]),
            apar=np.asarray(apar[:, ix, 0]),
        )
    return data
