"""Diagnostic linear scans in GKW units. Run from the checkout root.

    python -m verification.linear_examples plan
    python -m verification.linear_examples run smoke --output /tmp/linear
    python -m verification.linear_examples run kinetic
    python -m verification.linear_examples run em
    python -m verification.linear_examples re-score tem-k0.70

Run a family or any point printed by plan. EM runs require the original
$GKW_EM_DATA_ROOT/em_apar_waltz/input.dat (default root tests/data/gkw_cases).
Each point saves a manifest, raw NPZ and diagnostic JSON. Replay checks the
source revision and trace checksum. Smoke uses only eight windows and never
contributes to a scan. No fit uncertainty or convergence is inferred.
"""

import argparse
import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from verification import study_io

OUTPUT = study_io.ROOT / "notebooks/data/linear_examples"
# Archived gkw_debug3.x, em_apar_waltz, 200 windows of 50 steps at dt=0.001.
# Columns are beta, growth and frequency. No interpolation across branches.
GKW = np.array(
    [
        [0.0001, 0.5825, 0.6987],
        [0.001, 0.5567, 0.7185],
        [0.002, 0.5220, 0.7451],
        [0.003, 0.4776, 0.7827],
        [0.004, 0.4213, 0.8473],
        [0.005, 0.3744, 0.8791],
        [0.006, -0.1277, 2.1466],
        [0.007, 0.5284, 2.0766],
        [0.008, 0.7924, 1.9292],
        [0.009, 0.9830, 1.8245],
        [0.010, 1.1248, 1.7385],
    ]
)
CBC = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
KINETIC = ("drift", "tem", "cbc-adiabatic", "cbc-kinetic")
EM = ("waltz", "eigenmode")


@dataclass(frozen=True)
class Point:
    name: str
    scan: str
    coordinate: float
    windows: int = 200
    steps: int = 20


def plan():
    for scan in KINETIC:
        grid = CBC
        if scan == "drift":
            grid = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
        elif scan == "tem":
            grid = (*CBC, 0.8)
        for k in grid:
            yield Point(f"{scan}-k{k:.2f}", scan, k)
    for beta in (0.001, 0.003, 0.005, 0.007, 0.009, 0.010):
        yield Point(f"waltz-b{beta:.3f}", "waltz", beta, windows=600)
    for beta in (0.001, 0.005, 0.009):
        yield Point(f"eigenmode-b{beta:.3f}", "eigenmode", beta, steps=50)
    yield Point("smoke", "tem", 0.7, windows=8)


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
        dgrid=1.0,
        tgrid=1.0,
        sgr_dist=float(geometry["sgr_dist"]),
        dvp=float(geometry["dvp"]),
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
    )
    return geometry, params


def _waltz(point, path):
    from gyaradax import compute_geometry_from_input, gkparams_from_input_and_geometry
    from gyaradax.io.gkw import parse_input_dat

    geometry = compute_geometry_from_input(str(path))
    params = replace(
        gkparams_from_input_and_geometry(str(path), geometry),
        beta=point.coordinate,
        non_linear=False,
        adaptive_dt=False,
        dt=0.001,
        naverage=point.steps,
        finit="cosine2",
    )
    sections = parse_input_dat(str(path))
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
        root = Path(os.getenv("GKW_EM_DATA_ROOT", study_io.ROOT / "tests/data/gkw_cases"))
        path = root / "em_apar_waltz/input.dat"
        meta["input_sha256"] = study_io.digest(path)
        geometry, params = _waltz(point, path)
    else:
        geometry, params = _kinetic(point)
    solver = prepare_solver(geometry, params)
    # Start with the notebook's empty growth history and unnormalized cosine.
    df = init_f(geometry, finit="cosine2", amp_init_real=params.amp_init, params=params)
    state = SolverState(df, default_state(nky=1))
    ix = int(np.argmin(np.abs(geometry["kxrh"])))
    t, midplane, growth = [], [], []
    for _ in range(point.windows):
        result = solver.run(state, steps=point.steps)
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


def eigenmode(data):
    """Divide both complex profiles by the midplane potential, as in GKW."""
    s, phi, apar = (np.asarray(data[key]) for key in ("s", "phi", "apar"))
    if s.ndim != 1 or not s.size or phi.shape != s.shape or apar.shape != s.shape:
        raise ValueError("Expected both fields on the same s grid")
    mid = phi[len(s) // 2]
    if not np.isfinite([s, phi, apar]).all() or abs(mid) <= 1e-30:
        raise ValueError("Cannot normalize the eigenmode at the midplane")
    return s, phi / mid, apar / mid


def score(point, data):
    """Signed phase slope in v_th,i/R and final solver growth window."""
    if point.scan == "eigenmode":
        _, phi, apar = eigenmode(data)
        return {"phi_max": float(abs(phi).max()), "apar_max": float(abs(apar).max())}
    t, z, growth = (np.asarray(data[key]) for key in ("t", "midplane", "growth"))
    if any(x.shape != (point.windows,) or not np.isfinite(x).all() for x in (t, z, growth)):
        raise ValueError("Incomplete linear trace")
    start = t[-1] * (0.75 if point.scan == "waltz" else 0.5)
    fit = t > start
    if np.any(np.diff(t) <= 0) or fit.sum() < 2 or np.any(z[fit] == 0):
        raise ValueError("Unresolved phase fit")
    omega = float(np.polyfit(t[fit], np.unwrap(np.angle(z))[fit], 1)[0])
    result = {
        "omega": omega,
        "gamma": float(growth[-1]),
        "fit_start": float(start),
        "end": float(t[-1]),
    }
    if point.scan == "drift":
        # Preserve the notebook's positive diamagnetic guide at R/L_n=1.
        result.update(guide=point.coordinate, omega_minus_guide=omega - point.coordinate)
    elif point.scan == "waltz":
        (ref,) = GKW[GKW[:, 0] == point.coordinate]
        for key, value in zip(("gamma", "omega"), ref[1:], strict=True):
            result[f"gkw_{key}"] = float(value)
            result[f"{key}_absolute_error"] = float(abs(result[key] - value))
    return result


def load_scan(scan, root=OUTPUT):
    """Replay a complete scan in planned order. Smoke data cannot fill missing points."""
    if scan not in KINETIC + EM:
        raise ValueError(f"Unknown scan {scan}")
    version = study_io.revision()
    rows = []
    profiles = []
    hashes = set()
    for point in plan():
        if point.scan != scan or point.name == "smoke":
            continue
        data = study_io.load(root, point, version)
        if scan in EM:
            hashes.add(data["meta"]["input_sha256"])
        values = score(point, data)
        if scan == "eigenmode":
            profiles.append(eigenmode(data))
        rows.append(dict(coordinate=point.coordinate, **values))
    if len(hashes) > 1:
        raise ValueError("Mixed Waltz inputs")
    columns = {key: np.array([row[key] for row in rows]) for key in rows[0]}
    if profiles:
        columns["fields"] = profiles
    return columns


def cbc_growth_ratio(adiabatic, kinetic):
    """Compare matched wavenumbers only where the adiabatic mode grows."""
    if not np.array_equal(adiabatic["coordinate"], kinetic["coordinate"]):
        raise ValueError("Mismatched CBC wavenumbers")
    baseline = adiabatic["gamma"]
    return np.divide(
        kinetic["gamma"], baseline, out=np.full(baseline.shape, np.nan), where=baseline > 0
    )


def main(argv=None):
    points = {p.name: p for p in plan()}
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=("plan", "run", "re-score"))
    parser.add_argument("selection", nargs="?", choices=("em", "kinetic", *KINETIC, *EM, *points))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    if args.action != "plan" and not args.selection:
        parser.error("select a family, scan or point")
    if args.selection in points:
        selected = [points[args.selection]]
    else:
        scans = {"em": EM, "kinetic": KINETIC}.get(args.selection, (args.selection,))
        selected = [
            p
            for p in points.values()
            if not args.selection or (p.scan in scans and p.name != "smoke")
        ]
    if args.action == "plan":
        for point in selected:
            print(point.name)
        return
    version = study_io.revision()
    for point in selected:
        try:
            if args.action == "run":
                study_io.save(args.output, point, run(point), version)
            data = study_io.load(args.output, point, version)
            values = score(point, data)
        except (OSError, ValueError, KeyError) as exc:
            parser.exit(1, f"{point.name} incomplete: {exc}\n")
        study_io.write_json(
            args.output / f"{point.name}.json",
            {"case": point.name, "status": "diagnostic", "results": values},
        )
        print(point.name, values, flush=True)


if __name__ == "__main__":
    main()
