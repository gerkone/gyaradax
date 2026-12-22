"""Generate geometry and solver traces for the standard GKW cases."""

import argparse
from pathlib import Path

import numpy as np

from workflows.core import solver_windows

ROOT = Path(__file__).resolve().parents[2] / "tests/data/gkw_cases"
WINDOWS = {"eiv_simple": 1000, "slab_itg": 50, "geom_circ": 10}
GEOMETRY_CASES = (*WINDOWS, "sourcetime")


def build_case(name):
    """Use analytic circular geometry and the tabulated slab, as in the archive."""
    from gyaradax import (
        compute_geometry_from_input,
        geometry_from_geom_dat_and_input,
        gkparams_from_input_and_geometry,
    )
    from gyaradax.io.gkw import parse_input_dat

    path = str(ROOT / name / "input.dat")
    deck = parse_input_dat(path)
    kind = deck.get("geom", {}).get("geom_type", "s-alpha").strip("'\"").lower()
    analytic = kind in {"circ", "s-alpha", ""}
    geometry = (compute_geometry_from_input if analytic else geometry_from_geom_dat_and_input)(path)
    overrides = {"dt": 0.01} if name == "slab_itg" else {}
    params = gkparams_from_input_and_geometry(
        deck, geometry, backend="jax", parallel_closure="native", **overrides
    )
    return geometry, params, kind


def generate(name, output):
    """Cold start once, retaining the growth history across all averaging windows."""
    from gyaradax import prepare_solver

    geometry, params, kind = build_case(name)
    directory = Path(output) / name
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(
        directory / "geometry.npz",
        kind=kind,
        **{key: geometry[key] for key in ("sgrid", "bn", "ffun", "efun", "q", "shat", "eps")},
    )
    if name not in WINDOWS:
        return
    solver = prepare_solver(geometry, params)
    state = solver.initialize()
    times, growth, fluxes = [], [], []
    for result in solver_windows(solver, state, WINDOWS[name], params.naverage):
        state = result.state
        times.append(float(state.time_state.time))
        growth.append(np.asarray(state.time_state.last_growth_rate))
        fluxes.append(np.asarray(result.fluxes))
        if not np.isfinite(growth[-1]).all():
            raise FloatingPointError(f"{name} diverged at window {len(times)}")
    np.savez(directory / "fluxes.npz", time=times, fluxes=fluxes)
    np.savez(directory / "growth.npz", time=times, growth=growth)
    print(name, kind, len(times), params.naverage, params.dt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", choices=GEOMETRY_CASES, action="append")
    args = parser.parse_args()
    for name in args.case or GEOMETRY_CASES:
        generate(name, args.output)


if __name__ == "__main__":
    main()
