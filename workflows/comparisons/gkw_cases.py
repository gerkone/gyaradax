"""Generate the archived standard-case traces for notebooks/gkw_cases.ipynb."""

import argparse
from pathlib import Path

import numpy as np

from gyaradax.io.gkw import load_gkw_table
from workflows.core import solver_windows

ROOT = Path(__file__).resolve().parents[2] / "tests/data/gkw_cases"
WINDOWS = {"eiv_simple": 1000, "slab_itg": 50, "geom_circ": 10}
GEOMETRY_CASES = (*WINDOWS, "sourcetime")
REFERENCE_CASES = (*GEOMETRY_CASES, "miller_mb", "kinetic_elec")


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
    overrides = {"dtim": 0.01} if name == "slab_itg" else {}
    params = gkparams_from_input_and_geometry(deck, geometry, **overrides)
    return geometry, params, kind


def geometry_profiles(geometry, reference):
    """Return profiles in GKW's sign convention and peak-normalized max errors."""
    profiles = {}
    for key, field, sign in (("bn", "bn", 1), ("F", "ffun", 1), ("E_eps_zeta", "efun", -1)):
        ref = np.asarray(reference[key])
        sim = sign * np.asarray(geometry[field])
        if ref.shape != sim.shape or ref.shape != np.shape(geometry["sgrid"]):
            raise ValueError(f"{key} geometry grid mismatch")
        error = np.max(np.abs(ref - sim)) / (np.max(np.abs(ref)) + 1e-30)
        profiles[key] = (sim, ref, float(error))
    return profiles


def reference_data(name):
    directory = ROOT / name / "reference"
    if name == "sourcetime":
        return {
            k: float(np.mean(load_gkw_table(directory / f"{k}_es.dat"))) for k in ("eflux", "vflux")
        }
    return {k: load_gkw_table(directory / f"{k}.dat", optional=True) for k in ("time", "fluxes")}


def growth_summary(growth, ref_time):
    """Keep the archived magnitude score and expose a reversal of growth or damping."""
    if len(growth) <= 10:
        return None
    sim = float(np.mean(np.abs(growth[-10:]), axis=0).mean())
    signed = float(np.mean(growth[-10:]))
    target = float(ref_time[-1, 1])
    ref = abs(target)
    return {
        "mean_gamma": signed,
        "reference_gamma": target,
        "opposite_sign": signed * target < 0,
        "mean_abs_gamma": sim,
        "reference_abs_gamma": ref,
        "magnitude_error_percent": 100 * abs(sim - ref) / ref if ref else None,
    }


def geometry_report(name, output):
    """Read the saved model and compare with geom.dat where available."""
    from gyaradax.io.gkw import load_geom_dat_file

    path = Path(output) / name / "geometry.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        geometry = dict(data)
    reference = ROOT / name / "reference/geom.dat"
    profiles = (
        geometry_profiles(geometry, load_geom_dat_file(str(reference)))
        if reference.exists()
        else {}
    )
    return geometry, profiles


def growth_curve(growth):
    """Trailing 20-window display average for the longer archived traces."""
    values = np.asarray(growth)
    if len(values) <= 20:
        return values
    return np.lib.stride_tricks.sliding_window_view(values, 20, axis=0).mean(-1)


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
