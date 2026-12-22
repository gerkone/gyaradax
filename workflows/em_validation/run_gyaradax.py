"""Generate persistent gyaradax EM rollouts for GKW generated cases.

The script consumes existing GKW generated data directories containing
``input.dat`` and ``geom.dat``.  It runs gyaradax from the matching initial
condition over GKW diagnostic windows and writes compact NumPy outputs under an
external root for side-by-side analysis with GKW diagnostics.

Example: python -m workflows.em_validation.run_gyaradax --stage window_001 --device 0
"""

from __future__ import annotations

import argparse
import datetime as _dt
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from workflows.core import solver_windows, write_json
from workflows.em_validation.registry import add_selection, selection
from workflows.runtime import configure_runtime_env


def _time_rows(case_dir: Path) -> np.ndarray | None:
    from gyaradax.io.gkw import load_gkw_table

    data = load_gkw_table(case_dir / "time.dat", optional=True)
    if data is None or data.size == 0:
        return None
    return np.asarray(data[:, 0], dtype=np.float64)


def generate_rollout(
    *,
    case_dir: Path,
    output_dir: Path,
    n_windows: int | None,
    overwrite: bool,
    disp_par_conserve: int = 0,
    disp_par_conserve_kycut: float = 0.0,
) -> dict[str, Any]:
    from gyaradax import prepare_solver
    from gyaradax.io.gkw import run_inputs
    from workflows.em_validation.rollouts import flux_channels

    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"output directory exists: {output_dir} (use --overwrite)")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    geometry, params, control = run_inputs(case_dir, backend="jax", parallel_closure="native")
    window_steps = params.naverage
    gkw_times = _time_rows(case_dir)
    total_windows = len(gkw_times) if gkw_times is not None else int(control.get("ntime", 1))
    if n_windows is not None:
        total_windows = min(total_windows, n_windows)
    if total_windows < 1:
        raise ValueError(f"no windows selected for {case_dir}")

    if disp_par_conserve:
        params = replace(
            params,
            disp_par_conserve=int(disp_par_conserve),
            disp_par_conserve_kycut=float(disp_par_conserve_kycut),
        )
    solver = prepare_solver(geometry, params)
    state = solver.initialize()

    history = {}
    for result in solver_windows(solver, state, total_windows, window_steps):
        state = result.state
        df = np.asarray(state.df)
        row = dict(
            time=float(state.time_state.time),
            state_norm=np.linalg.norm(df.ravel()),
            max_abs_df=np.max(np.abs(df)),
        )
        for channel, values in flux_channels(solver, state.df, result.fluxes).items():
            row["fluxes" if channel == "es" else f"fluxes_{channel}"] = values
        for key, value in row.items():
            history.setdefault(key, []).append(value)
    arrays = {key: np.stack(values) for key, values in history.items()}
    arrays["final_df"] = df
    if gkw_times is not None:
        arrays["gkw_time"] = gkw_times[:total_windows]
    for key, array in arrays.items():
        np.save(output_dir / f"{key}.npy", array)

    manifest: dict[str, Any] = {
        "case_dir": str(case_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "created_utc": _dt.datetime.now(tz=_dt.timezone.utc).isoformat(),
        "n_windows": total_windows,
        "window_steps": window_steps,
        "small_steps": total_windows * window_steps,
        "gyaradax_final_time": float(state.time_state.time),
        "n_species": solver.grid.nsp,
        "adiabatic_electrons": bool(params.adiabatic_electrons),
        "nlapar": bool(params.nlapar),
        "nlbpar": bool(params.nlbpar),
        "ntime": int(control.get("ntime", 1)),
        "disable_per_ky_norm": params.disable_per_ky_norm,
        "outputs": {f"{k}.npy": list(v.shape) for k, v in arrays.items()},
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--device", type=int, default=-1, help="CUDA index, -1 keeps current visibility")
    parser.add_argument("--device-list", help="Comma-separated CUDA indices, overrides --device")
    parser.add_argument("--preallocate", choices=("true", "false"), default="false")
    add_selection(parser)
    parser.add_argument("--n-windows", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--disp-par-conserve",
        type=int,
        default=0,
        help="conservative parallel dissipation mode (0 off, 2 recommended)",
    )
    parser.add_argument(
        "--disp-par-conserve-kycut",
        type=float,
        default=0.0,
        help="project only modes with 0 < kthrho <= kycut",
    )
    args = parser.parse_args()
    configure_runtime_env(
        device=args.device, device_list=args.device_list, preallocate=args.preallocate
    )
    summaries = []
    for record in selection(args):
        paths = record["paths"]
        case_dir, out_dir = paths["gkw"], paths["gyaradax"]
        if args.dry_run:
            manifest = {
                "case_dir": str(case_dir.resolve()),
                "output_dir": str(out_dir.resolve()),
                "dry_run": True,
            }
        else:
            manifest = generate_rollout(
                case_dir=case_dir,
                output_dir=out_dir,
                n_windows=args.n_windows,
                overwrite=args.overwrite,
                disp_par_conserve=args.disp_par_conserve,
                disp_par_conserve_kycut=args.disp_par_conserve_kycut,
            )
        summaries.append(manifest)
        status = "DRY" if args.dry_run else "OK"
        suffix = (
            ""
            if args.dry_run
            else f" windows={manifest['n_windows']} final_time={manifest['gyaradax_final_time']:.6e}"
        )
        print(f"[{status}] {case_dir} -> {out_dir}{suffix}")

    if not args.dry_run:
        index_path = args.data_root / "gyaradax_rollout_manifest.json"
        write_json(index_path, summaries)
        print(f"wrote {index_path}")


if __name__ == "__main__":
    main()
