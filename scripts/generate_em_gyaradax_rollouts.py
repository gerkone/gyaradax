#!/usr/bin/env python3
"""Generate persistent gyaradax EM rollouts for GKW generated cases.

The script consumes existing GKW generated data directories containing
``input.dat`` and ``geom.dat``.  It runs gyaradax from the matching initial
condition over GKW diagnostic windows and writes compact NumPy outputs under an
external root for side-by-side analysis with GKW diagnostics.

Examples:

    python scripts/generate_em_gyaradax_rollouts.py \
      --case-dirs em_validation/observables_window/linear_apar_b01_window_001 \
      --n-windows 1 --device 0 --overwrite

    python scripts/generate_em_gyaradax_rollouts.py \
      --gkw-root em_validation \
      --cases nonlinear_apar_b01 nonlinear_apar_bpar_b01 \
      --n-windows 1 --device 0 --overwrite
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _runtime_config_loader import configure_runtime_env

from verification.rollouts import (
    EM_ROOT,
    flux_channels,
    gkw_control,
    load_gkw_table,
    load_registry,
    normalization_disabled,
    select_registry_records,
)

# Runtime flags must be applied before importing JAX or gyaradax modules.
_runtime_parser = argparse.ArgumentParser(add_help=False)
_runtime_parser.add_argument("--device", type=int, default=-1)
_runtime_parser.add_argument("--device-list", type=str, default=None)
_runtime_parser.add_argument("--preallocate", choices=("true", "false"), default="false")
_runtime_args, _ = _runtime_parser.parse_known_args()
configure_runtime_env(
    device=_runtime_args.device,
    device_list=_runtime_args.device_list,
    preallocate=_runtime_args.preallocate,
)

from gyaradax.core.jax_config import enable_x64

enable_x64()

from gyaradax import load_geometry, prepare_solver
from gyaradax.core.params import gkparams_from_input_and_geometry

DEFAULT_REGISTRY = Path("gkw_ref/em_validation_cases/index.json")
DEFAULT_OUTPUT_ROOT = EM_ROOT / "gyaradax_rollouts"


def _time_rows(case_dir: Path) -> np.ndarray | None:
    data = load_gkw_table(case_dir / "time.dat")
    if data is None or data.size == 0:
        return None
    return np.asarray(data[:, 0], dtype=np.float64)


def _available_windows(case_dir: Path, default_windows: int) -> int:
    times = _time_rows(case_dir)
    if times is not None:
        return int(times.shape[0])
    return default_windows


def _case_output_name(case_dir: Path, gkw_root: Path) -> str:
    case_dir = case_dir.resolve()
    gkw_root = gkw_root.resolve()
    try:
        rel = case_dir.relative_to(gkw_root)
        return "__".join(rel.parts)
    except ValueError:
        return case_dir.name


def _candidate_case_dirs(gkw_root: Path, case: str) -> list[Path]:
    case_path = Path(case)
    if case_path.is_absolute() or case_path.exists():
        return [case_path]
    candidates = [
        gkw_root / case,
        gkw_root / "observables" / case,
        gkw_root / "observables_window" / case,
        gkw_root / "observables_rollout_full" / case,
        gkw_root / "observables_rollout_short" / case,
    ]
    if "_steps_" in case:
        prefix, steps = case.rsplit("_steps_", 1)
        candidates.append(gkw_root / prefix / f"steps_{steps}")
    return candidates


def _registry_dirs(record: dict[str, Any]) -> tuple[Path, Path]:
    paths = record["paths"]["structured"]
    return Path(str(paths["gkw"])), Path(str(paths["gyaradax"]))


def _resolve_case_dirs(gkw_root: Path, cases: list[str], case_dirs: list[Path]) -> list[Path]:
    resolved: list[Path] = []
    for raw_dir in case_dirs:
        path = raw_dir.expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"case directory does not exist: {path}")
        resolved.append(path)
    for case in cases:
        matches = [
            p.expanduser().resolve() for p in _candidate_case_dirs(gkw_root, case) if p.exists()
        ]
        if not matches:
            tried = ", ".join(str(p) for p in _candidate_case_dirs(gkw_root, case))
            raise FileNotFoundError(f"could not resolve case {case!r}; tried: {tried}")
        resolved.append(matches[0])
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in resolved:
        if path not in seen:
            seen.add(path)
            unique.append(path)
    return unique


def _write_manifest(output_dir: Path, manifest: dict[str, Any]) -> None:
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")


def generate_rollout(
    *,
    case_dir: Path,
    output_dir: Path,
    n_windows: int | None,
    overwrite: bool,
    disp_par_conserve: int = 0,
    disp_par_conserve_kycut: float = 0.0,
) -> dict[str, Any]:
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"output directory exists: {output_dir} (use --overwrite)")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    geometry = load_geometry(str(case_dir))
    params0 = gkparams_from_input_and_geometry(str(case_dir / "input.dat"), geometry)
    control = gkw_control(case_dir)
    window_steps = int(params0.naverage)
    total_windows = _available_windows(case_dir, int(control.get("ntime", 1)))
    if n_windows is not None:
        total_windows = min(total_windows, n_windows)
    if total_windows < 1:
        raise ValueError(f"no windows selected for {case_dir}")

    disabled_by_gkw = normalization_disabled(control)
    params = replace(params0, naverage=10**9) if disabled_by_gkw else params0
    if disp_par_conserve:
        params = replace(
            params,
            disp_par_conserve=int(disp_par_conserve),
            disp_par_conserve_kycut=float(disp_par_conserve_kycut),
        )
    solver = prepare_solver(geometry, params)
    state = solver.initialize()

    times: list[float] = []
    fluxes: list[np.ndarray] = []
    fluxes_em: list[np.ndarray] = []
    fluxes_bpar: list[np.ndarray] = []
    state_norm: list[float] = []
    max_abs_df: list[float] = []

    for _ in range(total_windows):
        result = solver.run(state, steps=window_steps)
        state = result.state
        df = state.df
        diag = flux_channels(solver, df, result.fluxes)
        times.append(float(state.time_state.time))
        fluxes.append(diag["es"])
        if "em" in diag:
            fluxes_em.append(diag["em"])
        if "bpar" in diag:
            fluxes_bpar.append(diag["bpar"])
        df_np = np.asarray(df)
        state_norm.append(float(np.linalg.norm(df_np.reshape(-1))))
        max_abs_df.append(float(np.max(np.abs(df_np))))

    np.save(output_dir / "time.npy", np.asarray(times, dtype=np.float64))
    np.save(output_dir / "fluxes.npy", np.stack(fluxes))
    if fluxes_em:
        np.save(output_dir / "fluxes_em.npy", np.stack(fluxes_em))
    if fluxes_bpar:
        np.save(output_dir / "fluxes_bpar.npy", np.stack(fluxes_bpar))
    np.save(output_dir / "state_norm.npy", np.asarray(state_norm, dtype=np.float64))
    np.save(output_dir / "max_abs_df.npy", np.asarray(max_abs_df, dtype=np.float64))
    np.save(output_dir / "final_df.npy", np.asarray(df))

    gkw_times = _time_rows(case_dir)
    if gkw_times is not None:
        np.save(output_dir / "gkw_time.npy", gkw_times[:total_windows])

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
        "normalization_disabled_by_gkw": disabled_by_gkw,
        "normalization_disabled_for_gyaradax": disabled_by_gkw,
        "outputs": {
            "time.npy": list(np.asarray(times).shape),
            "fluxes.npy": list(np.stack(fluxes).shape),
            "state_norm.npy": [len(state_norm)],
            "max_abs_df.npy": [len(max_abs_df)],
            "final_df.npy": list(np.asarray(df).shape),
        },
    }
    if fluxes_em:
        manifest["outputs"]["fluxes_em.npy"] = list(np.stack(fluxes_em).shape)
    if fluxes_bpar:
        manifest["outputs"]["fluxes_bpar.npy"] = list(np.stack(fluxes_bpar).shape)
    if gkw_times is not None:
        manifest["outputs"]["gkw_time.npy"] = [int(min(gkw_times.shape[0], total_windows))]
    _write_manifest(output_dir, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gkw-root", type=Path, default=EM_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--no-registry", action="store_true")
    parser.add_argument("--regime", choices=("linear", "nonlinear"), default=None)
    parser.add_argument("--setting", default=None, help="Registry setting name to select")
    parser.add_argument(
        "--stage",
        choices=("fixed_steps", "window_001", "rollout", "rollout_short", "rollout_full"),
        default=None,
    )
    parser.add_argument("--cases", nargs="*", default=[])
    parser.add_argument("--case-dirs", nargs="*", type=Path, default=[])
    parser.add_argument("--n-windows", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--disp-par-conserve", type=int, default=0,
                        help="conservative parallel dissipation mode "
                             "(0 off, 2 recommended)")
    parser.add_argument("--disp-par-conserve-kycut", type=float, default=0.0,
                        help="project only modes with 0 < kthrho <= kycut")
    parser.add_argument("--device", type=int, default=-1)
    parser.add_argument("--device-list", type=str, default=None)
    parser.add_argument("--preallocate", choices=("true", "false"), default="false")
    args = parser.parse_args()

    use_registry = not args.no_registry and args.registry.exists()
    case_pairs: list[tuple[Path, Path]] = []
    if use_registry:
        registry = load_registry(args.registry, args.gkw_root)
        records = select_registry_records(
            registry,
            cases=args.cases,
            regime=args.regime,
            stage=args.stage,
            setting=args.setting,
        )
        for record in records:
            case_pairs.append(_registry_dirs(record))
    else:
        if not args.cases and not args.case_dirs:
            parser.error("provide at least one --cases entry or --case-dirs entry")
        if args.regime is not None or args.stage is not None or args.setting is not None:
            raise ValueError("--regime/--stage/--setting filters require registry mode")
        case_dirs = _resolve_case_dirs(args.gkw_root, args.cases, args.case_dirs)
        for case_dir in case_dirs:
            name = _case_output_name(case_dir, args.gkw_root)
            case_pairs.append((case_dir, args.output_root / name))

    summaries: list[dict[str, Any]] = []
    for case_dir, out_dir in case_pairs:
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
        index_root = args.output_root if not use_registry else args.gkw_root
        index_root.mkdir(parents=True, exist_ok=True)
        index_path = index_root / "gyaradax_rollout_manifest.json"
        with index_path.open("w", encoding="utf-8") as f:
            json.dump(summaries, f, indent=2, sort_keys=True)
            f.write("\n")
        print(f"wrote {index_path}")


if __name__ == "__main__":
    main()
