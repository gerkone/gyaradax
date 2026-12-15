#!/usr/bin/env python3
"""Compare a gyaradax run against a loaded GKW EM checkpoint case.

The case directory is expected to contain at least ``input.dat``, ``geom.dat``,
``FDS``, and the legacy diagnostic files produced by GKW (for example
``fluxes.dat`` and ``fluxes_em.dat``).  The script evolves gyaradax from the
same ``init_f`` initial condition for the requested number of small steps,
compares the evolved state with the binary GKW ``FDS`` dump, and separates
state/evolution differences from same-state diagnostic differences.

Examples:

    python scripts/compare_em_gkw_checkpoint.py \
      "$GYARADAX_EM_ROOT"/linear/gkw/window_001/linear_apar_b01_window_001

    python scripts/compare_em_gkw_checkpoint.py CASE_DIR --json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _runtime_config_loader import configure_runtime_env


# Parse runtime flags before importing JAX or gyaradax modules.  CUDA device
# visibility and XLA preallocation must be configured before JAX initializes.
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
from gyaradax.diagnostics.fluxes import state_integrals
from gyaradax.core.params import gkparams_from_input_and_geometry
from verification.rollouts import flux_channels, gkw_control, load_gkw_table, normalization_disabled


def _relative_l2(pred: Any, ref: Any) -> float:
    pred_arr = np.asarray(pred)
    ref_arr = np.asarray(ref)
    denom = float(np.linalg.norm(ref_arr.reshape(-1)))
    if denom == 0.0:
        return math.inf if float(np.linalg.norm(pred_arr.reshape(-1))) != 0.0 else 0.0
    return float(np.linalg.norm((pred_arr - ref_arr).reshape(-1)) / denom)


def _max_abs_diff(pred: Any, ref: Any) -> float:
    return float(np.max(np.abs(np.asarray(pred) - np.asarray(ref))))


def _state_metrics(pred: Any, ref: Any) -> dict[str, float]:
    pred_arr = np.asarray(pred)
    ref_arr = np.asarray(ref)
    return {
        "rel_l2": _relative_l2(pred_arr, ref_arr),
        "max_abs": _max_abs_diff(pred_arr, ref_arr),
        "pred_l2": float(np.linalg.norm(pred_arr.reshape(-1))),
        "ref_l2": float(np.linalg.norm(ref_arr.reshape(-1))),
        "pred_max_abs": float(np.max(np.abs(pred_arr))),
        "ref_max_abs": float(np.max(np.abs(ref_arr))),
    }


def _ascii_half_ulp(value: float) -> float:
    """Approximate half-ulp for GKW ``es13.5`` legacy diagnostic output."""
    value = abs(float(value))
    if value == 0.0 or not math.isfinite(value):
        return 5.0e-6
    return 0.5e-5 * 10.0 ** math.floor(math.log10(value))


def _column_metrics(pred: np.ndarray, ref: np.ndarray) -> list[dict[str, Any]]:
    pred = np.asarray(pred, dtype=float).reshape(-1)
    ref = np.asarray(ref, dtype=float).reshape(-1)
    n = max(pred.size, ref.size)
    out: list[dict[str, Any]] = []
    for i in range(n):
        p = float(pred[i]) if i < pred.size else math.nan
        r = float(ref[i]) if i < ref.size else math.nan
        abs_diff = abs(p - r)
        rel_diff = abs_diff / abs(r) if r != 0.0 and math.isfinite(r) else None
        env = _ascii_half_ulp(r)
        out.append(
            {
                "col": i,
                "pred": p,
                "ref": r,
                "abs_diff": abs_diff,
                "rel_diff": rel_diff,
                "ascii_half_ulp": env,
                "within_ascii_envelope": bool(abs_diff <= env),
            }
        )
    return out


def _load_reference_row(path: Path, row_index: int) -> np.ndarray | None:
    data = load_gkw_table(path)
    if data is None:
        return None
    idx = min(max(row_index, 0), data.shape[0] - 1)
    return np.asarray(data[idx]).reshape(-1)


def _reference_row_index(case_dir: Path, dump_time: float) -> int:
    times = load_gkw_table(case_dir / "time.dat")
    if times is None:
        return -1
    return int(np.argmin(np.abs(times[:, 0] - dump_time)))


def compare_case(case_dir: Path, n_steps: int | None, disable_normalization: str) -> dict[str, Any]:
    case_dir = case_dir.resolve()
    control = gkw_control(case_dir)
    if n_steps is None:
        n_steps = int(control.get("ntime", 1)) * int(control.get("naverage", 1))

    geometry = load_geometry(str(case_dir))
    params0 = gkparams_from_input_and_geometry(str(case_dir / "input.dat"), geometry)
    original_naverage = int(params0.naverage)
    disabled_by_gkw = normalization_disabled(control)
    should_disable = disable_normalization == "always" or (
        disable_normalization == "auto" and disabled_by_gkw
    )
    params = replace(params0, naverage=10**9) if should_disable else params0

    solver = prepare_solver(geometry, params)
    checkpoint = solver.load_gkw(str(case_dir / "FDS"))
    gkw_df = checkpoint.df
    dump_time = float(checkpoint.time_state.time)
    evolved = solver.run(solver.initialize(), steps=n_steps)
    evolved_df = evolved.state.df

    evolved_np = np.asarray(evolved_df)
    gkw_np = np.asarray(gkw_df)
    state_comparison: dict[str, Any] = {"overall": _state_metrics(evolved_np, gkw_np)}
    if evolved_np.ndim == 6:
        state_comparison["species"] = [
            _state_metrics(evolved_np[i], gkw_np[i]) for i in range(evolved_np.shape[0])
        ]

    _, gkw_es = state_integrals(gkw_df, solver.geometry, params, solver.pre)
    diag_gkw_state = flux_channels(solver, gkw_df, gkw_es)
    diag_evolved = flux_channels(solver, evolved_df, evolved.fluxes)

    ref_idx = _reference_row_index(case_dir, dump_time)
    ref_rows = {
        "es": _load_reference_row(case_dir / "fluxes.dat", ref_idx),
        "em": _load_reference_row(case_dir / "fluxes_em.dat", ref_idx),
        "bpar": _load_reference_row(case_dir / "fluxes_bpar.dat", ref_idx),
    }

    diagnostic_comparison: dict[str, Any] = {}
    for key, pred in diag_gkw_state.items():
        ref = ref_rows.get(key)
        if ref is not None:
            diagnostic_comparison[f"gkw_fds_to_ascii_{key}"] = _column_metrics(pred, ref)
    for key, pred in diag_evolved.items():
        ref = ref_rows.get(key)
        if ref is not None:
            diagnostic_comparison[f"evolved_to_ascii_{key}"] = _column_metrics(pred, ref)
    for key, pred in diag_evolved.items():
        if key in diag_gkw_state:
            diagnostic_comparison[f"evolved_to_gkw_fds_diag_{key}"] = _column_metrics(
                pred, diag_gkw_state[key]
            )

    return {
        "case_dir": str(case_dir),
        "n_steps": n_steps,
        "original_naverage": original_naverage,
        "normalization_disabled_by_gkw": disabled_by_gkw,
        "normalization_disabled_for_gyaradax": should_disable,
        "n_species": solver.grid.nsp,
        "dump_time": dump_time,
        "gyaradax_time": float(evolved.state.time_state.time),
        "reference_row_index": ref_idx,
        "state_comparison": state_comparison,
        "diagnostic_comparison": diagnostic_comparison,
    }


def _fmt_float(x: Any) -> str:
    if x is None:
        return "n/a"
    try:
        return f"{float(x):.6e}"
    except (TypeError, ValueError):
        return str(x)


def print_text_report(result: dict[str, Any]) -> None:
    print(f"case: {result['case_dir']}")
    print(
        "steps: "
        f"{result['n_steps']} small steps; "
        f"gyaradax_time={_fmt_float(result['gyaradax_time'])}; "
        f"gkw_dump_time={_fmt_float(result['dump_time'])}"
    )
    print(
        "normalization: "
        f"gkw_disabled={result['normalization_disabled_by_gkw']} "
        f"gyaradax_disabled={result['normalization_disabled_for_gyaradax']}"
    )
    print("\nstate comparison (gyaradax evolved vs GKW binary FDS)")
    overall = result["state_comparison"]["overall"]
    print(
        "  overall: "
        f"rel_l2={overall['rel_l2']:.12e} "
        f"max_abs={overall['max_abs']:.12e} "
        f"pred_l2={overall['pred_l2']:.12e} "
        f"ref_l2={overall['ref_l2']:.12e}"
    )
    for i, metrics in enumerate(result["state_comparison"].get("species", [])):
        print(f"  species {i}: rel_l2={metrics['rel_l2']:.12e} max_abs={metrics['max_abs']:.12e}")

    print("\ndiagnostic comparisons")
    for name, rows in result["diagnostic_comparison"].items():
        max_abs = max((float(row["abs_diff"]) for row in rows), default=0.0)
        max_rel = max(
            (float(row["rel_diff"]) for row in rows if row["rel_diff"] is not None),
            default=0.0,
        )
        outside = sum(1 for row in rows if not row["within_ascii_envelope"])
        print(
            f"  {name}: max_abs={max_abs:.12e} "
            f"max_rel={max_rel:.12e} outside_ascii={outside}/{len(rows)}"
        )
        for row in rows:
            rel = _fmt_float(row["rel_diff"])
            print(
                f"    col {row['col']}: pred={row['pred']:.12e} "
                f"ref={row['ref']:.12e} abs={row['abs_diff']:.12e} "
                f"rel={rel} ascii_half_ulp={row['ascii_half_ulp']:.1e} "
                f"within={row['within_ascii_envelope']}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_dir", type=Path, help="GKW generated case directory")
    parser.add_argument(
        "--device",
        type=int,
        default=-1,
        help="CUDA device index; -1 preserves existing CUDA_VISIBLE_DEVICES.",
    )
    parser.add_argument(
        "--device-list",
        type=str,
        default=None,
        help="Comma-separated CUDA device ids; overrides --device.",
    )
    parser.add_argument(
        "--preallocate",
        choices=("true", "false"),
        default="false",
        help="Set XLA_PYTHON_CLIENT_PREALLOCATE before JAX import.",
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=None,
        help="Small gyaradax steps to run. Defaults to NTIME*NAVERAGE from input.dat.",
    )
    parser.add_argument(
        "--disable-linear-normalization",
        choices=("auto", "always", "never"),
        default="auto",
        help=(
            "Disable gyaradax linear-window normalization by setting params.naverage "
            "very large. 'auto' does this when GKW normalized=false and "
            "normalize_per_toroidal_mode=false."
        ),
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = parser.parse_args()

    result = compare_case(args.case_dir, args.n_steps, args.disable_linear_normalization)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print_text_report(result)


if __name__ == "__main__":
    main()
