#!/usr/bin/env python3
"""Compare persisted gyaradax EM rollouts against matching GKW diagnostics.

The gyaradax rollouts are produced by ``scripts/generate_em_gyaradax_rollouts.py``
and live under ``<rollout-root>/<case-key>/``.  Matching GKW generated data is
resolved from ``<gkw-root>`` by translating keys such as
``observables__linear_apar_b01`` to ``observables/linear_apar_b01``.

Examples:

    python scripts/compare_em_rollouts.py --cases observables__linear_apar_b01

    python scripts/compare_em_rollouts.py \
      --rollout-root em_validation/gyaradax_rollouts \
      --gkw-root em_validation \
      --json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from verification.rollouts import (
    DATASETS,
    dataset_metrics,
    interp_to_reference_time,
    load_gkw_table,
    load_registry,
    load_rollout_array,
    select_registry_records,
    time_grid_metrics,
)

DEFAULT_GKW_ROOT = Path(os.getenv("GKW_EM_DATA_ROOT", "../em_validation"))
DEFAULT_REGISTRY = Path("gkw_ref/em_validation_cases/index.json")
DEFAULT_ROLLOUT_ROOT = DEFAULT_GKW_ROOT / "gyaradax_rollouts"
def _case_key_from_rollout_dir(path: Path) -> str:
    return path.resolve().name


def _registry_dirs(record: dict[str, Any]) -> tuple[Path, Path, Path]:
    paths = record["paths"]["structured"]
    return (
        Path(str(paths["gkw"])),
        Path(str(paths["gyaradax"])),
        Path(str(paths["rollout_comparison"])),
    )


def resolve_gkw_case_dir(case_key: str, gkw_root: Path) -> Path:
    """Resolve rollout key to a generated GKW case directory."""
    if "__" in case_key:
        parts = case_key.split("__")
        candidate = gkw_root.joinpath(*parts)
        if candidate.exists():
            return candidate
    if "_steps_" in case_key:
        prefix, steps = case_key.rsplit("_steps_", 1)
        candidate = gkw_root / prefix / f"steps_{steps}"
        if candidate.exists():
            return candidate
    candidates = [
        gkw_root / case_key,
        gkw_root / "observables" / case_key,
        gkw_root / "observables_window" / case_key,
        gkw_root / "observables_rollout_full" / case_key,
        gkw_root / "observables_rollout_short" / case_key,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    # Return the most likely path for a useful error message.
    return candidates[0]


def _available_rollout_dirs(
    *,
    rollout_root: Path,
    cases: list[str] | None,
    rollout_dirs: list[Path] | None,
) -> list[Path]:
    dirs: list[Path] = []
    if rollout_dirs:
        dirs.extend(path.resolve() for path in rollout_dirs)
    if cases:
        dirs.extend((rollout_root / case).resolve() for case in cases)
    if not dirs:
        dirs.extend(sorted(path for path in rollout_root.iterdir() if path.is_dir()))
    return dirs


def _classify_case(case_key: str, dataset_results: dict[str, Any]) -> str:
    if case_key.startswith("observables_window__"):
        return "window checkpoint"
    if "__linear_" in case_key:
        any_div = any(
            result["gkw_onset"].get("window") is not None
            or result["gyaradax_onset"].get("window") is not None
            for name, result in dataset_results.items()
            if name != "time"
        )
        return (
            "full linear observables: divergent/runaway" if any_div else "full linear observables"
        )
    if "__nonlinear_" in case_key:
        any_div = any(
            result["gkw_onset"].get("window") is not None
            or result["gyaradax_onset"].get("window") is not None
            for name, result in dataset_results.items()
            if name != "time"
        )
        return (
            "nonlinear observables: divergent/runaway"
            if any_div
            else "nonlinear observables: bounded"
        )
    return "other"


def compare_rollout(
    rollout_dir: Path,
    *,
    gkw_root: Path,
    gkw_dir_override: Path | None = None,
    abs_threshold: float,
    explosive_ratio: float,
    rel_floor: float,
) -> dict[str, Any]:
    case_key = _case_key_from_rollout_dir(rollout_dir)
    gkw_dir = (
        gkw_dir_override
        if gkw_dir_override is not None
        else resolve_gkw_case_dir(case_key, gkw_root)
    )
    if not rollout_dir.exists():
        raise FileNotFoundError(f"rollout directory not found: {rollout_dir}")
    if not gkw_dir.exists():
        raise FileNotFoundError(f"GKW directory not found for {case_key}: {gkw_dir}")

    manifest_path = rollout_dir / "manifest.json"
    manifest: dict[str, Any] = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )
    datasets: dict[str, Any] = {}
    missing: list[str] = []
    pred_time = load_rollout_array(rollout_dir / "time.npy")
    ref_time = load_gkw_table(gkw_dir / "time.dat")
    time_grid = (
        time_grid_metrics(pred_time, ref_time)
        if pred_time is not None and ref_time is not None
        else None
    )
    for name, rollout_file, gkw_file in DATASETS:
        pred = load_rollout_array(rollout_dir / rollout_file)
        ref = load_gkw_table(gkw_dir / gkw_file)
        if pred is None or ref is None:
            if pred is not None or ref is not None:
                missing.append(name)
            continue
        alignment = None
        if name != "time":
            if pred_time is None or ref_time is None:
                missing.append(name)
                continue
            pred, ref, alignment = interp_to_reference_time(pred, ref, pred_time, ref_time)
            if not len(pred):
                missing.append(name)
                continue
        datasets[name] = dataset_metrics(
            pred,
            ref,
            abs_threshold=abs_threshold,
            explosive_ratio=explosive_ratio,
            rel_floor=rel_floor,
            alignment_info=alignment,
        )

    return {
        "case_key": case_key,
        "rollout_dir": str(rollout_dir),
        "gkw_dir": str(gkw_dir),
        "classification": _classify_case(case_key, datasets),
        "align": "time",
        "time_grid": time_grid,
        "manifest": {
            key: manifest.get(key)
            for key in ("n_windows", "window_steps", "small_steps", "gyaradax_final_time")
            if key in manifest
        },
        "missing_partial_datasets": missing,
        "datasets": datasets,
    }


def _print_case(result: dict[str, Any]) -> None:
    print(f"\n## {result['case_key']} [{result['classification']}]")
    print(f"GKW: {result['gkw_dir']}")
    manifest = result.get("manifest", {})
    if manifest:
        print("manifest: " + ", ".join(f"{k}={v}" for k, v in manifest.items()))
    time_grid = result.get("time_grid")
    if time_grid:
        print(
            "time-grid: "
            f"common=[{time_grid['common_time_start']:.6e}, {time_grid['common_time_end']:.6e}], "
            f"row_max_mismatch={_fmt_optional(time_grid['row_max_abs_mismatch'])}, "
            f"row_median_mismatch={_fmt_optional(time_grid['row_median_abs_mismatch'])}"
        )
    for name, metrics in result["datasets"].items():
        g_on = metrics["gkw_onset"]
        p_on = metrics["gyaradax_onset"]
        align_info: dict[str, Any] = metrics.get("alignment") or {}
        extra = ""
        if align_info.get("alignment") == "time":
            extra = (
                f" interp_points={align_info.get('points_compared')}"
                f" common=[{align_info.get('common_time_start'):.6e},"
                f"{align_info.get('common_time_end'):.6e}]"
            )
        print(
            f"  {name}: rows={metrics['rows_compared']} cols={metrics['cols_compared']} "
            f"max_abs_diff={metrics['max_abs_diff']:.3e} "
            f"max_rel={_fmt_optional(metrics['max_rel_diff'])} "
            f"median_rel={_fmt_optional(metrics['median_rel_diff'])} "
            f"log_corr_med={_fmt_optional(metrics['log_amplitude_corr_median'])} "
            f"slope_ratio_med={_fmt_optional(metrics['log_slope_ratio_median'])} "
            f"sign={_fmt_optional(metrics['sign_agreement'])} "
            f"GKW_onset={g_on.get('window')}:{g_on.get('reason')} "
            f"GY_onset={p_on.get('window')}:{p_on.get('reason')}"
            f"{extra}"
        )


def _fmt_optional(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.3e}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="*", default=None, help="Rollout case keys to compare")
    parser.add_argument(
        "--rollout-dirs", nargs="*", type=Path, default=None, help="Explicit rollout directories"
    )
    parser.add_argument("--gkw-root", type=Path, default=DEFAULT_GKW_ROOT)
    parser.add_argument("--rollout-root", type=Path, default=DEFAULT_ROLLOUT_ROOT)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--no-registry", action="store_true")
    parser.add_argument("--regime", choices=("linear", "nonlinear"), default=None)
    parser.add_argument("--setting", default=None, help="Registry setting name to select")
    parser.add_argument(
        "--stage",
        choices=("fixed_steps", "window_001", "rollout", "rollout_short", "rollout_full"),
        default=None,
    )
    parser.add_argument("--write-case-json", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Resolve paths without reading data")
    parser.add_argument("--json", action="store_true", help="Emit JSON")
    parser.add_argument(
        "--abs-threshold",
        type=float,
        default=1e8,
        help="Magnitude threshold for contextual divergence/onset flagging",
    )
    parser.add_argument(
        "--explosive-ratio",
        type=float,
        default=1e6,
        help="Monotone growth ratio for explosive-growth onset flagging",
    )
    parser.add_argument("--rel-floor", type=float, default=1e-30)
    args = parser.parse_args()

    use_registry = (
        not args.no_registry
        and args.registry.exists()
        and (
            args.regime is not None
            or args.stage is not None
            or args.setting is not None
            or args.cases is not None
        )
    )
    results: list[dict[str, Any]] = []
    case_json_paths: list[Path] = []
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
            gkw_dir, rollout_dir, case_json = _registry_dirs(record)
            if args.dry_run:
                result = {
                    "case_key": rollout_dir.name,
                    "registry_case": record.get("case"),
                    "rollout_dir": str(rollout_dir),
                    "gkw_dir": str(gkw_dir),
                    "comparison_json": str(case_json),
                    "dry_run": True,
                }
            else:
                result = compare_rollout(
                    rollout_dir,
                    gkw_root=args.gkw_root,
                    gkw_dir_override=gkw_dir,
                    abs_threshold=args.abs_threshold,
                    explosive_ratio=args.explosive_ratio,
                    rel_floor=args.rel_floor,
                )
                result["registry_case"] = record.get("case")
            results.append(result)
            case_json_paths.append(case_json)
    else:
        if args.regime is not None or args.stage is not None:
            raise ValueError("--regime/--stage filters require registry mode")
        rollout_dirs = _available_rollout_dirs(
            rollout_root=args.rollout_root, cases=args.cases, rollout_dirs=args.rollout_dirs
        )
        if args.dry_run:
            results = [
                {"case_key": rollout_dir.name, "rollout_dir": str(rollout_dir), "dry_run": True}
                for rollout_dir in rollout_dirs
            ]
        else:
            results = [
                compare_rollout(
                    rollout_dir,
                    gkw_root=args.gkw_root,
                    abs_threshold=args.abs_threshold,
                    explosive_ratio=args.explosive_ratio,
                    rel_floor=args.rel_floor,
                )
                for rollout_dir in rollout_dirs
            ]

    if args.write_case_json and not args.dry_run:
        for result, path in zip(results, case_json_paths):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    payload = {
        "gkw_root": str(args.gkw_root.resolve()),
        "rollout_root": str(args.rollout_root.resolve()),
        "abs_threshold": args.abs_threshold,
        "explosive_ratio": args.explosive_ratio,
        "rel_floor": args.rel_floor,
        "align": "time",
        "results": results,
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            f"Compared {len(results)} rollouts; align=time; "
            f"abs_threshold={args.abs_threshold:.3e}; explosive_ratio={args.explosive_ratio:.3e}"
        )
        for result in results:
            if result.get("dry_run"):
                print(
                    f"[DRY] {result['case_key']}: "
                    f"GKW={result.get('gkw_dir', 'n/a')} "
                    f"GY={result.get('rollout_dir', 'n/a')}"
                )
            else:
                _print_case(result)


if __name__ == "__main__":
    main()
