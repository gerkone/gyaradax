#!/usr/bin/env python3
"""Compare the selected EM cases on the physical time grid shared with GKW."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from workflows.comparisons.registry import add_selection, selection
from workflows.comparisons.rollouts import DATASETS, Rollout, dataset_metrics, format_metric
from workflows.core import write_json, json_safe


def compare_rollout(record, *, abs_threshold, explosive_ratio, rel_floor):
    case_key = record["case"]
    paths = record["paths"]
    rollout_dir, gkw_dir = paths["gyaradax"], paths["gkw"]
    if not rollout_dir.exists():
        raise FileNotFoundError(f"rollout directory not found: {rollout_dir}")
    if not gkw_dir.exists():
        raise FileNotFoundError(f"GKW directory not found for {case_key}: {gkw_dir}")

    manifest_path = rollout_dir / "manifest.json"
    manifest: dict[str, Any] = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )
    datasets: dict[str, Any] = {}
    rollout = Rollout(record)
    for name in DATASETS:
        aligned = rollout.aligned(name)
        if aligned is None:
            continue
        pred, ref = aligned
        datasets[name] = dataset_metrics(
            pred,
            ref,
            abs_threshold=abs_threshold,
            explosive_ratio=explosive_ratio,
            rel_floor=rel_floor,
            times=rollout.times,
        )
        datasets[name]["alignment"] = dict(
            alignment="time",
            interpolation="gyaradax_to_gkw_time_linear_value",
            target="gkw_time",
            points_compared=len(rollout.times),
            common_time_start=rollout.grid["common_time_start"],
            common_time_end=rollout.grid["common_time_end"],
        )

    runaway = any(
        item[key]["window"] is not None
        for item in datasets.values()
        for key in ("gkw_onset", "gyaradax_onset")
    )
    return {
        "case_key": case_key,
        "rollout_dir": str(rollout_dir),
        "gkw_dir": str(gkw_dir),
        "classification": f"{record['regime']} {record['stage']}"
        + (" (runaway)" if runaway else ""),
        "time_grid": rollout.grid,
        "manifest": {
            key: manifest.get(key)
            for key in ("n_windows", "window_steps", "small_steps", "gyaradax_final_time")
            if key in manifest
        },
        "missing_partial_datasets": rollout.missing,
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
            f"rows={time_grid['pred_rows']}/{time_grid['ref_rows']}"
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
            f"max_abs_diff={format_metric(metrics['max_abs_diff'])} "
            f"max_rel={format_metric(metrics['max_rel_diff'])} "
            f"median_rel={format_metric(metrics['median_rel_diff'])} "
            f"log_corr_med={format_metric(metrics['log_amplitude_corr_median'])} "
            f"slope_ratio_med={format_metric(metrics['log_slope_ratio_median'])} "
            f"sign={format_metric(metrics['sign_agreement'])} "
            f"GKW_onset={g_on.get('window')}:{g_on.get('reason')} "
            f"GY_onset={p_on.get('window')}:{p_on.get('reason')}"
            f"{extra}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_selection(parser)
    parser.add_argument("--write-case-json", action="store_true")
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

    results = []
    for record in selection(args):
        paths = record["paths"]
        if args.dry_run:
            result = dict(
                case_key=record["case"],
                rollout_dir=str(paths["gyaradax"]),
                gkw_dir=str(paths["gkw"]),
                comparison_json=str(paths["rollout_comparison"]),
                dry_run=True,
            )
        else:
            result = compare_rollout(
                record,
                abs_threshold=args.abs_threshold,
                explosive_ratio=args.explosive_ratio,
                rel_floor=args.rel_floor,
            )
            result = json_safe(result)
            if args.write_case_json:
                write_json(paths["rollout_comparison"], result)
        results.append(result)

    payload = {
        "data_root": str(args.data_root.resolve()),
        "abs_threshold": args.abs_threshold,
        "explosive_ratio": args.explosive_ratio,
        "rel_floor": args.rel_floor,
        "results": results,
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            f"Compared {len(results)} rollouts; "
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

    if not args.dry_run and any(not r["datasets"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
