"""Matched SBP wave refinements. Launch one process per shard."""

import argparse
import csv
import json
import traceback
from dataclasses import asdict
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from verification import study_io, theory
from verification.decision import Case, wave_options

# Fixed RK4 steps per diagnostic interval, based on the pilot stability limits.
# Keep the same physical time grid across spatial and dissipation comparisons.
STEPS = {
    "E2-high": 12,
    "K4-critical": 8,
    "K4": 8,
    "E3": 12,
    "N1": 24,
    "K2": 28,
    "K3": 32,
    "K1": 3,
    "K5": 8,
    "K6": 5,
    "K7": 3,
    "E1": 6,
    "E2": 12,
    "E2-mid": 12,
    "E4": 4,
    "C2": 4,
}


def plan():
    for label, steps in STEPS.items():
        case = label[:2]
        nv = {"K3": 144, "E3": 128, "N1": 24, "K4": 64, "C2": 64}.get(case, 96)
        mu = 8 if case == "N1" else 16
        base = argparse.Namespace(
            **wave_options(
                case,
                24,
                nv,
                mu,
                threshold=label == "K4-critical",
                beta={"E2-high": 10.0, "E2-mid": 1.0}.get(label),
            )
        )
        for ns in (24, 12, 36):
            for damping, strength in (
                ("upwind", 0.0),
                ("upwind", 0.1),
                ("curvature", 0.1),
                ("upwind", 0.3),
                ("curvature", 0.3),
            ):
                args = argparse.Namespace(**vars(base))
                args.ns, args.damping, args.strength = ns, damping, strength
                yield f"{label}/s{ns}-{damping}{strength:g}", args, steps
        for axis, values in (
            ("nvpar", (nv * 3 // 2, nv * 2)),
            ("nmu", (mu * 2, mu * 3)),
            ("substeps", (steps * 2, steps * 4)),
        ):
            for value in values:
                args = argparse.Namespace(**vars(base))
                if axis != "substeps":
                    setattr(args, axis, value)
                yield f"{label}/{axis}{value}", args, value if axis == "substeps" else steps


def point(name, options, steps):
    return Case(name, options.case, dict(vars(options), substeps=steps), {})


def verify(data, options, steps):
    """Reject stale traces and any change to the actual timestep or model."""
    from verification.wave_run import sample_count, stable_substeps, window

    meta, times = data["meta"], data["t"]
    grid = {"ns": options.ns, "nvpar": options.nvpar, "nmu": options.nmu, "vpmax": 4.0}
    drives = (0.9, 0.97, 1.0, 1.03, 1.1) if options.threshold else (None,)
    points = meta.get("scan", [meta])
    if steps is None:
        steps = stable_substeps(times[1], options.safety, meta["linear_dt_limit"])
    if steps < 1 or len(points) != len(drives) or meta["substeps"] != steps:
        raise ValueError("Unexpected drive scan or step count")
    if options.threshold and any(meta[k] != v for k, v in points[2].items()):
        raise ValueError("Mismatched central drive")
    for item, drive in zip(points, drives, strict=True):
        model = theory.wt.model(options.case, beta=options.beta, drive=drive)
        if model.case == "N1":
            end = 2 * np.pi / (1 / np.sqrt(model.beta))
            samples = 32
            if item["amplitude"] != 8.0:
                raise ValueError("Unexpected N1 amplitude")
        else:
            start, end, rec = window(model, grid)
            samples = sample_count(model, end)
            if item["fit_start"] != start or item["t_rec"] != rec:
                raise ValueError("Unexpected wave fit window")
        if (
            not np.array_equal(times, np.linspace(0, end, samples + 1))
            or item["model"] != json.loads(json.dumps(asdict(model)))
            or item["grid"] != grid
            or item["sbp_damping"] != options.damping
            or item["disp_par"] != options.strength
            or item["parallel_closure"] != "sbp_4_2_linked"
            or item["precision"] != "fp64"
            or not np.isclose(item["dt"] * steps, times[1], rtol=1e-12, atol=0)
        ):
            raise ValueError("Trace does not match the campaign plan")


def fit_windows(name, data, results):
    """Test late-time sensitivity without changing the registered primary fit."""
    meta, t = data["meta"], data["t"]
    if "scan" in meta or results[0]["observable"] != "omega":
        return
    point = theory.wt.Model(**meta["model"])
    target = complex(results[0]["reference"], results[1]["reference"])
    for cut in (0.0, 0.125, 0.25):
        start = meta["fit_start"] + cut * (t[-1] - meta["fit_start"])
        try:
            w, _, residual = theory.fit_mode(point, t, data["signals"], start, target)
            yield name, cut, start, w.real, w.imag, residual, ""
        except ValueError as exc:
            if not cut:
                raise
            yield name, cut, start, None, None, None, str(exc)


def summarize(output):
    """Recompute every score and export one row per observable and drive."""
    rows = []
    fits = []
    windows = {}
    version = study_io.revision()
    for name, options, steps in plan():
        case = point(name, options, steps)
        data = study_io.load(output, case, version)
        verify(data, options, steps)
        label = name.split("/")[0]
        if not np.array_equal(windows.setdefault(label, data["t"]), data["t"]):
            raise ValueError(f"Inconsistent sample times in {label}")
        meta = data["meta"]
        record = study_io.score(case, data, version)
        study_io.write_json(output / f"{name}.json", record)
        results = record["results"]
        fits.extend(fit_windows(name, data, results))
        for result in results:
            inputs = result.pop("inputs")
            rows.append(
                dict(
                    run=name,
                    **meta["grid"],
                    dt=meta["dt"],
                    damping=meta["sbp_damping"],
                    strength=meta["disp_par"],
                    drive=inputs.get("a"),
                    residual=inputs.get("fit_residual"),
                    **result,
                )
            )
    # Compare each spatial point with its own undamped control. The other
    # refinements share the 24-cell upwind baseline. Preserve signed changes.
    index = {(r["run"], r["observable"], r["drive"]): r["measured"] for r in rows}
    for row in rows:
        label, tag = row["run"].split("/")
        control = f"s{row['ns']}-upwind0" if "-" in tag else "s24-upwind0.1"
        row["control"] = f"{label}/{control}"
        key = (row["control"], row["observable"], row["drive"])
        row["change"] = row["measured"] - index[key]
    with (output / "fit_windows.csv").open("w", newline="") as stream:
        fit_writer = csv.writer(stream)
        fit_writer.writerow(
            ["run", "fraction_removed", "start", "omega", "gamma", "fit_residual", "error"]
        )
        fit_writer.writerows(fits)
    with (output / "scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rerun", action="store_true", help="Replace selected traces")
    parser.add_argument("--group", choices=STEPS, help="Run just one group")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument(
        "--summarize", action="store_true", help="Rescore all traces into scores.csv"
    )
    args = parser.parse_args()
    if args.summarize:
        summarize(args.output)
        return

    import jax

    from gyaradax.core.jax_config import enable_x64

    if not 0 <= args.shard < args.count:
        parser.error("Expected 0 <= shard < count")
    enable_x64()
    device = jax.devices()[0]
    print(device, device.device_kind, flush=True)
    failed = []
    jobs = [job for job in plan() if not args.group or job[0].split("/")[0] == args.group]
    version = study_io.revision()
    selected = jobs[args.shard :: args.count]
    if not selected:
        parser.error("Empty shard")
    for name, options, steps in selected:
        case = point(name, options, steps)
        saved = (args.output / f"{name}.run.json").exists()
        action = "re-score" if saved and not args.rerun else "run"
        print(action, name, flush=True)
        try:
            study_io.execute(args.output, case, action, version=version)
            print("done", name, flush=True)
        except (
            OSError,
            BadZipFile,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            RuntimeError,
            ArithmeticError,
            np.linalg.LinAlgError,
        ):
            failed.append(name)
            traceback.print_exc()
    if failed:
        raise SystemExit(f"Failed runs: {failed}")


if __name__ == "__main__":
    main()
