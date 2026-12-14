"""Matched grid, timestep and damping comparisons for collisionless orbit verification."""

import argparse
import csv
from pathlib import Path

from verification import orbit_theory, study_io
from verification.decision import Case

CLOSURES = ("native", "sbp_4_2_linked")


def suite():
    """Matched, undamped production runs. The step counts are per saved interval."""
    steps = dict(
        P1=96, P2=16, P3=16, P4=32, D1=16, D2=128, D3=24, M1=64, M2=80, M3=48, M4=128, T1=112
    )
    for case in orbit_theory.CASES:
        opts = dict(ns=64, substeps=steps[case])
        if case in ("D1", "D2"):
            opts.update(nvpar=32, nmu=16)
        if case.startswith("M"):
            opts.update(nvpar=128)
        if case in ("M3", "T1"):
            opts.update(ns=128, nvpar=256)
        if case == "M3":
            opts.update(variant="M3d")
        yield case, case, opts
        if case == "P2":
            reverse = dict(opts, direction=-1, shear=-1, field_sign=-1, iy=2, blocks=4)
            yield case, "P2_reverse", reverse
        if case == "P4":
            yield case, "P4_slow", dict(opts, branch="slow", direction=-1, substeps=192)
        if case == "D2":
            yield case, "D2_fine", dict(opts, nvpar=64, nmu=32)
        if case == "M1":
            for profile in ("temperature", "polynomial", "shell"):
                yield case, f"M1_{profile}", dict(opts, profile=profile)
        if case == "M2":
            yield case, "M2_long", dict(opts, bounces=100)
        if case == "M4":
            for n in (64, 96, 160):
                yield case, f"M4_box{n}", dict(opts, nvpar=n, vpmax=2.5 * n / 128)
        if case == "T1":
            yield case, "T1_miller", dict(opts, geometry="miller")


def separatrix():
    """Stationary, moving, fixed-width and refinement controls near the separatrix."""
    for variant in ("M3a", "M3d"):
        for n in (64, 128):
            yield (
                "M3",
                f"{variant}_s{n}",
                dict(variant=variant, ns=n, nvpar=2 * n, vpmax=2.5, substeps=48),
            )
    for pitch in (0.8, 0.9, 0.95, 1.05, 1.1, 1.2):
        yield (
            "M3",
            f"M3b_pitch{pitch}",
            dict(variant="M3b", pitch=pitch, ns=384, nvpar=1024, vpmax=1.5, substeps=128),
        )
    for pitch in (0.95, 1.05):
        for factor in (2, 4, 8):
            yield (
                "M3",
                f"M3c_pitch{pitch}_v{256 * factor}",
                dict(
                    variant="M3c",
                    pitch=pitch,
                    ns=96 * factor,
                    nvpar=256 * factor,
                    vpmax=1.5,
                    substeps=256,
                ),
            )


CAMPAIGNS = {"suite": suite, "separatrix": separatrix}


def point(model, name, options):
    return Case(f"{options['closure']}/{name}", model, options, {})


def plan(case, closure, substeps):
    """Keep the physical sample times and timestep fixed within each spatial comparison."""
    base = {"closure": closure, "ns": 32, "substeps": substeps}
    yield "base", base
    for ns in (64, 128):
        yield f"s{ns}", dict(base, ns=ns)
    for factor in (2, 4):
        yield f"time{factor}", dict(base, substeps=substeps * factor)
    if case == "M4":
        # At fixed dv=5/64 the initial packet fits even in the smallest domain.
        for n in (32, 48, 80):
            yield f"box{n}", dict(base, nvpar=n, vpmax=2.5 * n / 64)
    if case in ("D1", "D2", "D3", "M1", "M2", "M3", "M4", "T1"):
        for n in (128, 256):
            yield f"v{n}", dict(base, nvpar=n)
    if case in ("D1", "D2", "P1", "D3"):
        for n in (16, 32):
            yield f"mu{n}", dict(base, nmu=n)
    if case.startswith("P") or case in ("D3", "M1", "M2", "M3", "M4", "T1"):
        for damping in ("curvature", "upwind") if closure == "sbp_4_2_linked" else ("curvature",):
            yield f"{damping}0.1", dict(base, damping=damping, strength=0.1)


def execute(root, closure, points):
    version = study_io.revision()
    (root / closure).mkdir(exist_ok=True, parents=True)
    with (root / closure / "errors.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "point",
                "ns",
                "nvpar",
                "nmu",
                "vpmax",
                "dt",
                "observable",
                "reference",
                "measured",
                "absolute_error",
            ]
        )
        for case, name, options in points:
            job = point(case, name, dict(options, closure=closure))
            record = study_io.execute(root, job, version=version)
            m, rows = record["meta"], record["results"]
            for row in rows:
                writer.writerow(
                    [
                        name,
                        *(m[k] for k in ("ns", "nvpar", "nmu", "vpmax", "dt")),
                        *(
                            row[k]
                            for k in ("observable", "reference", "measured", "absolute_error")
                        ),
                    ]
                )
            stream.flush()
            print(root / job.name, record["status"], flush=True)


def comparison(root, campaign):
    """Compare like-for-like measurements from two complete suite runs."""
    version = study_io.revision()
    overview = [
        "# Collisionless orbit verification",
        "",
        "Peak distribution errors use the initial sampled L² norm. "
        "Both closures use the same timestep and zero volume damping. "
        "Grid sizes are parallel cells per block × parallel velocities × magnetic moments.",
        "",
        "| Run | Grid | Timestep | Native error | SBP error |",
        "|---|---|---:|---:|---:|",
    ]
    shells = []
    details = []
    warnings = []
    for case, name, options in campaign():
        results = []
        inputs = []
        for closure in CLOSURES:
            job = point(case, name, dict(options, closure=closure))
            data = study_io.execute(root, job, "re-score", version=version)
            m = data["meta"].copy()
            m.pop("device", None)
            if (
                m.pop("parallel_closure") != closure
                or m["case"] != case
                or m["disp_par"] != 0
                or any(m[k] != v for k, v in options.items())
            ):
                raise ValueError(f"{name} has unexpected inputs for {closure}")
            inputs.append(m)
            rows = {r["observable"]: r for r in data["results"]}
            results.append(rows)
            if "phi_max" in rows:
                signals = ("phi_max", "electron_max", "ion_sum_max")
                leakage = max(rows[k]["measured"] for k in signals)
                if leakage >= 1e-10:
                    warnings.append(
                        f"- **{name} ({closure})** exceeded the passive cancellation "
                        f"regression bound of 1e-10. Peak leakage was {leakage:.4g}. "
                        "Full-run orbit fits are unreliable."
                    )
        native, sbp = results
        if inputs[0] != inputs[1] or native.keys() != sbp.keys():
            raise ValueError(f"Unmatched runs for {name}")
        m = inputs[0]
        grid = " × ".join(str(m[k]) for k in ("ns", "nvpar", "nmu"))
        overview.append(
            f"| [{name}](#{name.lower().replace('.', '')}) | {grid} | {m['dt']:.6g} "
            f"| {native['max_relative_l2']['measured']:.5g} "
            f"| {sbp['max_relative_l2']['measured']:.5g} |"
        )
        details.extend(
            [
                "",
                f"## {name}",
                "",
                f"[Native data](native/{name}.json) · [SBP data](sbp_4_2_linked/{name}.json)",
                "",
                "| Observable | Reference | Native | SBP |",
                "|---|---:|---:|---:|",
            ]
        )
        if "midplane_support_intervals" in m:
            intervals = m["midplane_support_intervals"]
            if "separatrix_leakage" in native:
                shells.append(
                    f"| {name} | {intervals:.3f} "
                    f"| {native['separatrix_leakage']['measured']:.5g} "
                    f"| {sbp['separatrix_leakage']['measured']:.5g} "
                    f"| {native['final_leakage']['measured']:.5g} "
                    f"| {sbp['final_leakage']['measured']:.5g} |"
                )
            else:
                details.insert(
                    -2, f"Positive midplane support spans {intervals:.3f} velocity intervals."
                )
                details.insert(-2, "")
        for key in native:
            ref = native[key]["reference"]
            if ref != sbp[key]["reference"]:
                raise ValueError(f"Unmatched references for {name} {key}")
            values = []
            for rows in results:
                period = key in ("bounce_period", "transit_period")
                if period and not rows["return_peak_resolved"]["measured"]:
                    values.append("unresolved")
                else:
                    values.append(f"{rows[key]['measured']:.8g}")
            details.append(f"| `{key}` | {ref:.8g} | {values[0]} | {values[1]} |")
    if shells:
        overview.extend(
            [
                "",
                "## One-sided M3 packets",
                "",
                "Intervals count the positive midplane velocity support. Leakage is the "
                "wrong-side squared amplitude divided by the initial total squared amplitude.",
                "",
                "| Run | Intervals | Native peak | SBP peak | Native final | SBP final |",
                "|---|---:|---:|---:|---:|---:|",
                *shells,
            ]
        )
    if warnings:
        overview[2:2] = ["## Passive cancellation warnings", "", *warnings, "", "## Errors", ""]
    path = root / "comparison.md"
    path.write_text("\n".join(overview + details) + "\n")
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=(*orbit_theory.CASES, *CAMPAIGNS, "report"))
    parser.add_argument("--campaign", choices=CAMPAIGNS, help="Saved campaign for report")
    parser.add_argument("output", type=Path)
    parser.add_argument("--substeps", type=int, help="RK4 steps per interval for single-case scans")
    parser.add_argument("--closure", choices=CLOSURES)
    args = parser.parse_args()
    if args.case == "report":
        if args.closure or args.substeps is not None:
            parser.error("The report compares both closures using saved suite data")
        name = args.campaign or "suite"
        comparison(args.output / name, CAMPAIGNS[name])
        return
    if args.campaign:
        parser.error("--campaign is only used with report")
    from gyaradax.core.jax_config import enable_x64

    enable_x64()
    root = args.output / args.case
    if args.case in CAMPAIGNS:
        campaign = CAMPAIGNS[args.case]
        if args.substeps is not None:
            parser.error("The matched suite specifies a timestep for each experiment")
        for closure in [args.closure] if args.closure else CLOSURES:
            execute(root, closure, campaign())
        if not args.closure:
            comparison(root, campaign)
    else:
        if args.substeps is None or args.substeps < 1:
            parser.error("Single-case scans require positive --substeps")
        closure = args.closure or "sbp_4_2_linked"
        points = plan(args.case, closure, args.substeps)
        execute(root, closure, ((args.case, n, o) for n, o in points))


if __name__ == "__main__":
    main()
