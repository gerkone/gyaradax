"""Plan, run and replay the registered orbit and wave RK4 regressions."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from zipfile import BadZipFile

from verification import campaign, orbit_scan, study_io
from verification.decision import cases

CASES = {case.name: case for case in cases()}


def selection(study):
    if study == "rk":
        return CASES
    if study == "wave":
        points = (campaign.point(*job) for job in campaign.plan())
    else:
        points = (
            orbit_scan.point(model, name, dict(options, closure=closure))
            for closure in orbit_scan.CLOSURES
            for model, name, options in orbit_scan.CAMPAIGNS[study]()
        )
    return {point.name: point for point in points}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run", "re-score", "summary"))
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--study", choices=("rk", "wave", *orbit_scan.CAMPAIGNS), default="rk")
    parser.add_argument("--case", action="append", help="Repeat to select more IDs")
    args = parser.parse_args(argv)
    points = selection(args.study)
    unknown = set(args.case or ()) - points.keys()
    if unknown:
        parser.error(f"Unknown IDs for {args.study}: {sorted(unknown)}")
    selected = [points[name] for name in dict.fromkeys(args.case or points)]
    if args.action == "plan":
        print(json.dumps([asdict(case) for case in selected], indent=2))
        return
    if args.output is None:
        parser.error("Provide the study directory")
    if args.action == "run":
        from gyaradax.core.jax_config import enable_x64

        enable_x64()
    root = args.output / args.study if args.study in orbit_scan.CAMPAIGNS else args.output
    version = study_io.revision()
    counts = Counter()
    for case in selected:
        try:
            result = study_io.execute(root, case, args.action, version=version)
            message = result.get("reason", "")
            if result["status"] == "fail":
                message = str([c for c in result["checks"] if not c["passed"]])
            status = result["status"]
        except (
            OSError,
            BadZipFile,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            RuntimeError,
            ArithmeticError,
        ) as exc:
            status, message = "missing", str(exc)
        print(case.name, status, message, flush=True)
        counts[status] += 1
    print(json.dumps(dict(counts)))
    if counts["missing"] or counts["fail"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
