"""Plan, run and replay a set of solver traces. Run 'python -m workflows plan rk' to start."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from verification import cases, orbit_theory
from workflows import linear, orbits, physics, waves
from workflows.linear_run import EM


def points(name, substeps=None):
    if name == "linear":
        yield from linear.plan()
    elif name == "rk":
        yield from cases.regressions()
    elif name == "wave":
        for job in waves.plan():
            yield waves.point(*job)
    else:
        for closure in orbits.CLOSURES:
            if name in orbits.CAMPAIGNS:
                for model, tag, options in orbits.CAMPAIGNS[name]():
                    yield orbits.point(model, tag, dict(options, closure=closure))
            else:
                for tag, options in orbits.plan(name, closure, substeps):
                    yield orbits.point(name, tag, options)


def select(args):
    if args.plan in orbit_theory.CASES:
        if not args.substeps or args.substeps < 1:
            raise ValueError("Individual orbit refinements require positive --substeps")
    elif args.substeps is not None:
        raise ValueError("Only individual orbit refinements accept --substeps")
    if not 0 <= args.shard < args.count:
        raise ValueError("Expected 0 <= shard < count")
    selected = {}
    for case in points(args.plan, args.substeps):
        if args.group:
            if args.plan == "linear":
                families = {"kinetic": linear.KINETIC, "em": EM}
                if case.name == "smoke" or case.scan not in families.get(args.group, (args.group,)):
                    continue
            elif case.name.partition("/")[0] != args.group:
                continue
        if case.name in selected:
            raise ValueError(f"Duplicate ID {case.name}")
        selected[case.name] = case
    names = list(dict.fromkeys(args.case or selected))
    if unknown := set(names) - selected.keys():
        raise ValueError(f"Unknown IDs for {args.plan}: {sorted(unknown)}")
    subset = [selected[k] for k in names[args.shard :: args.count]]
    if not subset:
        raise ValueError("Empty selection or shard")
    return subset


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("plan", "run", "resume", "re-score", "summary", "report")
    )
    parser.add_argument(
        "plan", choices=("rk", "wave", "linear", *orbits.CAMPAIGNS, *orbit_theory.CASES)
    )
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--case", action="append", help="Exact ID from plan, repeatable")
    parser.add_argument("--group", help="Wave group, closure, or linear scan family")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--substeps", type=int, help="RK4 steps for a single orbit refinement")
    args = parser.parse_args(argv)
    try:
        selected = select(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.action == "plan":
        print(json.dumps([asdict(c) for c in selected], indent=2))
        return
    if not args.output:
        parser.error("Provide the run directory")
    if args.action in ("run", "resume"):
        from gyaradax.core.jax_config import enable_x64

        enable_x64()
    store = (linear if args.plan == "linear" else physics).archive(args.output)
    if args.action == "report":
        if args.case or args.group or args.count != 1:
            parser.error("Reports require the complete plan")
        if args.plan == "wave":
            return waves.summarize(store)
        if args.plan in orbits.CAMPAIGNS:
            return orbits.comparison(store, orbits.CAMPAIGNS[args.plan])
        if args.plan in orbit_theory.CASES:
            return orbits.errors(store, selected)
        parser.error("Use summary for plans without a matched comparison")
    counts = Counter()
    for case in selected:
        try:
            result = store.execute(case, args.action)
            status = result["status"]
            message = result.get("reason", "")
            if status == "fail":
                message = [c for c in result["checks"] if not c["passed"]]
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
        ) as exc:
            status, message = "missing", str(exc)
        print(case.name, status, message, flush=True)
        counts[status] += 1
    print(json.dumps(dict(counts)))
    if counts["missing"] or counts["fail"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
