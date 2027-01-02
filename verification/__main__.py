"""Run verification cases on several grids and print their errors and observed orders."""

import argparse
import ast
import json
import sys
from importlib import import_module
from pathlib import Path

from verification import report
from verification.suite import CASES


def setting(text):
    """Parse one key=value argument."""
    key, sep, value = text.partition("=")
    if not key or not sep:
        raise argparse.ArgumentTypeError(f"Expected key=value, got {text}")
    try:
        return key, ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return key, value


def load_operator(path, options):
    """Construct the operator named by package.module:Class."""
    module, _, name = path.partition(":")
    return getattr(import_module(module), name)(**options)


def provenance():
    import jax

    from gyaradax.diagnostics.telemetry import _git_revision

    return {
        "revision": _git_revision(),
        "jax": jax.__version__,
        "device": jax.devices()[0].device_kind,
        "precision": "fp64",
    }


def show(cases):
    for case in cases.values():
        print(f"{case.name:<8} {case.question}")
        grid = " ".join(f"{k}={v}" for k, v in case.grid.items() if v is not None)
        axes = ", ".join("+".join(group) for group in case.refine)
        print(f"         grid {grid}, refine {axes}")


def run(args, parser, registry):
    from gyaradax.core.jax_config import enable_x64

    enable_x64()
    try:
        operator = load_operator(args.operator, dict(args.options))
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        parser.error(f"Cannot construct {args.operator}: {exc}")
    cases = [registry[name] for name in args.cases]
    if args.grids and not args.refine:
        parser.error("--grids needs --refine")
    try:
        for case in cases:
            for axes in [args.refine] if args.refine else case.refine:
                report.grids(case, axes, args.grids, dict(args.grid))
    except ValueError as exc:
        parser.error(str(exc))
    header, results = provenance(), []
    print(" ".join(f"{k}={v}" for k, v in header.items()), flush=True)
    for case in cases:
        results.append(
            report.report(
                case,
                operator,
                axes=args.refine,
                values=args.grids,
                fixed=dict(args.grid),
                physics=dict(args.set),
            )
        )
        print("\n" + report.render(results[-1]), flush=True)
        if args.out:
            text = json.dumps({**header, "results": results}, indent=2, allow_nan=False)
            args.out.write_text(text + "\n")
    return int(not all(map(report.passed, results)))


def compare(args, parser):
    base, new = (json.loads(path.read_text())["results"] for path in (args.base, args.new))
    rows = list(report.compare(base, new))
    if not rows:
        parser.error("The reports share no measurement")
    for case, grid, name, a, b, ratio in rows:
        label = " ".join(f"{k}={v}" for k, v in grid if v is not None)
        change = "roundoff" if ratio is None else f"{ratio:.3g}"
        print(f"{case:<8} {label:<34} {name:<32} {a:9.2e} {b:9.2e} {change:>9}")
    return 0


def main(
    argv=None,
    *,
    cases=CASES,
    operator="verification.operators:Collocated",
    prog="python -m verification",
):
    """Return one if an identity is broken or a case is unresolved.

    Args:
        argv: Command line arguments.
        cases: Registered cases by name.
        operator: Default of ``--operator``.
        prog: Name of the command in its help.
    """
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show the cases, their grids and refinements")
    sub = commands.add_parser("run", help="measure cases on several grids")
    sub.add_argument("cases", nargs="+", choices=cases, metavar="case")
    sub.add_argument("--refine", nargs="+", metavar="AXIS", help="axes refined together")
    sub.add_argument("--grids", nargs="+", type=int, help="values of the first refined axis")
    pairs = {"nargs": "+", "type": setting, "default": [], "metavar": "KEY=VALUE"}
    sub.add_argument("--grid", **pairs, help="replace default resolutions")
    sub.add_argument("--set", **pairs, help="replace default physics")
    sub.add_argument("--operator", default=operator, help="package.module:Class")
    sub.add_argument("--options", **pairs, help="operator arguments, such as strength=0.1")
    sub.add_argument("--out", type=Path, help="write the report as JSON")
    diff = commands.add_parser("compare", help="print the error ratios of two saved reports")
    diff.add_argument("base", type=Path)
    diff.add_argument("new", type=Path)
    args = parser.parse_args(argv)
    if args.command == "list":
        show(cases)
        return 0
    return run(args, sub, cases) if args.command == "run" else compare(args, diff)


if __name__ == "__main__":
    sys.exit(main())
