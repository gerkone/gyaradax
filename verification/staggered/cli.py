"""Evolve the staggered nodal solver or check it against independent predictions."""

import argparse
import math
from pathlib import Path

from gyaradax.core.jax_config import enable_x64

from . import run
from .checks import driver, spectra
from .checks.parallel import driver as parallel


def main(argv=None):
    """Parse common solver options and dispatch one experiment."""
    parser = argparse.ArgumentParser(prog="python -m verification.staggered", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    handlers = {}
    for name, module in (
        ("run", run),
        ("linear", spectra),
        ("nodal", driver),
        ("parallel", parallel),
    ):
        sub = commands.add_parser(name, help=module.__doc__, description=module.__doc__)
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument(
            "--closure",
            type=float,
            default=1.0 if module is parallel else 0.0,
            help="velocity damping strength",
        )
        sub.add_argument("--spatial", type=float, default=0.0, help="spatial damping strength")
        if module is parallel:
            sub.add_argument(
                "--ns", type=int, action="append", help="cells per turn, repeat for refinement"
            )
        module.configure(sub)
        handlers[name] = module.execute, sub
    args = parser.parse_args(argv)
    name = vars(args).pop("command")
    execute, sub = handlers[name]
    if not all(0 <= x < math.inf for x in (args.closure, args.spatial)):
        sub.error("damping strengths must be finite and nonnegative")
    if name == "parallel":
        args.ns = args.ns or [12]
        for parity in (0, 1):
            sizes = [n for n in args.ns if n % 2 == parity]
            if sizes != sorted(set(sizes)) or min(args.ns) < 8:
                sub.error("increase --ns within each parity, starting at eight or more")
    if name in ("nodal", "parallel"):
        args.out.mkdir(exist_ok=True, parents=True)
    enable_x64()
    return execute(args, sub)
