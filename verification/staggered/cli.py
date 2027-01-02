"""Evolve a mode of the staggered nodal solver or compute its reduced spectrum."""

import argparse

from gyaradax.core.jax_config import enable_x64

from . import run
from .checks import spectra


def main(argv=None):
    """Parse the options of one experiment and run it."""
    parser = argparse.ArgumentParser(prog="python -m verification.staggered", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    handlers = {}
    for name, module in (("run", run), ("linear", spectra)):
        sub = commands.add_parser(name, help=module.__doc__, description=module.__doc__)
        module.configure(sub)
        handlers[name] = module.execute, sub
    args = parser.parse_args(argv)
    execute, sub = handlers[vars(args).pop("command")]
    enable_x64()
    return execute(args, sub)
