"""Cross-code translation of inputs, units and integrated outputs through gyaradax's units.

:class:`~gyaradax.interop.case.Case` is the code-neutral description of a flux-tube run in
gyaradax (GKW) units. Each code is a :class:`~gyaradax.interop.base.Code`, registered by name:
``get("gene").write_input(case, "run/parameters")``. Integrated outputs come back as
:class:`~gyaradax.interop.quantities.Integrated`, whose ``to_gkw()`` converts them with the code's
:class:`~gyaradax.interop.units.Reference`.
"""

import importlib

from gyaradax.interop.case import Case, Species, Surface, case_from_config, config_from_case, surface
from gyaradax.interop.quantities import Integrated
from gyaradax.interop.units import GKW, Reference, convert

CODES = ("gyaradax", "gkw", "gene", "cgyro", "gx")
# module of each code package that defines its CODE instance
CODE_MODULE = "code"


def codes() -> tuple[str, ...]:
    """Names of the registered codes."""
    return CODES


def get(name: str):
    """The :class:`~gyaradax.interop.base.Code` registered as ``name`` (one of :func:`codes`)."""
    if name not in CODES:
        raise KeyError(f"unknown code {name!r}; registered: {', '.join(CODES)}")
    return importlib.import_module(f"gyaradax.interop.{name}.{CODE_MODULE}").CODE


__all__ = [
    "CODES",
    "GKW",
    "Case",
    "Integrated",
    "Reference",
    "Species",
    "Surface",
    "case_from_config",
    "codes",
    "config_from_case",
    "convert",
    "get",
    "surface",
]
