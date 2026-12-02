"""CGYRO <-> gyaradax: deck (``input``), units of a deck (``units``) and :class:`CgyroCode` (outputs)."""

from gyaradax.interop.cgyro.code import CODE, CgyroCode
from gyaradax.interop.cgyro.input import CgyroDeck, case_from_deck, gyaradax_config, load_deck
from gyaradax.interop.cgyro.units import CgyroUnits, cgyro_units

write_input = CODE.write_input
read_input = CODE.read_input
read_output = CODE.read_output
reference = CODE.reference

__all__ = [
    "CODE",
    "CgyroCode",
    "CgyroDeck",
    "CgyroUnits",
    "case_from_deck",
    "cgyro_units",
    "gyaradax_config",
    "load_deck",
    "read_input",
    "read_output",
    "reference",
    "write_input",
]
