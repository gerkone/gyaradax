"""CGYRO <-> gyaradax: deck (``input``) and :class:`CgyroCode` (outputs)."""

from gyaradax.interop.cgyro.code import CODE

write_input = CODE.write_input
read_input = CODE.read_input
read_output = CODE.read_output
reference = CODE.reference

__all__ = ["CODE", "read_input", "read_output", "reference", "write_input"]
