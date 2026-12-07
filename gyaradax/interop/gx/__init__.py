"""GX <-> gyaradax: deck (``input``) and :class:`GxCode` (outputs)."""

from gyaradax.interop.gx.code import CODE
from gyaradax.interop.gx.input import reference

write_input = CODE.write_input
read_input = CODE.read_input
read_output = CODE.read_output

__all__ = ["CODE", "read_input", "read_output", "reference", "write_input"]
