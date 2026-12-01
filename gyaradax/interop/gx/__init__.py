"""GX <-> gyaradax: deck (``input``) and :class:`GxCode` (outputs)."""

from gyaradax.interop.gx.code import CODE, GxCode, run_stem
from gyaradax.interop.gx.input import dumps, input_rhoc, reference

write_input = CODE.write_input
read_input = CODE.read_input
read_output = CODE.read_output

__all__ = ["CODE", "GxCode", "dumps", "input_rhoc", "read_input", "read_output", "reference", "run_stem", "write_input"]
