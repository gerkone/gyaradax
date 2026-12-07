"""GKW <-> gyaradax: deck (``input``) and :class:`GkwCode` (outputs)."""

from gyaradax.interop.gkw.code import CODE

write_input = CODE.write_input
read_input = CODE.read_input
read_output = CODE.read_output

__all__ = ["CODE", "read_input", "read_output", "write_input"]
