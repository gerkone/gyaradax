"""GKW <-> gyaradax: deck (``input``) and :class:`GkwCode` (outputs)."""

from gyaradax.interop.gkw.code import CODE, GkwCode
from gyaradax.interop.gkw.input import decomposition, n_ranks, namelist

write_input = CODE.write_input
read_input = CODE.read_input
read_output = CODE.read_output
reference = CODE.reference

__all__ = ["CODE", "GkwCode", "decomposition", "n_ranks", "namelist", "read_input", "read_output", "reference", "write_input"]
