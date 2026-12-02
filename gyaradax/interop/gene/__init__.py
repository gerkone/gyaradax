"""GENE <-> gyaradax: deck (``input``) and :class:`GeneCode` (outputs)."""

from gyaradax.interop.gene.code import CODE, GeneCode
from gyaradax.interop.gene.input import GEOMETRY, MILLER, read_parameters, reference

write_input = CODE.write_input
read_input = CODE.read_input
read_output = CODE.read_output

__all__ = ["CODE", "GEOMETRY", "GeneCode", "MILLER", "read_input", "read_output", "read_parameters", "reference", "write_input"]
