"""gyaradax as a code of the translation layer: configs and run outputs."""

from gyaradax.interop.gyaradax.code import CODE, read_output

write_input = CODE.write_input
read_input = CODE.read_input

__all__ = ["CODE", "read_input", "read_output", "write_input"]
