"""The interface every code implements: its input deck and its integrated outputs (:class:`Code`).

A code translates through gyaradax's units: its input deck to and from a
:class:`~gyaradax.interop.case.Case`, and its outputs to
:class:`~gyaradax.interop.quantities.Integrated` with its :class:`~gyaradax.interop.units.Reference`.
"""

from __future__ import annotations

import abc
import os
from typing import Any, ClassVar, Mapping

from gyaradax.interop.case import Case
from gyaradax.interop.quantities import Integrated
from gyaradax.interop.units import Reference


class Code(abc.ABC):
    """Decks and outputs of one code, through :class:`~gyaradax.interop.case.Case` in gyaradax units.

    Subclasses set ``name`` and ``input_file`` and implement the abstract methods. ``options``
    are a code's own deck parameters that the case does not fix (CGYRO ``rmin``, GX ``rhoc``,
    GENE ``minor_r``, GKW ``max_ranks``); every method that depends on them takes them as keywords.
    """

    name: ClassVar[str]
    input_file: ClassVar[str]

    def input_path(self, path: str) -> str:
        """The deck file of a run directory, or ``path`` itself when it is a file."""
        return os.path.join(path, self.input_file) if os.path.isdir(path) else path

    @abc.abstractmethod
    def reference(self, case: Case, **options: Any) -> Reference:
        """This code's references, in gyaradax units, for a deck of ``case`` written with ``options``."""

    def unsupported(self, case: Case, **options: Any) -> list[str]:
        """Everything in ``case`` this code's deck cannot express (empty when it can)."""
        return []

    def check_supported(self, case: Case, **options: Any) -> None:
        """Raise NotImplementedError listing every item of :meth:`unsupported`."""
        bad = self.unsupported(case, **options)
        if bad:
            raise NotImplementedError(f"{case.name}: not mapped to {self.name}: " + "; ".join(bad))

    def write_input(self, case: Case, path: str | None = None, native: Mapping[str, Any] | None = None, **options: Any) -> str:
        """This code's deck of ``case``; written to ``path`` when given.

        Args:
            case: The case.
            path: File to write; only the text is returned when None.
            native: Raw entries in the code's own names, applied last (resolution, dissipation, diagnostics).
            **options: The code's deck parameters (see the class docstring).

        Returns:
            The deck text.
        """
        self.check_supported(case, **options)
        text = self._deck_text(case, native, **options)
        if path is not None:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        return text

    @abc.abstractmethod
    def _deck_text(self, case: Case, native: Mapping[str, Any] | None, **options: Any) -> str:
        """Deck text of a supported case."""

    @abc.abstractmethod
    def read_input(self, path: str, name: str | None = None) -> Case:
        """:class:`Case` of a deck (file or run directory); raises on anything the case cannot hold."""

    @abc.abstractmethod
    def read_output(self, path: str, case: Case | None = None) -> Integrated:
        """Time traces of a run (directory, or the output file for GX), in this code's units."""
