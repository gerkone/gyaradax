"""GKW as a :class:`~gyaradax.interop.base.Code`: ``input.dat`` decks and run outputs.

gyaradax uses GKW's normalisation, names and mode box, so the units are the identity.
"""

from __future__ import annotations

import os
from typing import Any, Mapping

import numpy as np

from gyaradax.interop.base import Code
from gyaradax.interop.case import Case
from gyaradax.interop.gkw import input as kinput
from gyaradax.interop.quantities import Integrated
from gyaradax.interop.units import GKW, Reference


def _load(path: str) -> np.ndarray:
    return np.loadtxt(path, ndmin=2)


class GkwCode(Code):
    """GKW: ``input.dat`` decks (mode box) and outputs.

    Deck option: ``max_ranks`` (upper bound on the MPI decomposition, 32 by default).
    """

    name = "gkw"
    input_file = "input.dat"

    def reference(self, case: Case | None = None, max_ranks: int = 32) -> Reference:
        return GKW

    def unsupported(self, case: Case, max_ranks: int = 32) -> list[str]:
        return kinput.unsupported(case, max_ranks)

    def _deck_text(self, case: Case, native: Mapping[str, Any] | None, max_ranks: int = 32) -> str:
        return kinput.deck_text(case, native, max_ranks)

    def read_input(self, path: str, name: str | None = None) -> Case:
        return kinput.read_input(self.input_path(path), name)

    def read_output(self, path: str, case: Case | None = None) -> Integrated:
        """Time axis, growth rates, frequencies and fluxes of a GKW run directory.

        ``growth.dat`` and ``frequencies.dat`` hold one column per binormal mode (the
        ky = 0 column of a mode box is dropped); ``fluxes.dat`` holds (particle, heat,
        momentum) per species in each species' own density and temperature units, which
        are multiplied out here so that the fluxes are in reference units. The
        ``fluxes_em.dat`` and ``fluxes_bpar.dat`` parts are added when present.
        """
        run_dir = path
        case = case if case is not None else self.read_input(os.path.join(run_dir, "input.dat"))
        t = _load(os.path.join(run_dir, "time.dat"))[:, 0]
        out: dict[str, Any] = {"time": t, "ky": case.ky}
        for key, fname in (("gamma", "growth.dat"), ("omega", "frequencies.dat")):
            p = os.path.join(run_dir, fname)
            if os.path.exists(p):
                a = _load(p)[: len(t)]
                out[key] = a[:, 1:] if a.shape[1] == case.nky else a
        p = os.path.join(run_dir, "fluxes.dat")
        if os.path.exists(p):
            flux = _load(p)[: len(t)].copy()
            for extra in ("fluxes_em.dat", "fluxes_bpar.dat"):
                pe = os.path.join(run_dir, extra)
                if os.path.exists(pe):
                    flux = flux + _load(pe)[: len(t)]
            nsp = case.nsp
            flux = flux[:, : 3 * nsp].reshape(len(flux), nsp, 3)
            de = np.array([s.dens for s in case.species])
            tmp = np.array([s.temp for s in case.species])
            mas = np.array([s.mass for s in case.species])
            out["particle_flux"] = flux[:, :, 0] * de
            out["heat_flux"] = flux[:, :, 1] * de * tmp
            out["momentum_flux"] = flux[:, :, 2] * de * mas * np.sqrt(tmp / mas)
        names = tuple("electron" if s.z < 0 else f"ion{i + 1}" for i, s in enumerate(case.species))
        return Integrated(code="gkw", reference=GKW, units="gkw", species=names, meta={"run_dir": os.path.abspath(run_dir)}, **out)


CODE = GkwCode()
