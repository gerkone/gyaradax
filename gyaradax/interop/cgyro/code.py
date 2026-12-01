"""CGYRO as a :class:`~gyaradax.interop.base.Code`: ``input.cgyro`` decks (Miller) and run outputs."""

from __future__ import annotations

import os
from typing import Any, Mapping

import numpy as np

from gyaradax.interop.base import Code
from gyaradax.interop.case import Case
from gyaradax.interop.cgyro import input as cinput
from gyaradax.interop.cgyro.input import load_deck
from gyaradax.interop.quantities import Integrated
from gyaradax.interop.units import Reference


class CgyroCode(Code):
    """CGYRO: ``input.cgyro`` decks (Miller) and outputs.

    Deck option: ``rmin`` (r / a, 0.5 by default; ``RMAJ = rmin / eps``).
    """

    name = "cgyro"
    input_file = "input.cgyro"

    def reference(self, case: Case, rmin: float = 0.5) -> Reference:
        return cinput.reference(case, rmin)

    def unsupported(self, case: Case, rmin: float = 0.5) -> list[str]:
        return cinput.unsupported(case, rmin)

    def _deck_text(self, case: Case, native: Mapping[str, Any] | None, rmin: float = 0.5) -> str:
        return cinput.deck_text(case, rmin, native)

    def read_input(self, path: str, name: str | None = None) -> Case:
        """:class:`Case` of a CGYRO run directory (``input.cgyro.gen`` or ``input.cgyro``)."""
        run_dir = path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))
        return cinput.case_from_deck(load_deck(run_dir), name=name)

    def read_output(self, path: str, case: Case | None = None) -> Integrated:
        """Time axis, growth rates, frequencies and fluxes of a CGYRO run directory (native units).

        ``out.cgyro.time`` gives the time of each print, ``out.cgyro.freq`` (omega, gamma) per
        toroidal mode, ``bin.cgyro.ky_flux`` the gyrobohm fluxes (species, moment, field, n, t)
        in fp32 (fp64 with HIPREC_FLAG), summed over fields and n. Linear runs print fluxes
        normalised by the potential instead (cgyro_flux.F90), so they are not converted here.
        """
        run_dir = path
        dk = load_deck(run_dir)
        case = case if case is not None else self.read_input(run_dir)
        ref = self.reference(case, dk["RMIN"])
        t = np.loadtxt(os.path.join(run_dir, "out.cgyro.time"), ndmin=2)[:, 0]
        n_tor = dk.as_int("N_TOROIDAL")
        out: dict[str, Any] = {"time": t}
        fp = os.path.join(run_dir, "out.cgyro.freq")
        if os.path.exists(fp):
            a = np.loadtxt(fp, ndmin=2)[: len(t)]
            out.update(omega=a[:, 0::2][:, :n_tor], gamma=a[:, 1::2][:, :n_tor])
            ky1 = dk["KY"]
            out["ky"] = ky1 * (np.arange(n_tor) if n_tor > 1 else np.ones(1))
            if n_tor > 1:
                out.update(ky=out["ky"][1:], omega=out["omega"][:, 1:], gamma=out["gamma"][:, 1:])
        fl = os.path.join(run_dir, "bin.cgyro.ky_flux")
        if os.path.exists(fl) and dk.nonlinear:
            nsp, nfield = len(dk.species), dk.as_int("N_FIELD")
            dtype = np.float64 if dk.as_int("HIPREC_FLAG") == 1 else np.float32
            raw = np.fromfile(fl, dtype=dtype)
            per = nsp * 3 * nfield * n_tor
            nt = raw.size // per
            flux = raw[: nt * per].reshape((nsp, 3, nfield, n_tor, nt), order="F").sum(axis=(2, 3))
            out.update(particle_flux=flux[:, 0].T[: len(t)], heat_flux=flux[:, 1].T[: len(t)], momentum_flux=flux[:, 2].T[: len(t)])
        names = tuple("electron" if s.z < 0 else f"ion{i + 1}" for i, s in enumerate(dk.species))
        return Integrated(code="cgyro", reference=ref, species=names, meta={"run_dir": os.path.abspath(run_dir)}, **out)


CODE = CgyroCode()
