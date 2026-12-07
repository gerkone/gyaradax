"""GENE as a :class:`~gyaradax.interop.base.Code`: ``parameters`` decks (L_ref = R_ref) and run outputs."""

from __future__ import annotations

import os
from typing import Any, Mapping

import numpy as np

from gyaradax.interop.base import Code
from gyaradax.interop.case import Case
from gyaradax.interop.gene import input as ginput
from gyaradax.interop.quantities import Integrated
from gyaradax.interop.units import Reference


class GeneCode(Code):
    """GENE: ``parameters`` decks (L_ref = R_ref) and outputs.

    Deck option: ``minor_r`` (a / R_ref, ``2 eps`` by default; only ``rhostar``-type outputs depend on it).
    """

    name = "gene"
    input_file = "parameters"

    def reference(self, case: Case, minor_r: float | None = None) -> Reference:
        return ginput.reference(case)

    def unsupported(self, case: Case, minor_r: float | None = None) -> list[str]:
        return ginput.unsupported(case, minor_r)

    def _deck_text(self, case: Case, native: Mapping[str, Any] | None, minor_r: float | None = None) -> str:
        return ginput.deck_text(case, native, minor_r)

    def read_input(self, path: str, name: str | None = None) -> Case:
        """:class:`Case` of a GENE ``parameters`` file (or run directory) with ``major_R = 1``."""
        return ginput.read_parameters(self.input_path(path), name)

    def read_output(self, path: str, case: Case | None = None) -> Integrated:
        """Time axis, growth rate, frequency and fluxes of a GENE run directory (native units).

        ``omega.dat`` gives the final (ky, gamma, omega) of a linear run; ``nrg.dat`` the
        time axis and per species the es + em particle, heat and parallel momentum fluxes
        in the reference gyrobohm units of doc/gene.tex (``Gamma_gb = c_ref n_ref rho*^2``).
        """
        run_dir = path
        case = case if case is not None else self.read_input(os.path.join(run_dir, "parameters"))
        ref = self.reference(case)
        out: dict[str, Any] = {}
        nrg = os.path.join(run_dir, "nrg.dat")
        if os.path.exists(nrg):
            rows = [ln.split() for ln in open(nrg, encoding="utf-8") if ln.strip()]
            nsp = case.nsp
            step = nsp + 1
            t = np.array([float(rows[i][0]) for i in range(0, len(rows) - nsp, step)])
            vals = np.array([[[float(x) for x in rows[i + 1 + s]] for s in range(nsp)] for i in range(0, len(rows) - nsp, step)])
            out.update(time=t, particle_flux=vals[:, :, 4] + vals[:, :, 5], heat_flux=vals[:, :, 6] + vals[:, :, 7],
                       momentum_flux=vals[:, :, 8] + vals[:, :, 9])  # fmt: skip
        om = os.path.join(run_dir, "omega.dat")
        if os.path.exists(om) and os.path.getsize(om) > 0:
            a = np.loadtxt(om, ndmin=2)
            out.update(ky=a[:, 0], gamma=a[None, :, 1], omega=a[None, :, 2])
        names = tuple("electron" if s.z < 0 else f"ion{i + 1}" for i, s in enumerate(case.species))
        return Integrated(code="gene", reference=ref, species=names, meta={"run_dir": os.path.abspath(run_dir)}, **out)


CODE = GeneCode()
