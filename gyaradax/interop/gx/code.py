"""GX as a :class:`~gyaradax.interop.base.Code`: TOML decks (L_ref = a, ``R_geo = Rmaj``) and ``.out.nc`` outputs."""

from __future__ import annotations

import glob
import os
from typing import Any

import numpy as np

from gyaradax.interop.base import Code
from gyaradax.interop.case import Case
from gyaradax.interop.gx import input as xinput
from gyaradax.interop.quantities import Integrated


class GxCode(Code):
    """GX: TOML decks (L_ref = a, ``R_geo = Rmaj``) and ``.out.nc`` outputs.

    Deck option: ``rhoc`` (r / a, 0.5 by default; ``Rmaj = rhoc / eps``).
    """

    name = "gx"
    input_file = "*.in"

    def input_path(self, path: str) -> str:
        if not os.path.isdir(path):
            return path
        inputs = glob.glob(os.path.join(path, self.input_file))
        if len(inputs) != 1:
            raise ValueError(f"{path}: expected one .in file, found {len(inputs)}; pass a file path")
        return inputs[0]

    reference = staticmethod(xinput.reference)
    unsupported = staticmethod(xinput.unsupported)
    _deck_text = staticmethod(xinput.deck_text)

    def read_input(self, path: str, name: str | None = None) -> Case:
        """:class:`Case` of a GX input (``.in`` file, or a run directory with one) with ``R_geo = Rmaj``."""
        return xinput.read_input(self.input_path(path), name)

    def read_output(self, path: str, case: Case | None = None, rhoc: float | None = None) -> Integrated:
        """Time axis, growth rates, frequencies and fluxes of a GX run (``.out.nc`` file or run directory), native units.

        ``omega_kxkyt[t, ky, kx, (omega, gamma)]`` gives the growth rates of the kx = 0 column
        (ky = 0 dropped); ``ParticleFlux_st`` and ``HeatFlux_st`` the fluxes per species, in
        n_ref (T_ref) vt_ref (rho_ref / a)^2 units (diagnostic_classes.cu multiplies by n_s T_s).
        Needs ``netCDF4``.
        """
        import netCDF4

        if os.path.isdir(path):
            path = self.input_path(path).removesuffix(".in") + ".out.nc"
        inp = path.replace(".out.nc", ".in")
        if case is None:
            case = xinput.read_input(inp)
        if rhoc is None:
            rhoc = xinput.input_rhoc(inp)
        with netCDF4.Dataset(path) as d:
            g, diag = d.groups["Grids"], d.groups["Diagnostics"]
            t = np.asarray(g["time"][:], dtype=float)
            ky = np.asarray(g["ky"][:], dtype=float)
            out: dict[str, Any] = {"time": t}
            if "omega_kxkyt" in diag.variables:
                om = np.asarray(diag["omega_kxkyt"][:], dtype=float)
                out.update(ky=ky[1:], omega=om[:, 1:, 0, 0], gamma=om[:, 1:, 0, 1])
            for key, var in (("particle_flux", "ParticleFlux_st"), ("heat_flux", "HeatFlux_st")):
                if var in diag.variables:
                    out[key] = np.asarray(diag[var][:], dtype=float)
        names = tuple("electron" if s.z < 0 else f"ion{i + 1}" for i, s in enumerate(case.species))
        return Integrated(code="gx", reference=self.reference(case, rhoc), species=names, meta={"file": os.path.abspath(path)}, **out)


CODE = GxCode()
