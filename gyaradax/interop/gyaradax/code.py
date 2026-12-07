"""gyaradax itself as a :class:`~gyaradax.interop.base.Code`: YAML configs and run outputs.

Its units are the common ones, so every conversion here is the identity. :func:`read_output`
gives the integrated quantities of a run directory in the common
:class:`~gyaradax.interop.quantities.Integrated` form.
"""

from __future__ import annotations

import os
from typing import Any, Mapping

import numpy as np

from gyaradax.interop.base import Code
from gyaradax.interop.case import KINETIC_DENSITY_LIMIT, Case, case_from_config, config_from_case
from gyaradax.interop.quantities import Integrated, reference_fluxes
from gyaradax.interop.units import GKW, Reference


def gyaradax_unsupported(case: Case) -> list[str]:
    """What a :class:`~gyaradax.interop.case.Case` asks for that a gyaradax run cannot hold."""
    bad = []
    if case.adiabatic and case.nsp != 1:
        bad.append("adiabatic electrons with more than one kinetic species")
    if any(s.dens != 1.0 for s in case.species):
        bad.append(KINETIC_DENSITY_LIMIT)
    if case.model == "slab":
        bad.append("geometry slab (gyaradax YAML requires a registered analytic geometry)")
    if case.kxmax and (case.nkx < 3 or (case.nky > 1 and case.shat != 0.0 and case.eps != 0.0)):
        bad.append("explicit kxmax needs a radial box and no shear-derived spacing")
    return bad


def read_output(run_dir: str, case: Case | None = None) -> Integrated:
    """Read the gyaradax growth and flux traces in GKW reference units."""
    from omegaconf import OmegaConf

    if case is None:
        cfg = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
        case = case_from_config(cfg)
    out: dict[str, Any] = {"ky": case.ky}
    gp = os.path.join(run_dir, "growth.npz")
    if os.path.exists(gp):
        with np.load(gp) as d:
            out.update(time=np.asarray(d["time"], dtype=float), gamma=np.asarray(d["growth"], dtype=float)[:, 1:])
    fp = os.path.join(run_dir, "fluxes.npz")
    if os.path.exists(fp):
        with np.load(fp) as d:
            fl = np.asarray(d["fluxes"], dtype=float)
            if "time" not in out:
                out["time"] = np.asarray(d["time"], dtype=float)
        fl = fl[:, None, :] if fl.ndim == 2 else fl
        out.update(reference_fluxes(fl, case.species))
    names = tuple("electron" if s.z < 0 else f"ion{i + 1}" for i, s in enumerate(case.species))
    return Integrated(code="gyaradax", reference=GKW, units="gkw", species=names,
                      meta={"run_dir": os.path.abspath(run_dir)}, **out)


class GyaradaxCode(Code):
    """gyaradax: ``config.yaml`` decks and run directories (identity conversions)."""

    name = "gyaradax"
    input_file = "config.yaml"

    def reference(self, case: Case | None = None) -> Reference:
        return GKW

    def unsupported(self, case: Case) -> list[str]:
        return gyaradax_unsupported(case)

    def _deck_text(self, case: Case, native: Mapping[str, Any] | None) -> str:
        from omegaconf import OmegaConf

        cfg = config_from_case(case)
        for sec, kv in (native or {}).items():
            cfg.setdefault(sec, {}).update(kv)
        return OmegaConf.to_yaml(OmegaConf.create(cfg))

    def read_input(self, path: str, name: str | None = None) -> Case:
        from omegaconf import OmegaConf

        return case_from_config(OmegaConf.to_container(OmegaConf.load(self.input_path(path)), resolve=True), name)

    def read_output(self, path: str, case: Case | None = None) -> Integrated:
        return read_output(path, case)


CODE = GyaradaxCode()
