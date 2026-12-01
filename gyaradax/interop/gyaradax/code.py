"""gyaradax itself as a :class:`~gyaradax.interop.base.Code`: YAML configs and run outputs.

Its units are the common ones, so every conversion here is the identity. :func:`read_output`
gives the integrated quantities of a run directory in the common
:class:`~gyaradax.interop.quantities.Integrated` form.
"""

from __future__ import annotations

import glob
import math
import os
import re
from dataclasses import replace
from typing import Any, Mapping

import numpy as np

from gyaradax.interop.base import Code
from gyaradax.interop.case import Case, case_from_config, config_from_case
from gyaradax.interop.quantities import Integrated
from gyaradax.interop.units import GKW, Reference


def gyaradax_unsupported(case: Any) -> list[str]:
    """What a :class:`~gyaradax.interop.case.Case` asks for that a gyaradax run cannot hold."""
    bad = []
    if case.adiabatic and case.nsp != 1:
        bad.append("adiabatic electrons with more than one kinetic species")
    if case.adiabatic:
        ion = case.species[0]
        if not math.isclose(case.te_ad, ion.temp, rel_tol=1e-12) or not math.isclose(case.ne_ad, ion.z * ion.dens, rel_tol=1e-12):
            bad.append("adiabatic electrons with T_e != T_1 or n_e != Z_1 n_1 (gyaradax reads neither tmp_e nor de_e)")
    if any(not math.isclose(s.dens, 1.0, rel_tol=1e-12) for s in case.species):
        bad.append("species density != 1 (gyaradax counts de twice in its field weights)")
    return bad


def check_gyaradax(case: Any) -> None:
    """Raise NotImplementedError listing everything :func:`gyaradax_unsupported` finds."""
    bad = gyaradax_unsupported(case)
    if bad:
        raise NotImplementedError(f"{case.name}: not supported by gyaradax: " + "; ".join(bad))


def build_gyaradax(config: Mapping[str, Any], **overrides: Any) -> tuple[Any, dict[str, Any], Any]:
    """``(params, geometry, pre)`` of a config on one device, JAX backend, fp64."""
    from omegaconf import OmegaConf

    from gyaradax.core.params import gkparams_from_config
    from gyaradax.geometry.geom import compute_geometry_from_config
    from gyaradax.operators.precompute import linear_precompute
    from gyaradax.solver.driver import _ensure_species_arrays

    cfg = OmegaConf.create(dict(config))
    kw = {"backend": "jax", "mixed_precision": False, "fused_linear": False, "linear_arith": "fp64"}
    kw.update(overrides)
    params = gkparams_from_config(cfg, **kw)
    params = replace(params, n_gpus_sp=1, n_gpus_vp=1, n_gpus_mu=1)
    geometry = _ensure_species_arrays(compute_geometry_from_config(cfg), params)
    return params, geometry, linear_precompute(geometry, params)


def _last_snapshot(run_dir: str) -> str | None:
    files = glob.glob(os.path.join(run_dir, "step_*.npz"))
    if not files:
        return None
    return max(files, key=lambda p: int(re.findall(r"step_(\d+)", p)[-1]))


def eigenvalues_from_snapshot(run_dir: str) -> np.ndarray:
    """Per-ky Rayleigh quotients <g, L g> / <g, g> of the last snapshot of a linear run.

    For a converged initial-value run each ky block of the state is the dominant
    eigenvector, so the quotient is its eigenvalue gamma + i omega with GKW's sign
    (as :mod:`gyaradax.solver.eigenvalue`). The ky = 0 entry is NaN.

    Args:
        run_dir: gyaradax run directory with ``config.yaml`` and ``step_*.npz``.

    Returns:
        Complex eigenvalues, one per ky.
    """
    import jax.numpy as jnp
    from omegaconf import OmegaConf

    from gyaradax.backends import create_ops

    cfg = OmegaConf.to_container(OmegaConf.load(os.path.join(run_dir, "config.yaml")), resolve=True)
    params, geometry, pre = build_gyaradax(cfg)
    ops = create_ops(pre, backend="jax", mixed_precision=False)
    with np.load(_last_snapshot(run_dir)) as d:
        g = jnp.asarray(d["df"])
    phi, apar, bpar = ops.compute_fields(g, geometry, params, pre)
    lg = ops.linear_rhs_from_g(g, phi, geometry, params, pre, apar=apar, bpar=bpar)
    axes = tuple(range(g.ndim - 1))
    num = np.asarray(jnp.sum(jnp.conj(g) * lg, axis=axes))
    den = np.asarray(jnp.sum(jnp.abs(g) ** 2, axis=axes))
    lam = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan + 0j)
    lam[0] = np.nan
    return lam


def read_output(run_dir: str, frequencies: bool = False) -> Integrated:
    """Time axis, growth rates and fluxes of a gyaradax run directory (GKW units).

    ``growth.npz`` gives the per-window growth rate of each ky, ``fluxes.npz`` the
    particle, heat and momentum fluxes (per species for kinetic runs, in the species'
    own density and temperature units as GKW, multiplied out here). With
    ``frequencies`` the final growth rate and frequency come from
    :func:`eigenvalues_from_snapshot` and are appended as the last time row.

    Args:
        run_dir: gyaradax run directory.
        frequencies: Also compute the final eigenvalues (needs JAX).

    Returns:
        Integrated quantities in GKW units.
    """
    from omegaconf import OmegaConf

    cfg = OmegaConf.to_container(OmegaConf.load(os.path.join(run_dir, "config.yaml")), resolve=True)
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
        de = np.array([s.dens for s in case.species])
        tmp = np.array([s.temp for s in case.species])
        mas = np.array([s.mass for s in case.species])
        out.update(particle_flux=fl[:, :, 0] * de, heat_flux=fl[:, :, 1] * de * tmp,
                   momentum_flux=fl[:, :, 2] * de * mas * np.sqrt(tmp / mas))
    if frequencies:
        lam = eigenvalues_from_snapshot(run_dir)[1:]
        out["gamma"] = np.vstack([out["gamma"], lam.real[None]]) if "gamma" in out else lam.real[None]
        out["omega"] = np.vstack([np.full((len(out["gamma"]) - 1, len(lam)), np.nan), lam.imag[None]])
        out["time"] = np.append(out["time"], out["time"][-1])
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

    def read_output(self, path: str, case: Case | None = None, frequencies: bool = False) -> Integrated:
        return read_output(path, frequencies)


CODE = GyaradaxCode()
