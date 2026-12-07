"""QL inputs from a GKW run directory (`linear_from_fds`) and the spectra harvest of one linear run."""

import dataclasses
import os
import re
from io import StringIO

import jax.numpy as jnp
import numpy as np


def _fix_fortran_floats(line):
    # "1.234-100" -> "1.234E-100" for malformed Fortran output
    return re.sub(r"(?<=\d)([+-]\d{2,3})", r"E\1", line)


def _robust_loadtxt(path):
    try:
        return np.loadtxt(path)
    except Exception:
        with open(path) as f:
            lines = [_fix_fortran_floats(line) for line in f]
        return np.loadtxt(StringIO("".join(lines)))


def _setup_params(gkw_dir, disable_per_ky_norm):
    from gyaradax.core.params import gkparams_from_input_and_geometry
    from gyaradax.io.gkw import load_geometry

    geometry = load_geometry(gkw_dir)
    params = gkparams_from_input_and_geometry(os.path.join(gkw_dir, "input.dat"), geometry)
    if disable_per_ky_norm and not params.disable_per_ky_norm:
        params = dataclasses.replace(params, disable_per_ky_norm=True)
    return geometry, params


def _harvest(geometry, df, phi, state, params=None, apar=None, bpar=None, pre=None):
    """Compute QL inputs from a linear-sim end-state.

    Handles adiabatic (5D df) and kinetic (6D df) transparently, and adds
    A_∥ / B_∥ contributions when `apar` / `bpar` are provided.

    Kinetic runs additionally return ``fluxes_kxy_sp`` of shape
    (nsp, 3, nkx, nky): per-species per-channel flux fields INCLUDING the
    EM flutter contributions, so the species-summed channels equal
    ``jnp.sum(fluxes_kxy_sp[:, c], axis=0)`` exactly. Feed it to
    ``rules.ql_flux_per_species`` for per-species QL fluxes.
    """
    from gyaradax.diagnostics.fluxes import (
        calculate_em_fluxes,
        calculate_fluxes,
        calculate_fluxes_kinetic,
    )
    from gyaradax.operators.poisson import geom_tensors
    from gyaradax.solver.driver import _ensure_species_arrays

    is_kinetic = df.ndim == 6

    if is_kinetic:
        # calculate_fluxes_kinetic needs raw geometry with per-species arrays
        geometry_sp = _ensure_species_arrays(geometry, params) if params is not None else geometry
        fluxes_sp = calculate_fluxes_kinetic(geometry_sp, df, phi, reduce=False, pre=pre)
    else:
        fluxes_sp = None
        gt = pre["geom_tensors"] if pre is not None else geom_tensors(geometry)
        pflux_kxy, eflux_kxy, vflux_kxy = calculate_fluxes(gt, df, phi, reduce=False)

    # em flutter contributions; kinetic returns a stacked (nsp, 3, nkx, nky) array
    if (apar is not None) or (bpar is not None):
        em = calculate_em_fluxes(
            geometry, df, apar, params=params, bpar=bpar, pre=pre, reduce=False
        )
        if is_kinetic:
            fluxes_sp = fluxes_sp + em
            em_pflux_kxy = jnp.sum(em[:, 0], axis=0)
            em_eflux_kxy = jnp.sum(em[:, 1], axis=0)
            em_vflux_kxy = jnp.sum(em[:, 2], axis=0)
        else:
            em_pflux_kxy, em_eflux_kxy, em_vflux_kxy = em
            pflux_kxy = pflux_kxy + em_pflux_kxy
            eflux_kxy = eflux_kxy + em_eflux_kxy
            vflux_kxy = vflux_kxy + em_vflux_kxy
    elif is_kinetic:
        em_pflux_kxy = em_eflux_kxy = em_vflux_kxy = jnp.zeros(df.shape[-2:])
    else:
        zk = jnp.zeros_like(pflux_kxy)
        em_pflux_kxy = em_eflux_kxy = em_vflux_kxy = zk

    if is_kinetic:
        # summed after the EM addition
        pflux_kxy = jnp.sum(fluxes_sp[:, 0], axis=0)
        eflux_kxy = jnp.sum(fluxes_sp[:, 1], axis=0)
        vflux_kxy = jnp.sum(fluxes_sp[:, 2], axis=0)

    # FSA |φ|²(kx, ky) using gyaradax integration weights
    ints = jnp.asarray(geometry["ints"])
    ds = float(jnp.mean(ints))
    phi2 = jnp.abs(phi) ** 2
    phi2_kxy = jnp.sum(phi2 * ints[:, None, None], axis=0)

    lg = jnp.asarray(geometry["little_g"])
    little_g = lg.T if lg.shape[0] != 3 else lg
    krho = jnp.asarray(geometry["krho"], dtype=jnp.float64)
    kxrh = jnp.asarray(geometry["kxrh"], dtype=jnp.float64)

    out = {
        "growth_rate": state.last_growth_rate,
        "phi": phi,
        "phi2": phi2,
        "phi2_kxy": phi2_kxy,
        "pflux_kxy": pflux_kxy,
        "eflux_kxy": eflux_kxy,
        "vflux_kxy": vflux_kxy,
        "em_pflux_kxy": em_pflux_kxy,
        "em_eflux_kxy": em_eflux_kxy,
        "em_vflux_kxy": em_vflux_kxy,
        "krho": krho,
        "kxrh": kxrh,
        "little_g": little_g,
        "ds": ds,
        "is_kinetic": is_kinetic,
    }
    if fluxes_sp is not None:
        out["fluxes_kxy_sp"] = fluxes_sp
    if apar is not None:
        out["apar"] = apar
    if bpar is not None:
        out["bpar"] = bpar
    return out


def linear_from_fds(gkw_dir, dump="FDS"):
    """QL inputs from a distribution dump of a GKW run, without time stepping.

    The electron model comes from ``input.dat``, the EM fields from ``nlapar`` /
    ``nlbpar``, and the growth rates from ``growth.dat``.

    Args:
        gkw_dir: GKW run directory.
        dump: Dump file to read, GKW's final state ``FDS`` by default.

    Returns:
        Dict of the QL inputs (growth rates, spectra, per-mode fluxes, geometry).
    """
    from gyaradax.operators.fields import _compute_fields
    from gyaradax.operators.precompute import stage_coefficients
    from gyaradax.io.gkw import load_gkw_k_dump

    geometry, params = _setup_params(gkw_dir, disable_per_ky_norm=True)
    n_species = 1 if params.adiabatic_electrons else int(jnp.asarray(params.mas).shape[0])

    res = tuple(int(len(geometry[k])) for k in ("intvp", "intmu", "ints", "kxrh", "krho"))
    df_raw = load_gkw_k_dump(os.path.join(gkw_dir, dump), res, n_species=n_species)
    df = jnp.asarray(df_raw, dtype=jnp.complex128)

    pre = stage_coefficients(geometry, params)
    phi, apar, bpar = _compute_fields(df, geometry, params, pre)

    # converged γ from growth.dat last row
    growth = _robust_loadtxt(os.path.join(gkw_dir, "growth.dat"))
    gamma = growth[-1, :] if growth.ndim > 1 else growth
    nky = int(len(geometry["krho"]))
    if gamma.shape[0] == nky + 1:
        gamma = gamma[1:]
    gamma = jnp.asarray(gamma)

    class _S:
        last_growth_rate = gamma

    em = params.nlapar or params.nlbpar
    out = _harvest(
        geometry,
        df,
        phi,
        _S(),
        params=params,
        apar=apar if (em and params.nlapar) else None,
        bpar=bpar if (em and params.nlbpar) else None,
        pre=pre,
    )
    out["df"] = df
    out["params"] = params
    return out
