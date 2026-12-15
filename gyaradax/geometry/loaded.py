"""Loaded/reference GKW geometry model.

This module contains the file-backed geometry construction used by
``gyaradax.io.gkw.load_geometry``.  It intentionally reads GKW reference/output
files directly and does not route through analytic ``compute_geometry``.
"""

from __future__ import annotations

import os
from typing import Any

import jax.numpy as jnp
import numpy as np

from gyaradax.geometry.topology import (
    _build_mode_connectivity,
    _build_parallel_shift_maps,
    _build_pos_par_grid_classes,
    connection_flip,
)
from gyaradax.io.gkw import (
    as_int,
    grid_axis,
    load_geom_dat_file,
    load_gkw_table,
    species_arrays,
    species_blocks,
)


def _add_loaded_species_metadata(geometry: dict[str, Any], input_data: dict[str, Any]) -> None:
    """Populate loaded/reference species arrays, preserving file-backed defaults."""
    count = as_int(input_data.get("gridsize", {}).get("number_of_species"), 1)
    arrays = species_arrays(species_blocks(input_data, limit=count))
    geometry.update({key: jnp.asarray(value, dtype=jnp.float64) for key, value in arrays.items()})


def geometry_from_gkw_files(directory, input_data):
    """Build the geometry from a parsed namelist and the GKW output tables."""
    geom = load_geom_dat_file(os.path.join(directory, "geom.dat"))

    geometry: dict[str, Any] = {}

    if "kthnorm" in geom:
        geometry["kthnorm"] = jnp.array(
            float(np.asarray(geom["kthnorm"]).reshape(-1)[0]), dtype=jnp.float64
        )
    if "shat" in geom:
        geometry["shat"] = jnp.array(
            float(np.asarray(geom["shat"]).reshape(-1)[0]), dtype=jnp.float64
        )
    if "q" in geom:
        geometry["q"] = jnp.array(float(np.asarray(geom["q"]).reshape(-1)[0]), dtype=jnp.float64)
    if "eps" in geom:
        geometry["eps"] = jnp.array(
            float(np.asarray(geom["eps"]).reshape(-1)[0]), dtype=jnp.float64
        )

    kxrh = grid_axis(os.path.join(directory, "kxrh"))
    geometry["kxrh"] = jnp.array(kxrh, dtype=jnp.float64)

    krho = grid_axis(os.path.join(directory, "krho"))
    kthnorm = float(np.asarray(geom["kthnorm"]).reshape(-1)[0]) if "kthnorm" in geom else 1.0
    geometry["krho"] = jnp.array(krho / kthnorm, dtype=jnp.float64)

    # parseval correction: 1 for ky=0, 2 for ky>0 (one-sided spectrum)
    krho_vals = jnp.asarray(geometry["krho"], dtype=jnp.float64)
    geometry["parseval"] = jnp.where(jnp.abs(krho_vals) < 1e-10, 1.0, 2.0)

    intvp = grid_axis(os.path.join(directory, "intvp.dat"))
    geometry["intvp"] = jnp.array(intvp, dtype=jnp.float64)

    vpgr = grid_axis(os.path.join(directory, "vpgr.dat"))
    geometry["vpgr"] = jnp.array(vpgr, dtype=jnp.float64)
    geometry["vpgr_rms"] = jnp.array(float(np.sqrt(np.mean(vpgr**2))), dtype=jnp.float64)
    geometry["dvp"] = float(np.mean(np.diff(vpgr))) if len(vpgr) > 1 else 1.0

    if os.path.exists(os.path.join(directory, "intmu.dat")):
        intmu = grid_axis(os.path.join(directory, "intmu.dat"))
        geometry["intmu"] = jnp.array(intmu, dtype=jnp.float64)

    if os.path.exists(os.path.join(directory, "vperp.dat")):
        vperp = grid_axis(os.path.join(directory, "vperp.dat"))
        geometry["mugr"] = jnp.array(vperp**2 / 2.0, dtype=jnp.float64)
        geometry["mugr_rms"] = jnp.array(
            float(np.sqrt(np.mean((vperp**2 / 2.0) ** 2))),
            dtype=jnp.float64,
        )

    sgrid = grid_axis(os.path.join(directory, "sgrid"))
    ints = np.concatenate([np.array([0.0]), np.diff(sgrid)])
    ints[0] = ints[1]
    geometry["ints"] = jnp.array(ints, dtype=jnp.float64)
    geometry["sgrid"] = jnp.array(sgrid, dtype=jnp.float64)
    geometry["sgr_dist"] = float(np.abs(sgrid[1] - sgrid[0])) if len(sgrid) > 1 else 1.0

    geometry["Rref"] = jnp.array(jnp.abs(geom["Rref"]), dtype=jnp.float64)
    _add_loaded_species_metadata(geometry, input_data)
    geometry["d2X"] = jnp.array(1.0, dtype=jnp.float64)
    geom_nml = input_data.get("geom", {})
    sign_b = float(geom_nml.get("signb", 1.0))
    sign_j = float(geom_nml.get("signj", 1.0))
    geometry["signB"] = jnp.array(sign_b, dtype=jnp.float64)

    geometry["bn"] = jnp.array(geom["bn"], dtype=jnp.float64)
    geometry["ffun"] = jnp.array(geom["F"], dtype=jnp.float64)
    if "G" in geom:
        geometry["gfun"] = jnp.array(geom["G"], dtype=jnp.float64)
    geometry["bt_frac"] = jnp.array(geom["Bt_frac"], dtype=jnp.float64)
    geometry["rfun"] = jnp.array(geom["R"], dtype=jnp.float64)
    geometry["little_g"] = jnp.array(
        np.stack([geom["g_zeta_zeta"], geom["g_eps_zeta"], geom["g_eps_eps"]], -1),
        dtype=jnp.float64,
    )

    if "D_eps" in geom:
        geometry["dfun"] = jnp.array(
            np.stack([geom["D_eps"], geom["D_zeta"], geom["D_s"]], -1),
            dtype=jnp.float64,
        )
    if "H_eps" in geom:
        geometry["hfun"] = jnp.array(
            np.stack([geom["H_eps"], geom["H_zeta"], geom["H_s"]], -1),
            dtype=jnp.float64,
        )
    if "I_eps" in geom:
        geometry["ifun"] = jnp.array(
            np.stack([geom["I_eps"], geom["I_zeta"], geom["I_s"]], -1),
            dtype=jnp.float64,
        )

    if "E_eps_zeta" in geom:
        geometry["efun"] = jnp.array(-geom["E_eps_zeta"], dtype=jnp.float64)

    # spectral connectivity metadata for open-parallel boundary stencils
    mode_label_path = os.path.join(directory, "mode_label")
    if os.path.exists(mode_label_path):
        mode_label = np.atleast_1d(load_gkw_table(mode_label_path).squeeze())
        flip = connection_flip(
            geom_nml.get("q", 1.0),
            geom_nml.get("shat", 1.0),
            geom_nml.get("eps", 1.0),
            sign_b,
            sign_j,
        )
        mode_label_kxky, ixplus, ixminus, ixzero, iyzero, iyzero_bc = _build_mode_connectivity(
            mode_label, kxrh, np.asarray(geometry["krho"]), flip=flip
        )
        pos_classes = _build_pos_par_grid_classes(ixplus, ixminus, len(sgrid))
        s_shift, kx_shift, valid_shift = _build_parallel_shift_maps(
            ixplus, ixminus, iyzero_bc, len(sgrid), max_shift=4
        )

        geometry["mode_label"] = jnp.array(mode_label_kxky, dtype=jnp.int32)
        geometry["ixplus"] = jnp.array(ixplus, dtype=jnp.int32)
        geometry["ixminus"] = jnp.array(ixminus, dtype=jnp.int32)
        geometry["ixzero"] = jnp.array(ixzero, dtype=jnp.int32)
        geometry["iyzero"] = jnp.array(iyzero, dtype=jnp.int32)
        geometry["pos_par_grid_class"] = jnp.array(pos_classes, dtype=jnp.int8)
        geometry["s_shift"] = jnp.array(s_shift, dtype=jnp.int32)
        geometry["kx_shift"] = jnp.array(kx_shift, dtype=jnp.int32)
        geometry["valid_shift"] = jnp.array(valid_shift, dtype=jnp.bool_)

    geometry["kxmax"] = jnp.array(float(np.max(np.abs(kxrh))), dtype=jnp.float64)
    geometry["kymax"] = jnp.array(
        float(np.max(np.abs(np.asarray(geometry["krho"])))), dtype=jnp.float64
    )

    return geometry
