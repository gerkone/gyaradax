import os

import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.diagnostics.fluxes import calculate_fluxes, get_integrals
from gyaradax.io.gkw import load_gkw_dump
from gyaradax.operators.poisson import calculate_phi, geom_tensors
from tests.support.references import reference_pair

pytestmark = pytest.mark.reference


def test_flux_integral_shapes(nonlin_geom, nonlin_shape):
    geom = nonlin_geom
    geom["adiabatic"] = jnp.array(1.0, dtype=jnp.float64)

    df = jnp.zeros(nonlin_shape, dtype=jnp.complex128)
    phi, (pflux, eflux, vflux) = get_integrals(df, geom)

    ns, nkx, nky = nonlin_shape[2:]
    assert phi.shape == (ns, nkx, nky)
    assert phi.dtype == jnp.complex128
    assert jnp.all(jnp.isfinite(phi))
    assert pflux.shape == ()
    assert eflux.shape == ()
    assert vflux.shape == ()


def test_kinetic_geom_tensors_per_species(kinetic_geom):
    """per-species bessel and gamma must differ between ions and electrons."""
    geom = kinetic_geom
    n_species = len(geom["mas"])
    assert n_species == 2

    bessel_list, gamma_list = [], []
    for isp in range(n_species):
        sp_geom = dict(geom)
        for k in ("mas", "tmp", "de", "signz", "vthrat", "rlt", "rln"):
            sp_geom[k] = geom[k][isp : isp + 1]
        gt = geom_tensors(sp_geom)
        bessel_list.append(gt.bessel)
        gamma_list.append(gt.gamma)

    assert not jnp.allclose(bessel_list[0], bessel_list[1], atol=1e-6)

    elec_dev = float(jnp.max(jnp.abs(gamma_list[1] - 1.0)))
    ion_dev = float(jnp.max(jnp.abs(gamma_list[0] - 1.0)))
    assert elec_dev < ion_dev


def test_kinetic_k_dump_loading(kinetic_dir, kinetic_shape):
    first, _ = reference_pair(kinetic_dir, "early")

    df, info = load_gkw_dump(os.path.join(kinetic_dir, first), kinetic_shape, n_species=2)

    nvpar, nmu, ns, nkx, nky = kinetic_shape
    assert df.shape == (2, nvpar, nmu, ns, nkx, nky)
    assert df.dtype == jnp.complex128
    for isp in range(2):
        assert float(jnp.linalg.norm(df[isp])) > 0
    assert info["time"] > 0


def test_kinetic_flux_shapes_per_species(kinetic_geom, kinetic_shape):
    n_species = len(kinetic_geom["mas"])
    ns, nkx, nky = kinetic_shape[2:]

    for isp in range(n_species):
        sp_geom = dict(kinetic_geom)
        for k in ("mas", "tmp", "de", "signz", "vthrat", "rlt", "rln"):
            sp_geom[k] = kinetic_geom[k][isp : isp + 1]

        df_sp = jnp.zeros(kinetic_shape, dtype=jnp.complex128)
        phi_sp, (pflux_sp, eflux_sp, vflux_sp) = get_integrals(df_sp, sp_geom)

        assert phi_sp.shape == (ns, nkx, nky)
        assert pflux_sp.shape == ()


def test_kinetic_flux_species_differ(kinetic_dir, kinetic_geom, kinetic_shape):
    """ion and electron fluxes must differ given the same phi."""
    first, _ = reference_pair(kinetic_dir, "early")

    df_full, _ = load_gkw_dump(os.path.join(kinetic_dir, first), kinetic_shape, n_species=2)

    sp0_geom = dict(kinetic_geom)
    for k in ("mas", "tmp", "de", "signz", "vthrat", "rlt", "rln"):
        sp0_geom[k] = kinetic_geom[k][0:1]
    phi_shared = calculate_phi(geom_tensors(sp0_geom), df_full[0])

    efluxes = []
    for isp in range(2):
        sp_geom = dict(kinetic_geom)
        for k in ("mas", "tmp", "de", "signz", "vthrat", "rlt", "rln"):
            sp_geom[k] = kinetic_geom[k][isp : isp + 1]
        gt = geom_tensors(sp_geom)
        _, eflux, _ = calculate_fluxes(gt, df_full[isp], phi_shared)
        efluxes.append(float(eflux))

    assert not np.isclose(efluxes[0], efluxes[1], rtol=1e-3)
