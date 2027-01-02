import os

import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.diagnostics.fluxes import calculate_fluxes_kinetic, get_integrals
from gyaradax.io.gkw import load_gkw_dump
from gyaradax.operators.poisson import calculate_phi, geom_tensors
from tests.support.references import reference_pair

pytestmark = pytest.mark.reference


def test_flux_integral_shapes(nonlin_run):
    geom = nonlin_run.geometry

    df = jnp.zeros(nonlin_run.shape, dtype=jnp.complex128)
    phi, (pflux, eflux, vflux) = get_integrals(df, geom)

    ns, nkx, nky = nonlin_run.shape[2:]
    assert phi.shape == (ns, nkx, nky)
    assert phi.dtype == jnp.complex128
    assert jnp.all(jnp.isfinite(phi))
    assert pflux.shape == ()
    assert eflux.shape == ()
    assert vflux.shape == ()


def test_kinetic_geom_tensors_per_species(kinetic_run):
    """per-species bessel and gamma must differ between ions and electrons."""
    geom = kinetic_run.geometry
    n_species = len(geom["mas"])
    assert n_species == 2

    ion, electron = [
        geom_tensors(
            {
                **geom,
                **{key: geom[key][i : i + 1] for key in ("mas", "tmp", "de", "signz", "vthrat")},
            }
        )
        for i in range(n_species)
    ]
    assert not jnp.allclose(ion.bessel, electron.bessel, atol=1e-6)
    def max_polarization(gt):
        return jnp.max(gt.polarization * gt.tmp / (gt.signz**2 * gt.de))

    assert max_polarization(electron) < max_polarization(ion)


def test_kinetic_k_dump_loading(kinetic_dir, kinetic_run):
    first, _ = reference_pair(kinetic_dir, "early")

    df, info = load_gkw_dump(os.path.join(kinetic_dir, first), kinetic_run.shape, n_species=2)

    nvpar, nmu, ns, nkx, nky = kinetic_run.shape
    assert df.shape == (2, nvpar, nmu, ns, nkx, nky)
    assert df.dtype == jnp.complex128
    for isp in range(2):
        assert float(jnp.linalg.norm(df[isp])) > 0
    assert info["time"] > 0


def test_kinetic_flux_shapes_per_species(kinetic_run):
    n_species = len(kinetic_run.geometry["mas"])
    ns, nkx, nky = kinetic_run.shape[2:]

    df = jnp.zeros((n_species, *kinetic_run.shape), dtype=jnp.complex128)
    phi, fluxes = get_integrals(df, kinetic_run.geometry)
    assert phi.shape == (ns, nkx, nky)
    assert fluxes.shape == (n_species, 3)
    np.testing.assert_array_equal(fluxes, 0.0)


def test_kinetic_flux_species_differ(kinetic_dir, kinetic_run):
    """ion and electron fluxes must differ given the same phi."""
    first, _ = reference_pair(kinetic_dir, "early")

    df_full, _ = load_gkw_dump(os.path.join(kinetic_dir, first), kinetic_run.shape, n_species=2)

    phi_shared = calculate_phi(geom_tensors(kinetic_run.geometry), df_full[0])
    efluxes = calculate_fluxes_kinetic(kinetic_run.geometry, df_full, phi_shared)[:, 1]
    assert not np.isclose(efluxes[0], efluxes[1], rtol=1e-3)
