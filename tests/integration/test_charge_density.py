import jax
import numpy as np
import pytest

from gyaradax.operators.poisson import calculate_phi_kinetic, precompute_phi_kinetic
from gyaradax.operators.prepare.species import species_geometry
from tests.support.cases import noisy_case

GRID = dict(nvpar=16, nmu=4, ns=16, nkx=21, nky=5)


def _close(actual, desired):
    desired = np.asarray(desired)
    np.testing.assert_allclose(
        np.asarray(actual), desired, rtol=1e-14, atol=1e-14 * np.abs(desired).max()
    )


@pytest.fixture(scope="module")
def case():
    df, geometry, params, _ = noisy_case(
        "em/nl_em_waltz_b01.yaml", GRID, dict(nlapar=False, sbp_origin="frozen"), seed=3
    )
    geom = species_geometry(geometry, params)
    weight, diag = precompute_phi_kinetic(geom)
    return df, geom, weight, diag


def test_kinetic_phi_precomputation(case):
    df, geom, weight, diag = case
    phi = calculate_phi_kinetic(geom, df)
    assert phi.shape == df.shape[-3:]
    np.testing.assert_array_equal(phi, calculate_phi_kinetic(geom, df, weight, diag))


def test_species_sum_is_phi_numerator(case):
    df, geom, weight, diag = case
    # Integrate each species independently of the fused JAX contraction.
    rho = np.sum(np.asarray(weight) * np.asarray(df), axis=(1, 2))
    assert rho.shape == (2, *df.shape[-3:])
    expected = -rho.sum(axis=0) / np.asarray(diag)
    _close(calculate_phi_kinetic(geom, df, weight, diag), expected)
    _close(jax.jit(lambda d: calculate_phi_kinetic(geom, d, weight, diag))(df), expected)


def test_factored_weight_matches_dense(case):
    df, geom, weight, diag = case
    factored = weight[:, :1]
    np.testing.assert_array_equal(np.broadcast_to(factored, weight.shape), np.asarray(weight))
    dense = calculate_phi_kinetic(geom, df, weight, diag)
    _close(calculate_phi_kinetic(geom, df, factored, diag), dense)
    _close(jax.jit(lambda d: calculate_phi_kinetic(geom, d, factored, diag))(df), dense)
