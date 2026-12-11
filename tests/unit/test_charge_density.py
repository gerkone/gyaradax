import jax
import jax.numpy as jnp
import numpy as np
import pytest

from conftest import noisy_case  # type: ignore[import-not-found]

from gyaradax.operators.poisson import calculate_phi_kinetic, charge_density, precompute_phi_kinetic

GRID = dict(nvpar=16, nmu=4, ns=16, nkx=21, nky=5)


def _close(actual, desired):
    desired = np.asarray(desired)
    np.testing.assert_allclose(
        np.asarray(actual), desired, rtol=1e-14, atol=1e-14 * np.abs(desired).max()
    )


@pytest.fixture(scope="module")
def case():
    df, geometry, params, _ = noisy_case("em/nl_em_waltz_b01.yaml", GRID, dict(nlapar=False), seed=3)
    geom = dict(geometry)
    for key in ("mas", "signz", "tmp", "de", "vthrat"):
        geom[key] = jnp.asarray(getattr(params, key), dtype=jnp.float64).reshape(-1)
    weight, diag = precompute_phi_kinetic(geom)
    return df, geom, weight, diag


def test_charge_density_shape(case):
    df, geom, weight, _ = case
    rho = charge_density(geom, df)
    nsp, _, _, ns, nkx, nky = df.shape
    assert nsp == 2
    assert rho.shape == (nsp, ns, nkx, nky)
    np.testing.assert_array_equal(np.asarray(rho), np.asarray(charge_density(geom, df, weight)))


def test_species_sum_is_phi_numerator(case):
    df, geom, weight, diag = case
    phi = jax.jit(lambda d: calculate_phi_kinetic(geom, d, weight, diag))(df)
    rho_sum = jax.jit(lambda d: charge_density(geom, d, weight).sum(0) / diag)(df)
    # the fused solve sums species and velocity in a different order
    _close(rho_sum, -phi)
    _close(charge_density(geom, df, weight).sum(0) / diag, -phi)


def test_factored_weight_matches_dense(case):
    df, geom, weight, _ = case
    factored = weight[:, :1]
    np.testing.assert_array_equal(np.broadcast_to(factored, weight.shape), np.asarray(weight))
    dense = charge_density(geom, df, weight)
    _close(charge_density(geom, df, factored), dense)
    _close(jax.jit(lambda d: charge_density(geom, d, factored))(df), dense)
