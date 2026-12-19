from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.backends import create_ops
from gyaradax.operators.precompute import stage_coefficients
from tests.support.backends import JAX_BRACKETS, NONLINEAR_SOLVERS
from tests.support.cases import noisy_case


@pytest.mark.parametrize("backend, use_z2z, mixed_precision", JAX_BRACKETS)
def test_adiabatic_bracket_vanishes_for_zero_bessel(backend, use_z2z, mixed_precision):
    """Compare zero and unit gyroaveraging weights on the same distribution."""

    df, geometry, params, _ = noisy_case(
        "adiabatic/nonlinear/itg_high_shear.yaml",
        dict(nvpar=8, nmu=2, ns=8, nkx=11, nky=5),
        dict(non_linear=True), seed=7, backend=backend, use_z2z=use_z2z,
        mixed_precision=mixed_precision,
    )
    pre = stage_coefficients(geometry, params)
    phi = df[0, 0]

    def evaluate(j0):
        coefficients = replace(pre, species=replace(pre.species, bessel=j0))
        return create_ops(coefficients, params).nonlinear_term_iii(df, phi, geometry)

    nl_sp0 = evaluate(jnp.ones_like(pre.species.bessel))
    nl_sp1 = evaluate(jnp.zeros_like(pre.species.bessel))
    assert not jnp.allclose(nl_sp0, 0.0, atol=1e-12)
    assert jnp.allclose(nl_sp1, 0.0, atol=1e-12)


@pytest.mark.parametrize("backend, use_z2z, mixed_precision", NONLINEAR_SOLVERS)
def test_kinetic_nl_bessel_full_species_bessel_support(backend, use_z2z, mixed_precision):
    """A 5D Bessel override selects one species from a kinetic stage."""
    df, geometry, params, _ = noisy_case(
        "em/nl_em_waltz_b01.yaml",
        dict(nvpar=8, nmu=2, ns=8, nkx=11, nky=5),
        dict(nlapar=False, beta=0.0), seed=7, backend=backend, use_z2z=use_z2z,
        mixed_precision=mixed_precision,
    )
    pre = stage_coefficients(geometry, params)
    ops = create_ops(pre, params)
    phi = df[0, 0, 0]
    nl = ops.nonlinear_term_iii(df[0], phi, geometry, bessel=pre.species.bessel[0])
    assert nl.shape == df[0].shape
    batched = ops.nonlinear_term_iii(df, phi, geometry)
    np.testing.assert_allclose(nl, batched[0], rtol=1e-5 if mixed_precision else 1e-12, atol=1e-14)


@pytest.mark.parametrize("backend, use_z2z, mixed_precision", NONLINEAR_SOLVERS)
def test_apar_uses_overridden_gyroaverage(monkeypatch, backend, use_z2z, mixed_precision):
    """Both shared and per-velocity J0 overrides must also act on A_parallel."""
    from gyaradax.backends.jax import spectral

    df, geometry, params, _ = noisy_case(
        "em/nl_em_waltz_b01.yaml",
        dict(nvpar=8, nmu=2, ns=8, nkx=11, nky=5),
        dict(nlapar=True, nlbpar=False), seed=7, backend=backend, use_z2z=use_z2z,
        mixed_precision=mixed_precision,
    )
    pre = stage_coefficients(geometry, params)
    ops = create_ops(pre, params)
    apar = df[0, 0, 0]
    phi = jnp.zeros_like(apar)

    def evaluate(j0):
        return ops.nonlinear_term_iii(df, phi, geometry, apar=apar, bessel=j0)

    shared = pre.species.bessel
    expected = evaluate(shared)
    assert float(jnp.linalg.norm(expected)) > 0
    np.testing.assert_array_equal(evaluate(jnp.zeros_like(shared)), 0)
    # Force velocity chunks even for this small reference grid.
    monkeypatch.setattr(spectral, "_NL_CHUNK_BYTES", 1)
    weights = jnp.linspace(0.0, 1.0, df.shape[1]).reshape(1, -1, 1, 1, 1, 1)
    actual = evaluate(shared * weights)
    error = jnp.linalg.norm(actual - expected * weights) / jnp.linalg.norm(expected)
    assert float(error) < (1e-5 if mixed_precision else 1e-12)
