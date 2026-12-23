from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.backends import create_ops
from gyaradax.operators.precompute import stage_coefficients
from tests.support.backends import JAX_BRACKETS, NONLINEAR_SOLVERS
from tests.support.cases import noisy_case


@pytest.mark.parametrize("backend, mixed_precision", JAX_BRACKETS)
def test_adiabatic_bracket_vanishes_for_zero_bessel(backend, mixed_precision):
    """Compare zero and unit gyroaveraging weights on the same distribution."""

    df, geometry, params, _ = noisy_case(
        "adiabatic/nonlinear/itg_high_shear.yaml",
        dict(nvpar=8, nmu=2, ns=8, nkx=11, nky=5),
        dict(non_linear=True), seed=7, backend=backend,
        mixed_precision=mixed_precision,
    )
    pre = stage_coefficients(geometry, params)
    phi = df[0, 0]

    def evaluate(j0):
        coefficients = replace(pre, species=replace(pre.species, bessel=j0))
        return create_ops(coefficients, params).nonlinear_term_iii(df, phi)

    nl_sp0 = evaluate(jnp.ones_like(pre.species.bessel))
    nl_sp1 = evaluate(jnp.zeros_like(pre.species.bessel))
    assert not jnp.allclose(nl_sp0, 0.0, atol=1e-12)
    assert jnp.allclose(nl_sp1, 0.0, atol=1e-12)


@pytest.mark.parametrize("backend, mixed_precision", NONLINEAR_SOLVERS)
def test_kinetic_bracket_matches_single_species(backend, mixed_precision):
    """A single species agrees with its slice of a batched stage."""
    df, geometry, params, _ = noisy_case(
        "em/nl_em_waltz_b01.yaml",
        dict(nvpar=8, nmu=2, ns=8, nkx=11, nky=5),
        dict(nlapar=False, beta=0.0, sbp_origin="frozen"), seed=7, backend=backend,
        mixed_precision=mixed_precision,
    )
    pre = stage_coefficients(geometry, params)
    ops = create_ops(pre, params)
    phi = df[0, 0, 0]
    single = replace(pre, species=replace(pre.species, bessel=pre.species.bessel[0]))
    nl = create_ops(single, params).nonlinear_term_iii(df[0], phi)
    assert nl.shape == df[0].shape
    batched = ops.nonlinear_term_iii(df, phi)
    np.testing.assert_allclose(nl, batched[0], rtol=1e-5 if mixed_precision else 1e-12, atol=1e-14)


@pytest.mark.parametrize("backend, mixed_precision", NONLINEAR_SOLVERS)
def test_apar_uses_prepared_gyroaverage(backend, mixed_precision):
    """The prepared gyroaverage also acts on A_parallel."""
    df, geometry, params, _ = noisy_case(
        "em/nl_em_waltz_b01.yaml",
        dict(nvpar=8, nmu=2, ns=8, nkx=11, nky=5),
        dict(nlapar=True, nlbpar=False), seed=7, backend=backend,
        mixed_precision=mixed_precision,
    )
    pre = stage_coefficients(geometry, params)
    apar = df[0, 0, 0]
    phi = jnp.zeros_like(apar)

    def evaluate(j0):
        coeff = replace(pre, species=replace(pre.species, bessel=j0))
        return create_ops(coeff, params).nonlinear_term_iii(df, phi, apar=apar)

    shared = pre.species.bessel
    expected = evaluate(shared)
    assert float(jnp.linalg.norm(expected)) > 0
    np.testing.assert_array_equal(evaluate(jnp.zeros_like(shared)), 0)


def test_advection_bound_against_discrete_bracket_spectrum():
    """A zonal A_parallel shear couples adjacent radial sidebands at fixed ky."""
    import jax

    from gyaradax.solver.cfl import advection_bound

    df, geometry, params, _ = noisy_case(
        "em/nl_em_apar.yaml", {"nvpar": 4, "nmu": 2, "ns": 8, "nkx": 7, "nky": 2},
        backend="jax",
        mixed_precision=False,
    )
    pre = stage_coefficients(geometry, params)
    ops = create_ops(pre, params)
    zero = jnp.zeros(df.shape[-3:], dtype=df.dtype)
    center = pre.grid.ixzero
    apar = zero.at[:, center - 1, 0].set(0.5j).at[:, center + 1, 0].set(-0.5j)
    bound = advection_bound(zero, apar, None, pre)
    width = df.shape[-2]

    def column(k):
        source = jnp.zeros_like(df).at[..., k, 1].set(1)
        return ops.nonlinear_term_iii(source, zero, apar=apar)[..., 1]

    # a sine shear gives a tridiagonal radial shift with open ends
    matrices = jax.jit(jax.vmap(column, out_axes=-1))(jnp.arange(width))
    eigenvalues = np.linalg.eigvals(np.asarray(matrices))
    np.testing.assert_allclose(eigenvalues.real, 0, atol=1e-12)
    omega = np.max(abs(eigenvalues))
    np.testing.assert_allclose(omega, bound * np.cos(np.pi / (width + 1)), rtol=2e-13)
