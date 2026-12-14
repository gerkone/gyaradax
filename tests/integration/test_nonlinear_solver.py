import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.backends import create_ops
from gyaradax.core.params import GKParams
from gyaradax.diagnostics.fluxes import calculate_fluxes_kinetic
from gyaradax.io.gkw import load_gkw_dump
from gyaradax.operators.poisson import calculate_phi_kinetic
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.rk4 import default_state, gksolve
from tests.support.backends import CUDA_BRACKETS, NONLINEAR_SOLVERS
from tests.support.cases import rel_l2
from tests.support.references import reference_dumps

pytestmark = pytest.mark.reference


@jax.jit
def _step_jitted(prev_df, geom, params, state, pre):
    return gksolve(prev_df, geom, params, state, n_steps=1, pre=pre)


@pytest.mark.slow
@pytest.mark.parametrize("backend, use_z2z, mixed_precision", NONLINEAR_SOLVERS)
def test_nonlinear_scaling(backend, use_z2z, mixed_precision, nonlin_geom, nonlin_shape):
    """verify quadratic scaling of the nonlinear term iii."""

    key = jax.random.PRNGKey(42)
    df_rand = jax.random.normal(key, nonlin_shape, dtype=jnp.float64) + 0j

    params_nl = GKParams(
        dt=0.01, non_linear=True, backend=backend, use_z2z=use_z2z, mixed_precision=mixed_precision
    )
    params_lin = GKParams(
        dt=0.01, non_linear=False, backend=backend, use_z2z=use_z2z, mixed_precision=mixed_precision
    )
    state = default_state(nky=len(nonlin_geom["krho"]))

    pre_nl = linear_precompute(nonlin_geom, params_nl)
    pre_lin = linear_precompute(nonlin_geom, params_lin)

    def get_nl_part(amp):
        df = amp * df_rand
        next_nl, _, _ = _step_jitted(df, nonlin_geom, params_nl, state, pre_nl)
        next_lin, _, _ = _step_jitted(df, nonlin_geom, params_lin, state, pre_lin)
        return next_nl - next_lin

    diff1 = get_nl_part(1e-5)
    diff2 = get_nl_part(2e-5)
    ratio = np.linalg.norm(diff2) / np.linalg.norm(diff1)
    assert 3.9 <= ratio <= 4.1


@pytest.mark.parametrize("backend, use_z2z, mixed_precision", CUDA_BRACKETS)
def test_cuda_bracket_padded_size(
    backend, use_z2z, mixed_precision, nonlin_geom, nonlin_shape, monkeypatch
):
    """any kx FFT size from the alias-free minimum up gives the native bracket; one below aliases"""
    params = GKParams(dt=0.01, non_linear=True, backend=backend, use_z2z=use_z2z, mixed_precision=mixed_precision)
    pre = linear_precompute(nonlin_geom, params)
    ops = create_ops(pre, params)
    nkx, ixzero = nonlin_shape[3], int(pre.grid.ixzero)
    m_min = max(2 * (nkx - 1 - ixzero) + ixzero, 2 * ixzero + (nkx - 1 - ixzero)) + 1
    k1, k2 = jax.random.split(jax.random.PRNGKey(0))
    df = jax.random.normal(k1, nonlin_shape) + 1j * jax.random.normal(k2, nonlin_shape)
    # the ky = 0 column of a real field is Hermitian in kx
    df = df.at[..., 0].set(0.5 * (df[..., 0] + jnp.conj(df[..., ::-1, 0])))
    phi = df[0, 0]

    def bracket(size):
        monkeypatch.setenv("GYARADAX_BRACKET_MRAD", size)
        return np.asarray(ops.nonlinear_term_iii(df, phi, nonlin_geom))

    ref = bracket("native")
    tol = 1e-5 if mixed_precision else 1e-12
    for size in ("auto", str(m_min), str(pre.spectral.mrad + 6)):
        assert rel_l2(bracket(size), ref) < tol
    with pytest.raises(ValueError, match="aliases"):
        bracket(str(m_min - 1))


def test_single_species_kinetic_fields_and_fluxes(nonlin_dir, nonlin_geom, nonlin_shape):
    """Check kinetic fields and fluxes on a single-species dump.

    When adiabatic_electrons=False but nspecies=1 (single ion species without
    adiabatic electron contribution), the kinetic and adiabatic phi solvers
    produce DIFFERENT results — this is physically correct because they solve
    different equations. This test validates that the kinetic path is self-consistent
    when called with single-species data (correct shapes, finite output).
    """
    df_1sp, _ = load_gkw_dump(
        os.path.join(nonlin_dir, reference_dumps(nonlin_dir)[0]), nonlin_shape
    )

    # Kinetic path with single species: add species axis
    df_kinetic = df_1sp[None, ...]  # (1, nvpar, nmu, ns, nkx, nky)

    # Build single-species "kinetic" geometry (species arrays have shape (1,))
    sp_geom = dict(nonlin_geom)
    for k in ("mas", "tmp", "de", "signz", "vthrat", "rlt", "rln"):
        val = jnp.asarray(sp_geom[k], dtype=jnp.float64)
        if val.ndim == 0:
            sp_geom[k] = val.reshape(1)
        elif val.shape[0] > 1:
            sp_geom[k] = val[0:1]

    phi_kin = calculate_phi_kinetic(sp_geom, df_kinetic)
    ns, nkx, nky = nonlin_shape[2:]
    assert phi_kin.shape == (ns, nkx, nky), f"Shape mismatch: {phi_kin.shape}"
    assert jnp.all(jnp.isfinite(phi_kin)), "Kinetic phi contains non-finite values"

    # Fluxes should also be finite and have correct shapes
    fl = calculate_fluxes_kinetic(sp_geom, df_kinetic, phi_kin)
    assert fl.shape == (1, 3), f"Flux shape mismatch: {fl.shape}"
    assert jnp.all(jnp.isfinite(fl)), "Kinetic fluxes contain non-finite values"
