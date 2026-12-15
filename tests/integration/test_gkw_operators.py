import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.core.params import gkparams_from_input_dat
from gyaradax.diagnostics.diag import term_iii_fft_pack_roundtrip, term_iii_rhs
from gyaradax.io.gkw import load_gkw_dump, parse_input_dat, runtime_params
from gyaradax.operators.poisson import calculate_phi, calculate_phi_kinetic, geom_tensors
from gyaradax.operators.precompute import linear_precompute, stage_coefficients
from gyaradax.solver.cfl import estimate_linear_timestep, estimate_nl_timestep, estimate_timestep
from tests.support.backends import NONLINEAR_SOLVERS
from tests.support.references import reference_pair

pytestmark = pytest.mark.reference


def test_runtime_params_types_and_values(nonlin_dir):
    """verify that runtime parameters are parsed with correct types."""
    runtime = runtime_params(parse_input_dat(os.path.join(nonlin_dir, "input.dat")))

    assert isinstance(runtime["dtim"], float)
    assert isinstance(runtime["naverage"], int)
    assert isinstance(runtime["non_linear"], bool)
    assert isinstance(runtime["method"], str)


def test_term_iii_fft_roundtrip(nonlin_geom, nonlin_shape):
    """verify pseudospectral fft roundtrip preserves physical modes."""
    key = jax.random.PRNGKey(123)
    nkx, nky = nonlin_shape[3], nonlin_shape[4]
    spec_kxky = jax.random.normal(key, (nkx, nky), dtype=jnp.float64) + 1j * jax.random.normal(
        key, (nkx, nky), dtype=jnp.float64
    )

    # zero out ky=0 to avoid parity issues at the DC component for the roundtrip identity
    spec_kxky = spec_kxky.at[:, 0].set(0.0)

    # roundtrip through dealiased grids
    repacked = term_iii_fft_pack_roundtrip(spec_kxky, nonlin_geom)

    assert repacked.shape == spec_kxky.shape
    # modes should be preserved (modulo floating point error)
    # we use a slightly more relaxed tolerance for the full complex roundtrip
    np.testing.assert_allclose(np.asarray(repacked), np.asarray(spec_kxky), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("backend, use_z2z, mixed_precision", NONLINEAR_SOLVERS)
def test_term_iii_rhs_shapes(nonlin_geom, nonlin_shape, backend, use_z2z, mixed_precision):
    """verify nonlinear term iii output shape."""
    from gyaradax.core.params import GKParams

    df = jnp.zeros(nonlin_shape, dtype=jnp.complex128)
    params = GKParams(
        non_linear=True, backend=backend, use_z2z=use_z2z, mixed_precision=mixed_precision
    )
    rhs_nl = term_iii_rhs(df, nonlin_geom, params=params)
    assert rhs_nl.shape == nonlin_shape


def test_cfl_timestep_estimate(nonlin_dir, nonlin_geom, nonlin_shape):
    """verify that the cfl estimate produces reasonable timesteps.

    the estimate should be finite, positive, and comparable to the reference dt
    for a typical nonlinear state.
    """
    df, _ = load_gkw_dump(f"{nonlin_dir}/{reference_pair(nonlin_dir, 'mid')[0]}", nonlin_shape)
    params = gkparams_from_input_dat(f"{nonlin_dir}/input.dat", non_linear=True)
    pre = stage_coefficients(nonlin_geom, params)

    phi = calculate_phi(geom_tensors(nonlin_geom, params=params), df)

    dt_est = estimate_nl_timestep(phi, pre, dt_input=float(params.dt), safety_factor=0.95)

    dt_est_val = float(dt_est)
    assert np.isfinite(dt_est_val), "cfl estimate should be finite"
    assert dt_est_val > 0, "cfl estimate should be positive"
    assert dt_est_val <= float(params.dt), "cfl estimate should not exceed dt_input"
    # for a turbulent state, cfl should be within an order of magnitude of dt
    assert dt_est_val > float(params.dt) * 0.01, (
        f"cfl estimate {dt_est_val:.3e} is unreasonably small vs dt={params.dt}"
    )


def test_cfl_zero_phi_returns_dt_input(nonlin_dir, nonlin_geom, nonlin_shape):
    """with zero potential, cfl estimate should return dt_input (no constraint)."""
    params = gkparams_from_input_dat(os.path.join(nonlin_dir, "input.dat"), non_linear=True)
    pre = stage_coefficients(nonlin_geom, params)
    phi_zero = jnp.zeros(nonlin_shape[2:], dtype=jnp.complex128)

    dt_est = estimate_nl_timestep(phi_zero, pre, dt_input=float(params.dt), safety_factor=0.95)
    assert float(dt_est) == float(params.dt), "zero phi should give dt_input"


# ── Linear CFL and combined estimate tests ──────────────────────────────────


@pytest.mark.slow
def test_linear_cfl_kinetic_restricts_dt(kinetic_dir, kinetic_geom):
    """Linear CFL for kinetic electrons (vthrat~60) must be much smaller than input dt.

    With vthrat=60.6, parallel streaming speed is ~60x the ion reference.
    The linear CFL should give dt ~ sgr_dist / (vthrat * max|vpar|) ~ 0.002,
    far below the input.dat dt=0.004.
    """
    params = gkparams_from_input_dat(
        os.path.join(kinetic_dir, "input.dat"),
        non_linear=True,
        adiabatic_electrons=False,
    )
    pre = linear_precompute(kinetic_geom, params)

    dt_lin = float(estimate_linear_timestep(pre, params))

    assert np.isfinite(dt_lin), "linear CFL estimate should be finite"
    assert dt_lin > 0, "linear CFL estimate should be positive"
    # Key assertion: linear CFL must be below 0.004 (the input dt)
    assert dt_lin < 0.004, (
        f"linear CFL {dt_lin:.6f} should be below input dt=0.004 "
        f"for kinetic electrons with vthrat~60"
    )
    # Should be in the right ballpark (~0.001-0.003)
    assert dt_lin > 1e-4, f"linear CFL {dt_lin:.6e} is unreasonably small"


@pytest.mark.slow
def test_linear_cfl_adiabatic_is_loose(nonlin_dir, nonlin_geom):
    """For adiabatic ions (vthrat=1), linear CFL should not restrict dt much."""
    params = gkparams_from_input_dat(os.path.join(nonlin_dir, "input.dat"), non_linear=True)
    pre = linear_precompute(nonlin_geom, params)

    dt_lin = float(estimate_linear_timestep(pre, params))

    assert np.isfinite(dt_lin), "linear CFL estimate should be finite"
    assert dt_lin > 0, "linear CFL estimate should be positive"
    # For adiabatic (vthrat=1), linear CFL should be much larger than dt
    assert dt_lin > float(params.dt), (
        f"linear CFL {dt_lin:.6f} should not restrict adiabatic runs "
        f"where vthrat=1 and dt={params.dt}"
    )


@pytest.mark.slow
def test_combined_cfl_tighter_than_nl_alone(kinetic_dir, kinetic_geom, kinetic_shape):
    """Combined estimate must be <= nonlinear-only estimate for kinetic cases."""
    first, _ = reference_pair(kinetic_dir, "early")

    df, _ = load_gkw_dump(os.path.join(kinetic_dir, first), kinetic_shape, n_species=2)
    params = gkparams_from_input_dat(
        os.path.join(kinetic_dir, "input.dat"),
        non_linear=True,
        adiabatic_electrons=False,
    )
    pre = linear_precompute(kinetic_geom, params)
    phi = calculate_phi_kinetic(kinetic_geom, df)

    dt_input = float(params.dt)

    dt_nl = float(estimate_nl_timestep(phi, pre, dt_input, params.fac_dtim_nl))
    dt_combined = float(estimate_timestep(phi, pre, dt_input, params=params))

    assert dt_combined <= dt_nl + 1e-15, (
        f"combined CFL {dt_combined:.6e} should not exceed nonlinear-only CFL {dt_nl:.6e}"
    )
    # For kinetic, linear CFL should actually be the binding constraint
    dt_lin = float(estimate_linear_timestep(pre, params=params))
    assert dt_combined <= dt_lin + 1e-15, (
        f"combined CFL {dt_combined:.6e} should be at most linear CFL {dt_lin:.6e}"
    )
