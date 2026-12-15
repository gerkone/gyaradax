import os
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.io.gkw import dump_scalar, load_gkw_dump
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.rk4 import default_state, gksolve
from tests.support.backends import CUDA_BRACKETS, NONLINEAR_SOLVERS
from tests.support.cases import rel_l2
from tests.support.references import PHASES, reference_pair

pytestmark = [pytest.mark.reference, pytest.mark.slow]


@pytest.mark.parametrize("backend, use_z2z, mixed_precision", NONLINEAR_SOLVERS)
@pytest.mark.parametrize("phase", PHASES)
def test_iteration_parity(backend, use_z2z, mixed_precision, nonlin_dir, nonlin_run, phase):
    """verify trajectory parity against GKW reference dumps."""

    start_name, end_name = reference_pair(nonlin_dir, phase)
    start_df, _ = load_gkw_dump(f"{nonlin_dir}/{start_name}", nonlin_run.shape)
    end_df_ref, _ = load_gkw_dump(f"{nonlin_dir}/{end_name}", nonlin_run.shape)

    params = replace(
        nonlin_run.params, backend=backend, use_z2z=use_z2z, mixed_precision=mixed_precision
    )
    t_start = dump_scalar(f"{nonlin_dir}/{start_name}.dat", "TIME")
    steps = int(round((dump_scalar(f"{nonlin_dir}/{end_name}.dat", "TIME") - t_start) / params.dt))
    nky = len(nonlin_run.geometry["krho"])
    state = replace(default_state(nky), time=jnp.array(t_start, dtype=jnp.float64))

    pre = linear_precompute(nonlin_run.geometry, params)
    pred_df, _, _ = gksolve(start_df, nonlin_run.geometry, params, state, n_steps=steps, pre=pre)

    # Sample the first, central and last finite-ky chains through kx = 0.
    labels = np.asarray(nonlin_run.geometry["mode_label"])
    ixzero = int(nonlin_run.geometry["ixzero"])
    assert int(nonlin_run.geometry["iyzero"]) == 0 and nky >= 4
    selected = np.zeros(nky, dtype=bool)
    selected[[1, nky // 2, nky - 1]] = True
    mask = selected & (labels == labels[ixzero])
    assert np.isfinite(np.asarray(pred_df)).all()
    assert rel_l2(np.asarray(pred_df)[..., mask], np.asarray(end_df_ref)[..., mask]) <= 1.0e-3


@pytest.mark.parametrize("backend, use_z2z, mixed_precision", CUDA_BRACKETS)
def test_kinetic_adaptive_dt_consistency(
    backend, use_z2z, mixed_precision, kinetic_dir, kinetic_run
):
    """Test kinetic simulation with adaptive_dt=True (CFL control) for CUDA vs JAX consistency.

    Validates that CUDA backend correctly handles adaptive timestep with kinetic
    electrons (non-uniform species params) and produces numerically consistent
    results with JAX backend.

    Runs 10 steps with adaptive_dt=True and compares final df between backends.
    """

    n_species = 2
    start_name, _ = reference_pair(kinetic_dir, "mid")
    params = kinetic_run.params
    dt = dump_scalar(os.path.join(kinetic_dir, f"{start_name}.dat"), "DTIM")
    params_jax = replace(params, dt=dt, adaptive_dt=True, backend="jax")
    params_cuda = replace(
        params_jax, backend=backend, use_z2z=use_z2z, mixed_precision=mixed_precision
    )

    # Load initial condition
    start_df, _ = load_gkw_dump(
        os.path.join(kinetic_dir, start_name), kinetic_run.shape, n_species=n_species
    )

    nky = len(kinetic_run.geometry["krho"])
    state = default_state(nky)

    pre_jax = linear_precompute(kinetic_run.geometry, params_jax)
    pre_cuda = linear_precompute(kinetic_run.geometry, params_cuda)

    # Run 10 steps with adaptive CFL - JAX reference
    jax_df, _, jax_state = gksolve(
        start_df, kinetic_run.geometry, params_jax, state, n_steps=10, pre=pre_jax
    )

    # Run 10 steps with adaptive CFL - CUDA backend
    cuda_df, _, cuda_state = gksolve(
        start_df, kinetic_run.geometry, params_cuda, state, n_steps=10, pre=pre_cuda
    )

    # Validate: both backends should produce finite results
    assert jnp.all(jnp.isfinite(jax_df)), "JAX backend produced non-finite values"
    assert jnp.all(jnp.isfinite(cuda_df)), "CUDA backend produced non-finite values"

    # Validate: states should be consistent
    assert jnp.isclose(jax_state.time, cuda_state.time, rtol=1e-10), (
        f"Time mismatch: JAX={jax_state.time}, CUDA={cuda_state.time}"
    )
    assert jax_state.step == cuda_state.step == 10, (
        f"Step mismatch: JAX={jax_state.step}, CUDA={cuda_state.step}"
    )

    # Validate: numerical consistency between backends
    # Tolerance is relaxed for adaptive_dt (different CFL estimates may accumulate)
    for isp in range(n_species):
        sp_name = "ion" if isp == 0 else "electron"
        err = rel_l2(np.asarray(jax_df[isp]), np.asarray(cuda_df[isp]))
        # Relaxed tolerance for adaptive_dt (different timestep sequences)
        assert err <= 5.0e-2, f"{sp_name} JAX vs CUDA consistency error {err:.4e} > 5e-2"


@pytest.mark.parametrize("backend, use_z2z, mixed_precision", NONLINEAR_SOLVERS)
@pytest.mark.parametrize("phase", PHASES)
def test_kinetic_iteration_parity(
    backend, use_z2z, mixed_precision, kinetic_dir, kinetic_run, phase
):
    """Verify multi-species kinetic trajectory parity against GKW reference dumps.

    Loads the kinetic distribution at the start dump of a pair, computes the exact
    number of small timesteps from the time difference and actual dtim, then
    advances that many steps and compares with the end dump.

    NOTE: Assumes constant dtim between dumps. GKW uses CFL-adaptive timestep,
    so this test is only valid for cases where dtim is stable. Cases with
    varying dtim will need CFL adaptation in the solver.

    Tests both JAX and CUDA backends with multi-step gksolve() to validate
    kinetic electron support in both backends.
    """

    n_species = 2
    start_name, end_name = reference_pair(kinetic_dir, phase)
    start_df, _ = load_gkw_dump(
        os.path.join(kinetic_dir, start_name), kinetic_run.shape, n_species=n_species
    )
    end_df_ref, _ = load_gkw_dump(
        os.path.join(kinetic_dir, end_name), kinetic_run.shape, n_species=n_species
    )

    params = kinetic_run.params
    dt = dump_scalar(os.path.join(kinetic_dir, f"{start_name}.dat"), "DTIM")
    params = replace(
        params, dt=dt, backend=backend, use_z2z=use_z2z, mixed_precision=mixed_precision
    )

    # Compute exact step count from time difference and actual dtim
    t_start = dump_scalar(os.path.join(kinetic_dir, f"{start_name}.dat"), "TIME")
    t_end = dump_scalar(os.path.join(kinetic_dir, f"{end_name}.dat"), "TIME")
    steps = int(round((t_end - t_start) / params.dt))

    nky = len(kinetic_run.geometry["krho"])
    state = replace(default_state(nky), time=jnp.array(t_start, dtype=jnp.float64))

    pre = linear_precompute(kinetic_run.geometry, params)

    # Both backends use multi-step gksolve() for kinetic electrons
    pred_df, _, _ = gksolve(start_df, kinetic_run.geometry, params, state, n_steps=steps, pre=pre)

    # Validate per-species trajectory parity
    for isp in range(n_species):
        sp_name = "ion" if isp == 0 else "electron"
        err = rel_l2(np.asarray(pred_df[isp]), np.asarray(end_df_ref[isp]))
        assert err <= 1.0e-3, f"{sp_name} trajectory error {err:.6e} > 1e-3 in {kinetic_dir}"
