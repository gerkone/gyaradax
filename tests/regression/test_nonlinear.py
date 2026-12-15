import os
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.core.params import gkparams_from_input_dat
from gyaradax.io.gkw import dump_scalar, load_gkw_dump
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.rk4 import default_state, gksolve
from tests.support.backends import CUDA_BRACKETS, NONLINEAR_SOLVERS
from tests.support.cases import rel_l2
from tests.support.references import PHASES, reference_pair

pytestmark = [pytest.mark.reference, pytest.mark.slow]


def _selected_ky_representatives(iyzero, nky):
    candidates = [1, nky // 2, nky - 1]
    out = []
    for ky in candidates:
        ky = int(np.clip(ky, 0, nky - 1))
        if ky == iyzero:
            continue
        if ky not in out:
            out.append(ky)
    return out if out else [(iyzero + 1) % nky]


def _subset_mask_from_mode_chains(mode_label, ixzero, ky_list):
    nkx, nky = mode_label.shape
    mask = np.zeros((nkx, nky), dtype=bool)
    for ky in ky_list:
        lbl = int(mode_label[ixzero, ky])
        mask[:, ky] = mode_label[:, ky] == lbl
    return mask


@pytest.mark.parametrize("backend, use_z2z, mixed_precision", NONLINEAR_SOLVERS)
@pytest.mark.parametrize("phase", PHASES)
def test_iteration_parity(
    backend,
    use_z2z,
    mixed_precision,
    nonlin_dir,
    nonlin_geom,
    nonlin_shape,
    phase,
):
    """verify trajectory parity against GKW reference dumps."""

    start_name, end_name = reference_pair(nonlin_dir, phase)
    start_df, _ = load_gkw_dump(f"{nonlin_dir}/{start_name}", nonlin_shape)
    end_df_ref, _ = load_gkw_dump(f"{nonlin_dir}/{end_name}", nonlin_shape)

    params = gkparams_from_input_dat(f"{nonlin_dir}/input.dat", non_linear=True)
    params = replace(params, backend=backend, use_z2z=use_z2z, mixed_precision=mixed_precision)
    t_start = dump_scalar(f"{nonlin_dir}/{start_name}.dat", "TIME")
    steps = int(round((dump_scalar(f"{nonlin_dir}/{end_name}.dat", "TIME") - t_start) / params.dt))
    nky = len(nonlin_geom["krho"])
    state = replace(default_state(nky), time=jnp.array(t_start, dtype=jnp.float64))

    pre = linear_precompute(nonlin_geom, params)
    pred_df, _, _ = gksolve(start_df, nonlin_geom, params, state, n_steps=steps, pre=pre)

    # validate subset of modes for parity
    mode_label = np.asarray(nonlin_geom["mode_label"], dtype=np.int32)
    ixzero, iyzero = int(nonlin_geom["ixzero"]), int(nonlin_geom["iyzero"])
    ky_sel = _selected_ky_representatives(iyzero, mode_label.shape[1])
    subset_mask_2d = _subset_mask_from_mode_chains(mode_label, ixzero, ky_sel)

    pred_sub = np.asarray(pred_df) * subset_mask_2d[None, None, None, :, :]
    ref_sub = np.asarray(end_df_ref) * subset_mask_2d[None, None, None, :, :]

    assert rel_l2(pred_sub, ref_sub) <= 1.0e-3


def _kinetic_params_from_dir(kinetic_dir, dump_name):
    """Build GKParams for kinetic case, using the actual dtim from the dump metadata.

    GKW uses adaptive timestep control, so the actual dt may differ from input.dat.
    The dump metadata records the dtim that was actually used.
    """
    # Read the actual dtim from the dump metadata
    actual_dt = dump_scalar(os.path.join(kinetic_dir, f"{dump_name}.dat"), "DTIM")
    return gkparams_from_input_dat(
        os.path.join(kinetic_dir, "input.dat"),
        non_linear=True,
        adiabatic_electrons=False,
        dt=actual_dt,
    )


@pytest.mark.parametrize("backend, use_z2z, mixed_precision", CUDA_BRACKETS)
def test_kinetic_adaptive_dt_consistency(
    backend, use_z2z, mixed_precision, kinetic_dir, kinetic_geom, kinetic_shape
):
    """Test kinetic simulation with adaptive_dt=True (CFL control) for CUDA vs JAX consistency.

    Validates that CUDA backend correctly handles adaptive timestep with kinetic
    electrons (non-uniform species params) and produces numerically consistent
    results with JAX backend.

    Runs 10 steps with adaptive_dt=True and compares final df between backends.
    """

    n_species = 2
    start_name, _ = reference_pair(kinetic_dir, "mid")
    params_jax = _kinetic_params_from_dir(kinetic_dir, dump_name=start_name)

    params_jax = replace(params_jax, adaptive_dt=True, backend="jax")
    params_cuda = replace(
        params_jax, backend=backend, use_z2z=use_z2z, mixed_precision=mixed_precision
    )

    # Load initial condition
    start_df, _ = load_gkw_dump(
        os.path.join(kinetic_dir, start_name), kinetic_shape, n_species=n_species
    )

    nky = len(kinetic_geom["krho"])
    state = default_state(nky)

    # Precompute outside JIT to match run.py usage pattern
    pre_jax = linear_precompute(kinetic_geom, params_jax)
    pre_cuda = linear_precompute(kinetic_geom, params_cuda)

    # Run 10 steps with adaptive CFL - JAX reference
    jax_df, _, jax_state = gksolve(
        start_df, kinetic_geom, params_jax, state, n_steps=10, pre=pre_jax
    )

    # Run 10 steps with adaptive CFL - CUDA backend
    cuda_df, _, cuda_state = gksolve(
        start_df, kinetic_geom, params_cuda, state, n_steps=10, pre=pre_cuda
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
    backend,
    use_z2z,
    mixed_precision,
    kinetic_dir,
    kinetic_geom,
    kinetic_shape,
    phase,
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
        os.path.join(kinetic_dir, start_name), kinetic_shape, n_species=n_species
    )
    end_df_ref, _ = load_gkw_dump(
        os.path.join(kinetic_dir, end_name), kinetic_shape, n_species=n_species
    )

    params = _kinetic_params_from_dir(kinetic_dir, dump_name=start_name)
    params = replace(params, backend=backend, use_z2z=use_z2z, mixed_precision=mixed_precision)

    # Compute exact step count from time difference and actual dtim
    t_start = dump_scalar(os.path.join(kinetic_dir, f"{start_name}.dat"), "TIME")
    t_end = dump_scalar(os.path.join(kinetic_dir, f"{end_name}.dat"), "TIME")
    steps = int(round((t_end - t_start) / params.dt))

    nky = len(kinetic_geom["krho"])
    state = replace(default_state(nky), time=jnp.array(t_start, dtype=jnp.float64))

    # Precompute outside JIT to match run.py usage pattern
    pre = linear_precompute(kinetic_geom, params)

    # Both backends use multi-step gksolve() for kinetic electrons
    pred_df, _, _ = gksolve(start_df, kinetic_geom, params, state, n_steps=steps, pre=pre)

    # Validate per-species trajectory parity
    for isp in range(n_species):
        sp_name = "ion" if isp == 0 else "electron"
        err = rel_l2(np.asarray(pred_df[isp]), np.asarray(end_df_ref[isp]))
        assert err <= 1.0e-3, f"{sp_name} trajectory error {err:.6e} > 1e-3 in {kinetic_dir}"
