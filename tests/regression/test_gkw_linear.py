from dataclasses import replace
from typing import cast

import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.core.params import gkparams_from_input_dat
from gyaradax.diagnostics.diag import project_all_modes_to_kx0
from gyaradax.io.gkw import load_gkw_dump
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.rk4 import default_state, gksolve
from tests.support.backends import LINEAR_SOLVERS
from tests.support.cases import rel_l2
from tests.support.references import PHASES, read_dump_dtim, read_dump_time, reference_pair

pytestmark = pytest.mark.reference


def test_growth_rates_mapping(lin_dir):
    growth = np.loadtxt(f"{lin_dir}/growth.dat")
    growth_all = np.loadtxt(f"{lin_dir}/growth_rates_all_modes")
    mode_label = np.loadtxt(f"{lin_dir}/mode_label")
    kxrh = np.loadtxt(f"{lin_dir}/kxrh")

    projected = np.asarray(
        project_all_modes_to_kx0(
            cast(jnp.ndarray, growth_all),
            cast(jnp.ndarray, mode_label),
            cast(jnp.ndarray, kxrh),
        )
    )
    assert projected.shape == growth.shape
    np.testing.assert_allclose(projected, growth, rtol=1e-10, atol=1e-10)


def _chain_normalised(df, mode_label):
    """df with every connected kx chain scaled to unit norm, as GKW normalises linear runs."""
    df = np.asarray(df)
    out = np.zeros_like(df)
    for label in np.unique(mode_label):
        mask = mode_label == label
        norm = np.linalg.norm(df[..., mask])
        if norm > 0:
            out[..., mask] = df[..., mask] / norm
    return out


@pytest.mark.slow
@pytest.mark.parametrize("backend", LINEAR_SOLVERS)
@pytest.mark.parametrize("phase", PHASES)
def test_linear_trajectory_parity(lin_dir, lin_geom, lin_shape, backend, phase):
    """A linear run from one GKW dump reproduces the next one, chain by chain."""
    start, end = reference_pair(lin_dir, phase)
    params = gkparams_from_input_dat(f"{lin_dir}/input.dat", non_linear=False)
    dt = read_dump_dtim(f"{lin_dir}/{start}.dat")
    params = replace(params, dt=dt, backend=backend)
    t_start = read_dump_time(f"{lin_dir}/{start}.dat")
    steps = int(round((read_dump_time(f"{lin_dir}/{end}.dat") - t_start) / dt))

    start_df, _ = load_gkw_dump(f"{lin_dir}/{start}", lin_shape)
    end_df, _ = load_gkw_dump(f"{lin_dir}/{end}", lin_shape)
    state = default_state(nky=len(lin_geom["krho"]))
    pred_df, _, _ = gksolve(start_df, lin_geom, params, state, n_steps=steps, pre=linear_precompute(lin_geom, params))

    mode_label = np.asarray(lin_geom["mode_label"], dtype=np.int32)
    pred = _chain_normalised(pred_df, mode_label)
    ref = _chain_normalised(end_df, mode_label)
    assert rel_l2(pred, ref) <= 1.0e-3
