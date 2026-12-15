from dataclasses import replace

import numpy as np
import pytest

from gyaradax.io.gkw import dump_scalar, load_gkw_dump, load_gkw_table
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.rk4 import default_state, gksolve
from tests.support.backends import LINEAR_SOLVERS
from tests.support.cases import rel_l2
from tests.support.references import PHASES, reference_pair

pytestmark = pytest.mark.reference


def test_growth_rates_mapping(lin_dir, lin_run):
    growth = load_gkw_table(f"{lin_dir}/growth.dat")
    growth_all = load_gkw_table(f"{lin_dir}/growth_rates_all_modes")
    # GKW labels the columns starting at one.
    columns = np.asarray(lin_run.geometry["mode_label"][lin_run.geometry["ixzero"]]) - 1
    assert np.all((0 <= columns) & (columns < growth_all.shape[1]))
    projected = growth_all[:, columns]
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
def test_linear_trajectory_parity(lin_dir, lin_run, backend, phase):
    """A linear run from one GKW dump reproduces the next one, chain by chain."""
    start, end = reference_pair(lin_dir, phase)
    params = lin_run.params
    dt = dump_scalar(f"{lin_dir}/{start}.dat", "DTIM")
    params = replace(params, dt=dt, backend=backend)
    t_start = dump_scalar(f"{lin_dir}/{start}.dat", "TIME")
    steps = int(round((dump_scalar(f"{lin_dir}/{end}.dat", "TIME") - t_start) / dt))

    start_df, _ = load_gkw_dump(f"{lin_dir}/{start}", lin_run.shape)
    end_df, _ = load_gkw_dump(f"{lin_dir}/{end}", lin_run.shape)
    state = default_state(nky=len(lin_run.geometry["krho"]))
    pred_df, _, _ = gksolve(
        start_df,
        lin_run.geometry,
        params,
        state,
        n_steps=steps,
        pre=linear_precompute(lin_run.geometry, params),
    )

    mode_label = np.asarray(lin_run.geometry["mode_label"], dtype=np.int32)
    pred = _chain_normalised(pred_df, mode_label)
    ref = _chain_normalised(end_df, mode_label)
    assert rel_l2(pred, ref) <= 1.0e-3
