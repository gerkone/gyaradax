import os
from dataclasses import replace

import jax.numpy as jnp
import pytest

from gyaradax.core.params import gkparams_from_input_dat
from gyaradax.io.gkw import dump_scalar, load_gkw_dump
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.rk4 import default_state, gksolve
from tests.support.backends import NONLINEAR_SOLVERS
from tests.support.references import reference_pair

pytestmark = [pytest.mark.reference, pytest.mark.slow]


@pytest.mark.parametrize("backend, use_z2z, mixed_precision", NONLINEAR_SOLVERS)
def test_kinetic_initialization_and_evolution(
    kinetic_dir, kinetic_geom, backend, use_z2z, mixed_precision
):
    """
    Verify kinetic gk_init: correct amp_init, species-array injection, and
    short forward integration with flux diagnostics.
    """
    from gyaradax import gk_init
    from gyaradax.io.gkw import parse_input_dat

    n_species = 2
    input_path = os.path.join(kinetic_dir, "input.dat")

    params = gkparams_from_input_dat(
        input_path,
        non_linear=True,
        adiabatic_electrons=False,
    )

    inp = parse_input_dat(input_path)
    expected_amp = float(
        inp.get("spcgeneral", {}).get("amp_init", inp.get("components", {}).get("amp_init", 1e-4))
    )
    assert params.amp_init == pytest.approx(
        expected_amp
    ), f"params.amp_init={params.amp_init} != input.dat amp_init={expected_amp}"

    df_init, geom_out, state = gk_init(kinetic_geom, params)
    assert df_init.ndim == 6
    assert df_init.shape[0] == n_species

    expected_max = params.amp_init * 2.0
    actual_max = float(jnp.max(jnp.abs(df_init)))
    assert actual_max == pytest.approx(
        expected_max, rel=0.02
    ), f"init max|df|={actual_max:.4e} != 2*amp_init={expected_max:.4e}"

    for k in ("mas", "signz", "de", "tmp", "vthrat", "rlt", "rln"):
        assert (
            jnp.asarray(geom_out[k]).shape[0] == n_species
        ), f"geometry[{k}] should have {n_species} species"

    safe_params = replace(
        params,
        dt=0.002,
        adaptive_dt=False,
        backend=backend,
        use_z2z=use_z2z,
        mixed_precision=mixed_precision,
    )
    pre = linear_precompute(geom_out, safe_params)
    pred_df, (phi, fluxes), _ = gksolve(
        df_init, geom_out, safe_params, state, n_steps=20, pre=pre
    )

    assert jnp.all(
        jnp.isfinite(pred_df)
    ), f"df has {int(jnp.sum(~jnp.isfinite(pred_df)))} non-finite values"
    assert jnp.all(jnp.isfinite(phi)), "phi should be finite"
    fluxes_arr = jnp.asarray(fluxes)
    assert fluxes_arr.shape == (n_species, 3)
    assert jnp.all(jnp.isfinite(fluxes_arr)), "fluxes should be finite"


@pytest.mark.parametrize("backend, use_z2z, mixed_precision", NONLINEAR_SOLVERS)
def test_adaptive_dt_kinetic_no_nan(
    kinetic_dir, kinetic_geom, kinetic_shape, backend, use_z2z, mixed_precision
):
    """Adaptive CFL must prevent NaN divergence for kinetic electron runs.

    Without CFL adaptation, dt=0.004 causes NaN within ~15 steps.
    With adaptive CFL, the simulation must remain finite.
    """
    first, _ = reference_pair(kinetic_dir, "early")

    n_species = 2
    df, _ = load_gkw_dump(os.path.join(kinetic_dir, first), kinetic_shape, n_species=n_species)

    dat_path = os.path.join(kinetic_dir, f"{first}.dat")
    t_start = dump_scalar(dat_path, "TIME")

    params = gkparams_from_input_dat(
        os.path.join(kinetic_dir, "input.dat"),
        non_linear=True,
        adiabatic_electrons=False,
        adaptive_dt=True,
    )
    params = replace(params, backend=backend, use_z2z=use_z2z, mixed_precision=mixed_precision)
    nky = len(kinetic_geom["krho"])
    state = replace(default_state(nky), time=jnp.array(t_start, dtype=jnp.float64))

    pred_df, (phi, _), _ = gksolve(df, kinetic_geom, params, state, n_steps=20)

    assert jnp.all(jnp.isfinite(pred_df)), (
        f"adaptive CFL must prevent NaN — "
        f"got {int(jnp.sum(~jnp.isfinite(pred_df)))} non-finite values"
    )
    assert jnp.all(jnp.isfinite(phi)), "phi must remain finite with adaptive CFL"
