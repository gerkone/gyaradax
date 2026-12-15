from dataclasses import replace

import numpy as np
import pytest

from gyaradax.core.params import gkparams_from_input_dat
from gyaradax.io.gkw import dump_scalar, load_gkw_dump
from gyaradax.solver.initialization import init_f
from gyaradax.solver.rk4 import default_state, gksolve
from tests.support.backends import NONLINEAR_SOLVERS
from tests.support.cases import rel_l2
from tests.support.references import reference_pair

pytestmark = [pytest.mark.reference, pytest.mark.slow]


@pytest.mark.parametrize("backend, use_z2z, mixed_precision", NONLINEAR_SOLVERS)
def test_init_f_trajectory_parity(
    nonlin_dir, nonlin_geom, nonlin_shape, backend, use_z2z, mixed_precision
):
    """
    Check initialization and evolution together against the first GKW dump.
    GKW does not output the initial distribution at t=0.
    """
    from gyaradax.io.gkw import parse_input_dat

    inp = parse_input_dat(f"{nonlin_dir}/input.dat")
    amp_init = inp.get("spcgeneral", {}).get("amp_init")
    if amp_init is None:
        amp_init = inp.get("components", {}).get("amp_init", 1.0e-4)
    amp_init = float(amp_init)

    finit = inp.get("spcgeneral", {}).get("finit")
    if finit is None:
        finit = inp.get("components", {}).get("finit", "cosine2")
    if finit in ("noise", "gnoise"):
        pytest.skip(f"finit = {finit}: gkw's random start cannot be reproduced")

    df_init = init_f(
        nonlin_geom,
        finit=finit,
        amp_init_real=amp_init,
        normalize_per_toroidal_mode=False,
    )

    params = gkparams_from_input_dat(f"{nonlin_dir}/input.dat", non_linear=True)
    params = replace(params, backend=backend, use_z2z=use_z2z, mixed_precision=mixed_precision)
    nky = len(nonlin_geom["krho"])

    first, _ = reference_pair(nonlin_dir, "early")
    steps = int(round(dump_scalar(f"{nonlin_dir}/{first}.dat", "TIME") / params.dt))
    state = default_state(nky=nky)
    pred_df, _, _ = gksolve(df_init, nonlin_geom, params, state, steps)

    ref_df, _ = load_gkw_dump(f"{nonlin_dir}/{first}", nonlin_shape)

    error = rel_l2(np.array(pred_df), np.array(ref_df))
    assert error < 1e-2
