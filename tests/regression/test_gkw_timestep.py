import os

import pytest

from gyaradax.io.gkw import dump_scalar, load_gkw_dump
from gyaradax.operators.poisson import calculate_phi_kinetic
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.cfl import estimate_timestep
from tests.support.references import reference_pair

pytestmark = pytest.mark.reference


def test_combined_cfl_matches_gkw_adaptive_dt(kinetic_dir, kinetic_run):
    """Combined CFL estimate should be in the same ballpark as GKW's adaptive dtim.

    GKW runs CFL adaptation and records the actual dtim in dump metadata.
    Our combined estimate should produce a dt of similar magnitude.
    """
    first, _ = reference_pair(kinetic_dir, "early")

    dat_path = os.path.join(kinetic_dir, f"{first}.dat")

    gkw_dtim = dump_scalar(dat_path, "DTIM")

    df, _ = load_gkw_dump(os.path.join(kinetic_dir, first), kinetic_run.shape, n_species=2)
    params = kinetic_run.params
    pre = linear_precompute(kinetic_run.geometry, params)
    phi = calculate_phi_kinetic(kinetic_run.geometry, df)

    dt_combined = float(estimate_timestep(phi, pre, float(params.dt), params=params))

    # Our estimate should be within a factor of 3 of GKW's adaptive dtim
    ratio = dt_combined / gkw_dtim
    assert 0.3 < ratio < 3.0, (
        f"combined CFL {dt_combined:.6e} vs GKW dtim {gkw_dtim:.6e} "
        f"(ratio {ratio:.2f}) — should be within factor 3"
    )
