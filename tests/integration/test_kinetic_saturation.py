import numpy as np
import pytest

from gyaradax.quasilinear.rules import RULES, ql_flux_per_species
from tests.support.references import reference_dir, reference_dumps

pytestmark = pytest.mark.reference


KINETIC_CASE = "kinetic_mid_te_gradient"


@pytest.fixture(scope="module")
def kinetic_arr(request):
    from gyaradax.quasilinear.linear_pipeline import linear_from_fds

    path = reference_dir(request, "kinetic", KINETIC_CASE)
    return linear_from_fds(path, dump=reference_dumps(path)[-1])


def test_harvest_shapes_and_consistency(kinetic_arr):
    arr = kinetic_arr
    assert arr["is_kinetic"]
    fsp = np.asarray(arr["fluxes_kxy_sp"])
    assert fsp.ndim == 4 and fsp.shape[1] == 3
    assert np.isfinite(fsp).all()
    # species-summed channels must equal the per-species sums exactly
    np.testing.assert_allclose(fsp[:, 0].sum(0), np.asarray(arr["pflux_kxy"]), rtol=1e-12)
    np.testing.assert_allclose(fsp[:, 1].sum(0), np.asarray(arr["eflux_kxy"]), rtol=1e-12)
    np.testing.assert_allclose(fsp[:, 2].sum(0), np.asarray(arr["vflux_kxy"]), rtol=1e-12)


@pytest.mark.parametrize("name", sorted(RULES))
def test_per_species_rules_finite(kinetic_arr, name):
    arr = kinetic_arr
    per_sp = np.asarray(
        ql_flux_per_species(
            RULES[name],
            arr["growth_rate"],
            arr["phi2"],
            arr["phi2_kxy"],
            arr["fluxes_kxy_sp"],
            arr["krho"],
            arr["kxrh"],
            arr["little_g"],
            arr["ds"],
        )
    )
    assert per_sp.shape == (np.asarray(arr["fluxes_kxy_sp"]).shape[0], 3)
    assert np.isfinite(per_sp).all(), name
