import os

import numpy as np
import pytest

from gyaradax.geometry import compute_geometry_from_input
from gyaradax.io.gkw import load_geometry, parse_input_dat
from tests.support.references import KINETIC_CASES, LINEAR_CASES, NONLINEAR_CASES, reference_dir

pytestmark = pytest.mark.reference


ADIABATIC = [("nonlinear", n) for n in NONLINEAR_CASES] + [("linear", n) for n in LINEAR_CASES]
KINETIC = [("kinetic", n) for n in KINETIC_CASES]


@pytest.fixture(params=ADIABATIC, ids=lambda c: f"{c[0]}/{c[1]}")
def gkw_dir(request):
    return reference_dir(request, *request.param)


@pytest.fixture(params=ADIABATIC + KINETIC, ids=lambda c: f"{c[0]}/{c[1]}")
def gkw_dir_all(request):
    """fixture covering both adiabatic and kinetic electron cases."""
    return reference_dir(request, *request.param)


def test_basic_fields(gkw_dir):
    """bn, ffun, bt_frac, rfun match GKW to rtol=1e-4, atol=1e-6."""
    ref = load_geometry(gkw_dir)
    comp = compute_geometry_from_input(os.path.join(gkw_dir, "input.dat"))

    for name in ["sgrid", "bn", "ffun", "bt_frac", "rfun"]:
        r = np.asarray(ref[name])
        c = np.asarray(comp[name])
        assert r.shape == c.shape, f"{name} shape mismatch"
        np.testing.assert_allclose(c, r, rtol=1e-4, atol=1e-6, err_msg=name)


def test_metric_tensor(gkw_dir):
    """little_g (metric components) match GKW to rtol=1e-4, atol=1e-6."""
    ref = load_geometry(gkw_dir)
    comp = compute_geometry_from_input(os.path.join(gkw_dir, "input.dat"))

    r = np.asarray(ref["little_g"])
    c = np.asarray(comp["little_g"])
    assert r.shape == c.shape
    np.testing.assert_allclose(c, r, rtol=1e-4, atol=1e-6, err_msg="little_g")


def test_gfun(gkw_dir):
    """mirror force function matches GKW to rtol=1e-4, atol=1e-6."""
    ref = load_geometry(gkw_dir)
    comp = compute_geometry_from_input(os.path.join(gkw_dir, "input.dat"))

    r = np.asarray(ref["gfun"])
    c = np.asarray(comp["gfun"])
    np.testing.assert_allclose(c, r, rtol=1e-4, atol=1e-6, err_msg="gfun")


def test_efun(gkw_dir):
    """ExB function matches GKW to rtol=1e-4, atol=1e-6."""
    ref = load_geometry(gkw_dir)
    comp = compute_geometry_from_input(os.path.join(gkw_dir, "input.dat"))

    r = np.asarray(ref["efun"])
    c = np.asarray(comp["efun"])
    np.testing.assert_allclose(c, r, rtol=1e-4, atol=1e-6, err_msg="efun")


def test_dfun_eps(gkw_dir):
    """radial drift D_eps matches GKW to rtol=1e-4, atol=1e-6."""
    ref = load_geometry(gkw_dir)
    comp = compute_geometry_from_input(os.path.join(gkw_dir, "input.dat"))

    r = np.asarray(ref["dfun"])[:, 0]
    c = np.asarray(comp["dfun"])[:, 0]
    np.testing.assert_allclose(c, r, rtol=1e-4, atol=1e-6, err_msg="D_eps")


def test_dfun_zeta(gkw_dir):
    """binormal drift D_zeta matches GKW to rtol=2e-3, atol=1e-6."""
    ref = load_geometry(gkw_dir)
    comp = compute_geometry_from_input(os.path.join(gkw_dir, "input.dat"))

    r = np.asarray(ref["dfun"])[:, 1]
    c = np.asarray(comp["dfun"])[:, 1]
    np.testing.assert_allclose(c, r, rtol=2e-3, atol=1e-6, err_msg="D_zeta")


def test_velocity_grids(gkw_dir):
    """vpgr, mugr, intvp, intmu match GKW to rtol=1e-4, atol=1e-6."""
    ref = load_geometry(gkw_dir)
    comp = compute_geometry_from_input(os.path.join(gkw_dir, "input.dat"))

    for name in ["vpgr", "mugr", "intvp", "intmu"]:
        r = np.asarray(ref[name])
        c = np.asarray(comp[name])
        assert r.shape == c.shape, f"{name} shape mismatch: {r.shape} vs {c.shape}"
        np.testing.assert_allclose(c, r, rtol=1e-4, atol=1e-6, err_msg=name)


def test_wavenumber_grids(gkw_dir):
    """kxrh and krho match GKW to rtol=1e-4, atol=1e-6."""
    ref = load_geometry(gkw_dir)
    comp = compute_geometry_from_input(os.path.join(gkw_dir, "input.dat"))

    for name in ["kxrh", "krho"]:
        r = np.asarray(ref[name])
        c = np.asarray(comp[name])
        assert r.shape == c.shape, f"{name} shape mismatch: {r.shape} vs {c.shape}"
        np.testing.assert_allclose(c, r, rtol=1e-4, atol=1e-6, err_msg=name)


def test_mode_connectivity_scalars(gkw_dir):
    """ixzero and iyzero match GKW."""
    ref = load_geometry(gkw_dir)
    comp = compute_geometry_from_input(os.path.join(gkw_dir, "input.dat"))

    for name in ["ixzero", "iyzero"]:
        r = np.asarray(ref[name])
        c = np.asarray(comp[name])
        np.testing.assert_array_equal(c, r, err_msg=name)


def test_mode_connectivity_structure(gkw_dir):
    """ixplus/ixminus equal GKW's kx_connect.dat; finite ky step ikxspace * iy towards higher kx."""
    comp = compute_geometry_from_input(os.path.join(gkw_dir, "input.dat"))
    ixplus, ixminus = np.asarray(comp["ixplus"]), np.asarray(comp["ixminus"])
    nkx, nky = ixplus.shape
    inp = parse_input_dat(os.path.join(gkw_dir, "input.dat"))
    ikxspace = int(inp["mode"].get("ikxspace", 5))
    nperiod = int(inp["gridsize"].get("nperiod", 1))

    rows = [l.split() for l in open(os.path.join(gkw_dir, "kx_connect.dat")) if l.strip() and l.split()[0].isdigit()]
    assert len(rows) == nkx * nky
    for r in rows:
        imod, ix = int(r[0]) - 1, int(r[2]) - 1
        assert (ixplus[ix, imod], ixminus[ix, imod]) == (int(r[3]) - 1, int(r[4]) - 1), (imod, ix)

    # gkw mode.f90: one poloidal turn shifts kx by ikxspace * iy grid cells
    for iy in range(1, nky if nperiod == 1 else 1):
        for ix in range(nkx):
            if ixplus[ix, iy] >= 0:
                assert ixplus[ix, iy] - ix == ikxspace * iy, f"ixplus step wrong at ix={ix}, iy={iy}"


# --- hfun / ifun tests (adiabatic + kinetic cases) ---


def test_hfun_eps(gkw_dir_all):
    """H_eps matches GKW to rtol=1e-4, atol=1e-6."""
    ref = load_geometry(gkw_dir_all)
    comp = compute_geometry_from_input(os.path.join(gkw_dir_all, "input.dat"))

    if "hfun" not in ref:
        pytest.skip("hfun not in reference geometry")

    r = np.asarray(ref["hfun"])[:, 0]
    c = np.asarray(comp["hfun"])[:, 0]
    np.testing.assert_allclose(c, r, rtol=1e-4, atol=1e-6, err_msg="H_eps")


def test_hfun_zeta(gkw_dir_all):
    """H_zeta matches GKW to rtol=2e-3, atol=1e-6."""
    ref = load_geometry(gkw_dir_all)
    comp = compute_geometry_from_input(os.path.join(gkw_dir_all, "input.dat"))

    if "hfun" not in ref:
        pytest.skip("hfun not in reference geometry")

    r = np.asarray(ref["hfun"])[:, 1]
    c = np.asarray(comp["hfun"])[:, 1]
    np.testing.assert_allclose(c, r, rtol=2e-3, atol=1e-6, err_msg="H_zeta")


def test_ifun_eps(gkw_dir_all):
    """I_eps matches GKW to rtol=1e-4, atol=1e-6."""
    ref = load_geometry(gkw_dir_all)
    comp = compute_geometry_from_input(os.path.join(gkw_dir_all, "input.dat"))

    if "ifun" not in ref:
        pytest.skip("ifun not in reference geometry")

    r = np.asarray(ref["ifun"])[:, 0]
    c = np.asarray(comp["ifun"])[:, 0]
    np.testing.assert_allclose(c, r, rtol=1e-4, atol=1e-6, err_msg="I_eps")


def test_ifun_zeta(gkw_dir_all):
    """I_zeta matches GKW to rtol=2e-3, atol=1e-6."""
    ref = load_geometry(gkw_dir_all)
    comp = compute_geometry_from_input(os.path.join(gkw_dir_all, "input.dat"))

    if "ifun" not in ref:
        pytest.skip("ifun not in reference geometry")

    r = np.asarray(ref["ifun"])[:, 1]
    c = np.asarray(comp["ifun"])[:, 1]
    np.testing.assert_allclose(c, r, rtol=2e-3, atol=1e-6, err_msg="I_zeta")
