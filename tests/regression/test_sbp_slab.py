"""Analytic discrete-velocity checks, independent of archived simulations."""

import numpy as np
import pytest

from verification import checkerboard as cb
from verification.checkerboard_theory import Chain
from verification.sbp_slab import check, recurrence

pytestmark = pytest.mark.verification


def test_electromagnetic_characteristics():
    rows = check(18)
    # Equal cell-crossing times give the same scalar solution on all four branches.
    for key in ("loss", "remaining"):
        np.testing.assert_allclose([r[key] for r in rows], rows[0][key], atol=2e-12, rtol=0)
    expected = 2 * 0.1 * 18 * np.sin(np.pi / 18) ** 6
    np.testing.assert_allclose([r["initial_loss"] for r in rows], expected, atol=1e-13, rtol=0)
    assert 0 < rows[0]["loss"] < 1 - rows[0]["remaining"] < 1


@pytest.mark.slow
def test_nonlinear_recurrence():
    # The complex sideband profile checks propagation and bracket sign as well as work.
    base, upwind = recurrence(36, strengths=(0.0, 0.1))
    for row in (base, upwind):
        assert row["half_error"] < 0.005
        assert row["half_carrier"] < 1e-6
        assert row["error"] < 0.004
        assert row["returned"] > 0.9999
    assert abs(base["loss"]) < 1e-8
    np.testing.assert_allclose(upwind["loss"], upwind["leading_loss"], rtol=0.05)


@pytest.mark.parametrize("ns", [16, 17, 32, 33])
def test_checkerboard_diagnostics(ns):
    chain = Chain(ns)
    j = np.arange(ns)
    np.testing.assert_allclose(chain.q + chain.q.T, 0, atol=1e-14)
    np.testing.assert_allclose(chain.q @ np.ones(ns), 0, atol=1e-14)
    assert chain.spurious.shape[1] == int(ns % 2 == 0)
    if ns % 2 == 0:
        seed = chain.spurious[:, 0]
        np.testing.assert_allclose(chain.q @ seed, 0, atol=1e-14)
        np.testing.assert_allclose(chain.norm @ seed, 0, atol=1e-14)
        assert chain.diagnostics(seed)["null"] == pytest.approx(1)
        assert chain.diagnostics(seed)["high"] > 0.9
        assert chain.diagnostics(1 + 2j * seed)["null"] == pytest.approx(0.8)
    for k in (0, 1, ns // 2):
        metrics = chain.diagnostics(np.exp(2j * np.pi * k * j / ns))
        assert metrics["chi6"] == pytest.approx(np.sin(np.pi * k / ns) ** 6)
        assert metrics["high"] == pytest.approx(float(k == ns // 2))
    open_chain = Chain(ns, 2, False)
    assert open_chain.diagnostics(np.arange(2 * ns) ** 2)["chi6_sbp"] == 0
    with pytest.raises(ValueError):
        chain.diagnostics(np.zeros(ns))


def test_checkerboard_signed_fit():
    time = np.linspace(0, 8, 257)
    for gamma in (-0.5, 0.5):
        row = cb._fit(time, (1 - 2j) * np.exp((gamma + 2j) * time))
        assert row["gamma"] == pytest.approx(gamma)
        assert row["omega"] == pytest.approx(-2)
        assert row["residual"] < 1e-13


@pytest.mark.slow
def test_driven_checkerboard():
    control = cb.driven(16, "curvature", 0.0)
    assert control["trace_error"] < 1e-10
    assert control["net_gamma"] > 0
    assert control["g"]["null"] == pytest.approx(1)
    damped = cb.driven(16, "curvature", 0.2)
    assert damped["net_gamma"] < 0 and damped["energy_gain"] < 1
    assert all(cb.assess([damped], "curvature", 0.2).values())
    growing = {**damped, "energy_gain": 1.1}
    assert not cb.assess([growing], "curvature", 0.2)["absolute suppression"]
    for key in ("gamma", "omega"):
        assert control["physical"][key] == pytest.approx(control[key + "_ref"], rel=0.01)
        assert damped["physical"][key] == pytest.approx(control["physical"][key], rel=1e-10)


@pytest.mark.slow
def test_checkerboard_slab_refinement():
    results = [cb.suite(n, "upwind", 0.1) for n in (17, 33)]
    for report in results:
        assert all(report["checks"].values()), report["checks"]
        rows = report["rows"]
        assert sum(r["case"] == "CB2" for r in rows) == 4
        assert sum(r["case"] == "CB4" for r in rows) == 8
        assert sum(r["case"] == "CB5" for r in rows) == 4
    assert all(cb.refinement(*results).values())


@pytest.mark.parametrize("method", ["curvature", "upwind"])
def test_checkerboard_even_slab(method):
    rows = cb.slab_cases(Chain(16), method, 0.1)
    assert all(cb.assess(rows, method, 0.1).values())
    assert rows[0]["balance"] < 1e-11
    for row in rows:
        if row["case"] == "CB2":
            assert row["seed"]["null"] == pytest.approx(1)
            assert 0 < row["energy"] < 1
            if method == "upwind":
                assert row["other_peak"] < 1e-20
            else:
                assert row["other_peak"] > 1e-10
