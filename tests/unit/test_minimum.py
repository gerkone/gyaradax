"""Offline stability, spectral budgets and discrete selection."""

import numpy as np
import pytest

from scripts.validation import calibrate as c
from scripts.validation import minimum as m
from scripts.validation import refinement, transport


def test_periodic_gain_and_kernel():
    d, r = m.spatial(12)
    np.testing.assert_allclose(d + d.T, 0, atol=2e-15)
    assert np.linalg.eigvalsh(r)[1] > 0
    off, up = m.gain(12, [0.0, 0.45])
    assert off["gain"] == pytest.approx(1)
    assert abs(off["loss"]) < 1e-13
    assert 0 < up["gain"] < np.exp(-1)
    assert 0 < up["loss"] < 0.01


def test_resolvent_at_simple_pole():
    target = np.array([1j, 1]) / np.sqrt(2)
    assert m.residual(np.diag([0, 1]), target) == (0, 0)
    matrix = np.diag([0.3j, 1])
    expected = 1 / np.vdot(target, np.linalg.solve(matrix, target))
    assert complex(*m.residual(matrix, target)) == pytest.approx(expected)


def test_marginal_tracks_both_reflections():
    kinetic = m.characteristics(128, 32, 2.4)
    point = m.marginal(24, kinetic)
    assert point["harmonic"] == 11
    assert point["threshold"] == pytest.approx(0.09396729, abs=1e-7)
    assert {b["parity"] for b in point["roots"]} == {-1, 1}
    for b in point["roots"]:
        assert b["below"] > 0 > b["above"]
        assert b["high"] > 0.98
    with pytest.raises(ValueError, match="even"):
        m.marginal(15, kinetic)
    with pytest.raises(ValueError, match="drive"):
        m.marginal(24, m.characteristics(64, 16, 1.2))


@pytest.mark.slow
def test_rk4_neutral_crossing():
    kinetic = m.characteristics(128, 32, 2.4)
    rows = m.check_rk4(m.marginal(12, kinetic), kinetic)
    assert len(rows) == 6
    for row in rows:
        assert row["predicted"] == pytest.approx(row["measured"], abs=1e-8)


def test_open_chain_projection():
    # The first block connects to the last and the middle block is isolated.
    w = m.sp.block_weights("sbp_4_2_linked", 12)
    sbp = m.sp._parallel_stencil(
        "sbp_4_2_linked",
        w,
        minus=np.array([[0, -1], [1, -1], [2, 0]]),
        plus=np.array([[0, 2], [1, -1], [2, -1]]),
    )
    project, f = transport.chain_projection(sbp)
    rng = np.random.default_rng(42)
    z = rng.normal(size=(1, 36, 3)) + 1j * rng.normal(size=(1, 36, 3))
    spectrum, high = project(z)
    np.testing.assert_allclose(spectrum.sum(), np.vdot(z, z), rtol=1e-13)
    np.testing.assert_allclose(project(high)[1], high, atol=1e-13)
    np.testing.assert_allclose(np.vdot(z - high, high), 0, atol=1e-13)
    for k in (3, 17):
        wave = np.cos((np.arange(24) + 0.5) * k * np.pi / 24)
        z = np.sqrt(np.tile(w, 3)) * np.r_[wave[:12], np.zeros(12), wave[12:]]
        power = np.asarray(project(z[None, :, None])[0][0])
        assert f[0, power.argmax()] == k / 2
        fraction = power[f[0] >= 12 * m.TURN / np.pi].sum() / power.sum()
        # Unequal SBP weights let a raw high cosine overlap the low span.
        # Compare with an independent weighted least squares residual.
        theta = np.pi * np.arange(24) / 24
        low = np.cos(np.outer(np.arange(24) + 0.5, theta[theta < m.TURN]))
        w2 = np.sqrt(np.tile(w, 2))
        fit = np.linalg.lstsq(w2[:, None] * low, w2 * wave, rcond=None)[0]
        expected = np.linalg.norm(w2 * (wave - low @ fit)) ** 2 / np.linalg.norm(w2 * wave) ** 2
        assert fraction == pytest.approx(expected, abs=1e-13)
        assert (fraction > 0.5) == (k == 17)


def test_matching_physical_band():
    d = {
        "t": np.arange(1, 13),
        "frequencies": np.array([[0.0, 6.0, 7.0, 11.0, 12.0, 16.0]]),
        "spectrum": np.tile([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (12, 1, 1)),
        "heat": np.arange(12.0),
        "nonzonal": np.full(12, 21.0),
    }
    b = c.blocks(d, 12, 4, 4)
    np.testing.assert_allclose(b["heat"], [4.5, 6.5, 8.5, 10.5])
    assert c.estimate(b, "high") == pytest.approx((1 / 3, 0))
    assert c.comparison(b, b, "heat")["heat_hi"] > 1
    with pytest.raises(ValueError, match="blocks"):
        c.blocks(d, 12, 4, 3)


def test_selection_rejects_empty_set_and_separates_uncertainty():
    row = {
        "strength": 0.1,
        "threshold": 0.07,
        "high_slope_lo": -0.02,
        "high_ratio": 1.1,
        "high_hi": 1.4,
        "heat_ratio": 1.0,
        "heat_lo": 0.86,
        "heat_hi": 1.14,
        "wave_shift": 0.02,
    }
    rows = [
        dict(row, strength=0.025),
        dict(row, strength=0.08, high_slope_lo=0.01),
        row,
        dict(row, strength=0.2, wave_shift=0.2),
        dict(row, strength=0.3, high_hi=1.15),
    ]
    result = c.select(rows[::-1], c.Tolerances())
    assert result["candidates"] == [0.1, 0.3]
    assert result["minimum_supported"] == 0.3
    assert c.select(rows, c.Tolerances(wave=0.01))["minimum"] is None


@pytest.mark.slow
def test_turbulence_budget_on_actual_stage():
    import jax.numpy as jnp

    # Use one short RK4 step to compare the directional derivative of W_H
    # against the independent sum of linear, nonlinear and upwind contributions.
    dt = 1e-6
    f, advance, _, _ = transport.experiment(12, 5, 3, 8, 4, 6.9, dt, 1)
    eps = jnp.array(0.3)
    f, before = advance(f, eps)
    _, after = advance(f, eps)

    def rate(d):
        return d["linear_high"] + d["nonlinear_high"] - eps * d["sink_high"]

    np.testing.assert_allclose(
        (after["high"] - before["high"]) / dt, (rate(before) + rate(after)) / 2, rtol=1e-7
    )
    assert before["sink"] > 0
    np.testing.assert_allclose(before["spectrum"].sum(), before["nonzonal"], rtol=1e-12)


def test_detect_accumulation():
    b = {"high": np.arange(1.0, 9.0), "total": np.full(8, 10.0)}
    assert c.accumulation(b)["high_slope_lo"] > 0
    b["total"] = 2 * b["high"]
    assert c.accumulation(b)["high_slope_lo"] == 0


def test_matched_seed_phases():
    coarse = transport.seed_phases(15, 8, 11)
    fine = transport.seed_phases(63, 32, 11)
    assert np.count_nonzero(fine) == 105
    np.testing.assert_array_equal(coarse, fine[24:39, :8])
    np.testing.assert_allclose(abs(coarse[:, 1:]), 1)
    assert not np.array_equal(coarse, transport.seed_phases(15, 8, 23))


def test_refinement_axes():
    grid = {"ns": 24, "nkx": 63, "nky": 32, "nvpar": 32, "nmu": 16, "krhomax": 3.1}
    m = {
        "geometry": grid,
        "seed": 11,
        "rlt": 6.9,
        "samples": 960,
        "stride": 50,
        "dt": 0.01,
        "strength": 0.1,
    }
    fine = dict(m, geometry=dict(grid, nvpar=48))
    assert refinement.compare_settings(m, fine) == "nvpar"
    assert refinement.compare_settings(m, dict(m, geometry=dict(grid, ns=48))) == "ns"
    with pytest.raises(ValueError, match="entire coarse band"):
        refinement.compare_settings(m, dict(m, geometry=dict(grid, ns=36)))
    assert refinement.compare_settings(m, dict(m, dt=0.005, stride=100)) == "dt"
    larger = dict(m, geometry=dict(grid, nkx=127, nky=64, krhomax=6.3))
    assert refinement.compare_settings(m, larger) == "perpendicular"
    with pytest.raises(ValueError, match="box"):
        refinement.compare_settings(m, dict(m, geometry=dict(grid, nkx=127, nky=64)))
    with pytest.raises(ValueError, match="one axis"):
        refinement.compare_settings(m, dict(fine, strength=0.3))
    with pytest.raises(ValueError, match="Unmatched"):
        refinement.compare_settings(m, dict(fine, seed=23))


def test_seed_equivalence_requires_precision_and_absolute_energy():
    y = np.array([9.99, 10.0, 10.01])
    assert refinement.equivalence(y, y, 0.2)["equivalent"]
    assert not refinement.equivalence(0.62 * y, y, 0.2)["equivalent"]
    assert not refinement.equivalence([5, 10, 15], y, 0.2)["equivalent"]
    with pytest.raises(ValueError, match="three"):
        refinement.equivalence(y[:2], y[:2], 0.2)
    with pytest.raises(ValueError, match="distinct"):
        refinement.compare(None, None, (24, 24), (0.1, 0.1), [11, 23, 11], 160, 8)
