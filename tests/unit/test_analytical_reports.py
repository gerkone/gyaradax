"""Archived estimators and point selection on controlled, solver-free traces."""

import numpy as np
import pytest

from verification import common as cm
from verification import theory
from verification.reports import Score, convergence, load, summary, waves, zonal
from verification.reports import collisions as coll


def test_read_only_missing_and_incompatible(tmp_path, monkeypatch):
    monkeypatch.setattr(cm, "DATA", str(tmp_path))
    assert load("kinetic", "gyaradax", "k1") is None
    assert not list(tmp_path.iterdir())
    path = cm.cache_path("kinetic", "gyaradax_k1.npz")
    cm.save_npz(path, meta=dict(code="gyaradax", precision="fp32"))
    with pytest.raises(ValueError, match="incompatible"):
        waves.k1_scan("k1")
    cm.save_npz(path, meta=dict(code="gyaradax"), t=np.arange(4), y=[[1, np.nan, 2, 3]])
    with pytest.raises(ValueError, match="invalid samples"):
        load("kinetic", "gyaradax", "k1")


@pytest.mark.parametrize("code,kp", [("GENE", 1), ("gyaradax", 20)])
def test_k1_archive_scaled_window_and_dominant_pole(code, kp):
    x = np.arange(0, 20, 0.05)
    y = np.exp((-0.4 - 1.5j) * x) + 0.002 * np.exp((-0.03 - 3j) * x)
    data = dict(meta=dict(code=code, kpar=[20, 22]), t=x/kp, y=np.stack([y, y]))
    np.testing.assert_allclose(waves.fit_point(data, 0, "K1"), [1.5, -0.4], atol=1e-8)


def test_e1_combined_beta_and_weak_damping():
    b, low = waves.BETAS
    t = np.arange(0, 0.8, 0.002)
    y = np.exp((-14.12715247 - 66.26901843j) * t)
    data = dict(t=t, y=np.array([y, y*2]), beta=[b, low], kde=np.array([1.0, 0.03]), meta={"q": 1.0})
    with pytest.raises(ValueError, match="kpar or q"):
        waves.e1_fits(dict(data, meta={}), b)
    f = waves.e1_fits(data, b)
    np.testing.assert_allclose(f, [[1.0, 66.26901843, -14.12715247]], atol=1e-7)
    scaled = dict(data, meta=dict(kpar=[2.0, 3.0]))
    fits = waves.e1_fits(scaled, b)
    rows = list(theory.score("E1", scaled))
    np.testing.assert_allclose(fits[0, 1:], f[0, 1:] / 2)
    np.testing.assert_allclose(fits[0, 1:], [r["measured"] for r in rows[:2]])
    w, g = waves.e1_scores("GENE", b, f)
    assert w[0].verdict == g[0].verdict == "pass"
    w, g = waves.e1_scores("GENE", low, waves.e1_fits(data, low))
    assert w[0].verdict == "FAIL" and g[0].verdict == "diagnostic"


def test_z2_selects_first_overlap_and_code_specific_reference(tmp_path, monkeypatch):
    monkeypatch.setattr(cm, "DATA", str(tmp_path))
    t = np.arange(0, 80, 0.2)
    y = np.array([0.15, 0.25, 0.35])[:, None] + np.exp(-0.03*t)*np.cos(1.8*t)
    cm.save_npz(cm.cache_path("zonal_gam", "cgyro_z2.npz"), meta=dict(code="CGYRO"),
                t=t, y=y, kx=[0.1, 0.1, 0.8])
    # Isolate coordinate and initial-condition selection from the orbit quadrature.
    monkeypatch.setattr(zonal.zg, "residual_orbit", lambda k, q, e: dict(maxwellian=1, j0=k, gene=2))
    _, fits, _, scores, _ = zonal.residual_scan("z2")
    np.testing.assert_allclose(fits["CGYRO"][1], [0.15, 0.35])
    a, b = [s for s in scores if s.value is not None]
    assert a.reference == pytest.approx(0.1 / np.sqrt(2))
    assert b.verdict == "diagnostic"


def test_z4_missing_wide_cannot_score_base(tmp_path, monkeypatch):
    monkeypatch.setattr(cm, "DATA", str(tmp_path))
    t = np.arange(0, 80, 0.1)
    y = 0.15 + 0.85 * np.exp(-0.03 * t) * np.cos(1.8 * t)
    for tag in ("", "_wide"):
        cm.save_npz(cm.cache_path("zonal_gam", f"cgyro_z4{tag}.npz"),
                    meta=dict(code="CGYRO"), t=t, y=y[None], q=[2.0])
        _, fits, omega, gamma, _ = zonal.gam_scan()
        if not tag:
            assert "CGYRO" not in fits
            assert all(s.verdict == "incomplete" for s in omega + gamma)
        else:
            np.testing.assert_allclose(fits["CGYRO"][1], [[1.8, -0.03]])


def test_c1_last_crossing_matches_theory_scorer_and_detects_divergence():
    t = np.arange(0, 800, 0.5)
    y = coll.co.coll_xcd(t * 0.001, 1.4, 0.1)
    data = dict(t=t, y=y[None], eps=[0.1], nu=[0.001],
                meta=dict(code="gyaradax", q=1.4, background="ii", collisions=coll.co.C1_OPS["c1"]))
    row, = theory.score("C1", data)
    assert coll.decay_times(data)[0] == row["measured"]
    y[100] = 10
    assert np.isnan(coll.decay_times(data)[0])


def test_s1_secant_and_cylindrical_moment():
    data = dict(meta=dict(gamma=0.01, gamma_ie=0.001), vpar=np.array([1., 2.]),
                vperp=np.array([1., 3.]), t=np.arange(5.), u=3 - 0.002*np.arange(5.),
                t_f=np.array([0., 1.5, 4.]), f=np.ones((3, 2, 2)))
    slope, identity = coll.s1_scores("GKW", "base", data)
    assert slope.value == pytest.approx(-0.002)
    assert len(coll.backgrounds(data)) == 2
    expected = sum(-v*r*coll.co.nu_s_sum(np.hypot(v, r), coll.backgrounds(data))
                   for v in (1, 2) for r in (1, 3)) / 8
    assert identity.reference == pytest.approx(expected)
    assert identity.value == pytest.approx(-0.002)
    assert slope.tolerance == 0.01 and identity.tolerance == 0.02


def test_s2_endpoint_and_strict_relaxation():
    data = {op+"_mom": np.ones((3, 3)) for op in coll.S2_LIMITS}
    data["conserving_mom"][1, 1] = 4
    data["conserving_mom"][-1, 2] += 2e-8
    data["test_particle_dist"] = [0.2, 0.01]
    rows = coll.s2_scores(data)
    assert [r.verdict for r in rows[-3:]] == ["pass", "pass", "FAIL"]
    assert rows[1].verdict == "diagnostic"
    assert coll.relaxation(data) == "FAIL"


def test_matching_and_summary_preserve_raw_scores():
    base = dict(eps=[0.1, 0.1], nu=[0.002, 0.001], x=[1., 2.])
    fine = dict(eps=[0.1], nu=[0.001], x=[3.], meta={})
    lines = convergence("C1", {"GKW": base}, {"GKW": fine}, ["eps", "nu"], lambda d, i, c: d["x"][i])
    assert "relative change 0.5" in lines[0]
    rows = [Score("GKW", "a", 1.0104, 1, 0.01), Score("gyaradax", "a", 1.0101, 1, 0.01),
            Score("GKW", "b", None, 1, 0.01)]
    report = summary({"test": rows})
    assert "0.030 percentage points" in report and "GKW | 0 | 1 | 1" in report


def test_underresolved_fits_stay_incomplete():
    t = np.arange(10.)
    assert np.isnan(cm.fit_residual(t, t, 40, 75))
    assert np.isnan(cm.fit_oscillation(t, np.ones_like(t), 0, 9)).all()
    assert np.isnan(cm.fit_oscillation(t, t, 0, 3, m=4)).all()
