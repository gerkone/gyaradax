"""Independent traces test the same scoring path as the notebook caches."""

import json

import numpy as np
import pytest

from verification import theory as th


def scored(case, **data):
    rows = list(th.score(case, data))
    json.dumps(rows, allow_nan=False)
    return rows


@pytest.mark.parametrize(
    "case, omega, gamma",
    [
        ("K1", 1.44373917, -0.60488613),
        ("E1", 66.26901843, -14.12715247),
    ],
)
def test_wave_units_and_signed_damping(case, omega, gamma):
    if case == "K1":
        kp = 20.0
        t = np.arange(0, 1, 0.0025)
        coords = dict(kx=[0.1])
    else:
        kp = 1.0
        t = np.arange(0, 0.8, 0.002)
        coords = dict(kde=[1.0])
    meta = dict(kpar=[kp], beta=th.em.ME, me=th.em.ME)
    y = np.exp(gamma * kp * t) * (np.cos(omega * kp * t) + 0.002 * np.cos(omega * kp * t * 1.7))
    rows = scored(case, meta=meta, t=t, y=y[None], **coords)
    assert [r["observable"] for r in rows] == ["omega", "gamma"]
    np.testing.assert_allclose([r["reference"] for r in rows], [omega, gamma], atol=1e-8)
    assert max(r["absolute_error"] for r in rows) < 1e-7


@pytest.mark.parametrize(
    "case, coord, methods",
    [
        ("Z1", dict(eps=[0.1]), ["residual_long", "residual_orbit"]),
        ("Z2", dict(kx=[0.1]), ["residual_orbit"]),
        ("Z3", dict(kappa=[2.0]), ["residual_shaping"]),
        ("Z4", dict(q=[2.0]), ["gam_explicit"] * 2 + ["gam_implicit"] * 2),
    ],
)
def test_zonal_observables(case, coord, methods):
    t = np.arange(0, 80, 0.1)
    y = 0.15 + 0.85 * np.exp(-0.03 * t) * np.cos(1.8 * t)
    meta = dict(code="gyaradax", kx=0.055 if case == "Z4" else 0.025, grid=th.zg.GRIDS["base"])
    rows = scored(case, meta=meta, t=t, y=y[None], **coord)
    assert [r["method"] for r in rows] == methods
    if case == "Z4":
        np.testing.assert_allclose([r["measured"] for r in rows], [1.8, -0.03] * 2)
        np.testing.assert_allclose(
            [r["reference"] for r in rows],
            [1.79962117, -0.00975448, 1.81661263, -0.00993531],
            atol=1e-8,
        )
    else:
        assert rows[0]["measured"] == pytest.approx(0.15)


def test_matching_collision_model():
    t = np.arange(0, 800, 0.5)
    y = th.co.coll_xcd(t * 0.001, 1.4, 0.1)
    meta = dict(q=1.4, background="ii", collisions=th.co.C1_OPS["c1"])
    data = dict(meta=meta, eps=[0.1], nu=[0.001], t=t, y=y[None])
    (row,) = scored("C1", **data)
    assert row["absolute_error"] < 0.001
    meta["collisions"] = th.co.C1_OPS["c1full"]
    with pytest.raises(ValueError, match="pitch"):
        scored("C1", **data)


def test_slowing_and_frozen_origin():
    t = np.arange(0.0, 11.0)
    meta = dict(gamma=0.01, u0=3.0)
    rows = scored("S1", meta=meta, t=t, u=3 - 0.002 * t)
    assert rows[0]["reference"] == pytest.approx(-0.002221245, abs=1e-9)
    assert rows[-1]["inputs"]["t"] == 10
    with pytest.raises(ValueError, match="changing"):
        scored("S1", meta=meta, t=t, u=np.ones_like(t))


def test_invariants_require_evolution():
    data = {"meta": {}}
    for op in th.co.S2_OPS:
        data[op + "_mom"] = np.ones((3, 3))
        data[op + "_dist"] = np.array([1.0, 0.8, 0.2])
    with pytest.raises(ValueError, match="relaxation"):
        scored("S2", **data)
    data["pitch_mom"][1, 1] = 0.5
    data["conserving_mom"][1, 2] += 0.01
    rows = scored("S2", **data)
    assert len(rows) == 6
    assert rows[-1]["absolute_error"] == pytest.approx(0.01)


def test_invalid_reference_and_trace():
    with pytest.raises(ValueError, match="Unresolved dispersion root"):
        th.cm.dispersion_zero(lambda x: np.ones_like(x), [1.0, 1.0])
    y = np.ones((1, 200))
    y[0, 100] = np.nan
    with pytest.raises(ValueError, match="invalid samples"):
        scored("K1", t=np.arange(200), y=y, meta={"q": 1}, kx=[0.1])


def test_registered_limits_and_decisions():
    from verification.decision import decide
    from verification.study import CASES, selection

    limits = {
        "P1": 0.015,
        "P2": 0.07,
        "P3": 0.12,
        "P4": 0.06,
        "P4-slow": 0.06,
        "D1": 1e-8,
        "D2": 1e-7,
        "D3": 0.02,
        "M1": 0.01,
        "M2": 0.16,
        "M4": 0.16,
        "M3a": 0.06,
        "M3b": 1.5,
        "M3d": 0.8,
        "T1": 0.68,
    }
    assert {k: v.limits["max_relative_l2"] for k, v in CASES.items() if k != "K4"} == limits
    assert CASES["K4"].limits == dict(omega=0.02, gamma=0.01, relative_L2_0=0.2)
    assert CASES["M3d"].limits["refined_moment_error"] == 0.005
    for case in CASES.values():
        rows = [dict(observable=k, absolute_error=0.0) for k in case.limits]
        if case.name == "M3b":
            rows += [
                dict(observable=k, absolute_error=0.2)
                for k in ("first_sample_leakage", "separatrix_leakage")
            ]
            assert decide(case, rows)["status"] == "pass"
            rows[-2]["absolute_error"] = 0.0
            assert decide(case, rows)["status"] == "fail"
            rows[-2]["absolute_error"] = 0.2
        if case.name == "T1":
            rows.append(dict(observable="return_peak_resolved", measured=0, absolute_error=1))
            assert decide(case, rows)["status"] == "missing"
            rows[-1].update(measured=1, absolute_error=0)
        assert decide(case, rows)["status"] == "pass"
        rows[0]["absolute_error"] = case.limits[rows[0]["observable"]]
        assert decide(case, rows)["status"] == "fail"
    for family, name in (
        ("suite", "native/P1"),
        ("separatrix", "sbp_4_2_linked/M3a_s64"),
        ("wave", "K4/s24-upwind0.1"),
    ):
        assert decide(selection(family)[name], rows)["status"] == "diagnostic"


def test_study_replay_and_integrity(tmp_path, monkeypatch, capsys):
    from verification import study, study_io
    from verification.orbit_run import configuration

    case = study.CASES["D1"]
    version = study_io.revision()
    monkeypatch.setattr(study_io, "revision", lambda: version)
    args = [str(tmp_path), "--case", case.name]
    with pytest.raises(SystemExit, match="1"):
        study.main(["summary", *args])
    assert "D1 missing" in capsys.readouterr().out

    meta = configuration(case.model, **{k: v for k, v in case.options.items() if k != "substeps"})
    t = np.linspace(0, th.ot.duration(meta), 17)
    meta.update(precision="fp64", substeps=6, samples=16, dt=t[1] / 6)
    d = dict(meta=meta, t=t, y=th.ot.exact(meta, t).copy(), leakage=np.zeros((len(t), 3)))
    sparse = {k: v[::2] for k, v in d.items() if k != "meta"}
    sparse["meta"] = dict(meta, samples=8, dt=2 * meta["dt"])
    study_io.save(tmp_path, case, sparse, version)
    with pytest.raises(ValueError, match="unexpected orbit inputs"):
        study_io.execute(tmp_path, case, "summary")
    study_io.save(tmp_path, case, d, version)
    study.main(["re-score", *args])
    path = tmp_path / "D1.json"
    assert json.loads(path.read_text())["status"] == "pass"
    from dataclasses import replace

    revised = dict(version, commit="docs-only", verification="new scorer")
    stricter = replace(case, limits=dict(case.limits, curvature=0))
    report = study_io.execute(tmp_path, stricter, "re-score", version=revised)
    assert report["status"] == "fail"
    assert report["limits"] == stricter.limits and report["revision"] == revised
    with pytest.raises(ValueError, match="stale"):
        study_io.load(tmp_path, case, dict(version, experiments="changed"))
    d["y"][-1] *= 2
    study_io.save(tmp_path, case, d, version)
    with pytest.raises(SystemExit, match="1"):
        study.main(["summary", *args])
    assert "D1 fail" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="1"):
        study.main(["re-score", *args])
    record = json.loads(path.read_text())
    assert record["status"] == "fail" and record["results"]
    with pytest.raises(ValueError, match="stale"):
        study_io.load(tmp_path, case, dict(version, gyaradax="changed"))
    manifest = tmp_path / "D1.run.json"
    original = manifest.read_text()
    manifest.write_text("null")
    with pytest.raises(ValueError, match="invalid run manifest"):
        study_io.load(tmp_path, case, version)
    changed = json.loads(original)
    changed["resolved"]["dt"] *= 2
    manifest.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="resolved inputs"):
        study_io.load(tmp_path, case, version)
    manifest.write_text(original)
    trace = tmp_path / "D1.npz"
    trace.write_bytes(trace.read_bytes()[:-1])
    with pytest.raises(ValueError, match="checksum"):
        study_io.load(tmp_path, case, version)
    trace.unlink()
    with pytest.raises(SystemExit, match="1"):
        study.main(["summary", *args])
    assert "D1 missing" in capsys.readouterr().out


def test_passing_orbit_uses_transit_period():
    from verification.decision import orbit_case

    case = orbit_case("T1", {"geometry": "miller", "pitch": 1.05, "substeps": 54}, 0.68)
    assert case.limits["transit_period"] > 0
    assert "bounce_period" not in case.limits
