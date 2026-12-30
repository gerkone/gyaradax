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
    from verification.cases import decide, regressions

    CASES = {case.name: case for case in regressions()}

    limits = {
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
    assert {k: v.limits["max_relative_l2"] for k, v in CASES.items()} == limits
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


def test_passing_orbit_uses_transit_period():
    from verification.cases import orbit_case

    case = orbit_case("T1", {"geometry": "miller", "pitch": 1.05, "substeps": 54}, 0.68)
    assert case.limits["transit_period"] > 0
    assert "bounce_period" not in case.limits


def test_report_orders_and_status():
    from dataclasses import replace

    from verification.operators import Collocated
    from verification.report import compare, grids, passed, render, report
    from verification.suite import ACCURACY, DIAGNOSTIC, IDENTITY, Case

    def run(operator, grid, physics):
        if grid["n"] == physics.get("fail"):
            raise ValueError("no peak")
        return dict(meta=dict(dt=0.1), n=grid["n"], broken=physics.get("broken", 0.0))

    def score(data):
        values = {"balance": data["broken"], "error": data["n"] ** -4.0, "content": 3.0, "wave": 0}
        return [dict(observable=k, reference=0.0, measured=v) for k, v in values.items()]

    kinds = dict(balance=IDENTITY, error=ACCURACY, content=DIAGNOSTIC, wave=IDENTITY)
    case = Case(
        "X", "?", run, score, {"n": 8, "m": 4}, (("n",),), kinds, claims={"wave": "decoupled waves"}
    )
    good = report(case, Collocated())
    rows = {r["observable"]: r for r in good["series"][0]["observables"]}
    assert passed(good) and rows["error"]["order"] == pytest.approx([4, 4])
    assert rows["error"]["converging"] and "not converging" not in render(good)
    flat = replace(case, score=lambda data: [dict(observable="error", reference=0, measured=0.8)])
    flat = report(flat, Collocated())
    assert passed(flat) and "1 of 1 accuracy errors not converging" in render(flat)
    assert rows["wave"]["kind"] == IDENTITY and "error" not in rows["content"]
    coupled = report(case, Collocated(strength=0.1))["series"][0]["observables"]
    assert next(r["kind"] for r in coupled if r["observable"] == "wave") == ACCURACY
    broken = report(case, Collocated(), physics={"broken": 1e-6})
    assert broken["series"][0]["status"] == "broken identity" and "BROKEN" in render(broken)
    partial = report(case, Collocated(), physics={"fail": 16})
    assert partial["series"][0]["status"] == "unresolved" and "n=16: no peak" in render(partial)
    ratios = {row[2]: row[-1] for row in compare([good], [good])}
    assert ratios == {"error": 1.0, "balance": None, "wave": None}
    assert grids(case, ("n", "m"), [8, 16]) == [{"n": 8, "m": 4}, {"n": 16, "m": 8}]
    for axes, values in ((("x",), None), (("n",), [16, 8]), (("n", "m"), [9])):
        with pytest.raises(ValueError):
            grids(case, axes, values)
