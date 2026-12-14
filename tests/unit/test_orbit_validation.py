"""Independent orbit identities, planned controls and synthetic trace integrity."""

import json

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from verification import orbit_theory as ot
from verification import theory
from verification.orbit_run import configuration, run


def errors(case, data):
    rows = list(theory.score(case, data))
    json.dumps(rows, allow_nan=False)
    return {row["observable"]: row["absolute_error"] for row in rows}


@pytest.mark.parametrize("case", ["T1", "M3"])
@pytest.mark.parametrize("pitch", [0.55, 0.95, 1.05, 1.5])
def test_orbit_quadrature(case, pitch):
    options = {"variant": "M3c"} if case == "M3" else {}
    meta = configuration(case, pitch=pitch, **options)
    v0, turn, period, phase = ot.orbit(meta)

    def rhs(t, state):
        s, v, _ = state
        b, f, db, drift = ot.well(meta)(s)
        return f * v, -ot.MU * f * db, drift * (v * v + ot.MU * b)

    sol = solve_ivp(
        rhs,
        (0, period),
        [0, v0, 0],
        method="DOP853",
        rtol=1e-11,
        atol=1e-12,
        t_eval=[period / 4, period],
    )
    np.testing.assert_allclose(sol.y[:, -1], [int(pitch > 1), v0, phase], atol=2e-8)
    if pitch < 1:
        np.testing.assert_allclose(sol.y[:2, 0], [turn, 0], atol=2e-8)


@pytest.mark.parametrize("drift", ot.DRIFTS)
def test_drift_moment(drift):
    from numpy.polynomial.hermite import hermgauss
    from numpy.polynomial.laguerre import laggauss

    a, b = ot.DRIFTS[drift]
    v, w = hermgauss(100)
    perp2, z = laggauss(64)
    t = np.linspace(0, 2, 11)
    value = (np.exp(-1j * np.outer(t, a * v * v)) @ w) * (
        np.exp(-0.5j * np.outer(t, b * perp2)) @ z
    )
    np.testing.assert_allclose(value / np.sqrt(np.pi), ot.density(t, a, b), atol=1e-10)


@pytest.mark.parametrize("case", ot.CASES)
def test_exact_trace(case):
    m = configuration(case, ns=32, nvpar=96) if case in ("M3", "T1") else configuration(case)
    t = np.linspace(0, ot.duration(m), 41)
    m.update(samples=40, dt=t[1], substeps=1)
    y = ot.exact(m, t)
    d = {"meta": m, "t": t, "y": y}
    if case == "P4":
        _, vec, phi, apar = ot.mode(m)
        d.update(y=y[:, None] * vec.reshape(1, -1, 1), phi=y * phi, apar=y * apar)
    else:
        d.update(leakage=np.zeros((len(t), 3)))
    if case in ("D2", "P1"):
        d.update(weights=np.broadcast_to(np.sqrt(ot.grid(m)[2]), (m["nvpar"], m["nmu"])))
    err = errors(case, d)
    assert err["max_relative_l2"] < 1e-13
    if case == "T1":
        assert err["separatrix_leakage"] == 0
        assert err["bounce_period"] < 0.02 * ot.orbit(m)[2]
    if case == "P4":
        assert err["opposite_wave_norm"] < 1e-12
        assert err["residual_energy_fraction"] == 0
    with pytest.raises(ValueError, match="inconsistent"):
        errors(case, dict(d, t=np.zeros_like(t)))
    d["y"] = np.zeros_like(y)
    with pytest.raises(ValueError, match="initial distribution"):
        errors(case, d)


@pytest.mark.parametrize("branch", ["fast", "slow"])
@pytest.mark.parametrize("direction", [-1, 1])
def test_signed_packet_flux(branch, direction):
    m = configuration("P4", ns=128, branch=branch, direction=direction)
    t = np.linspace(0, ot.duration(m), 129)
    m.update(samples=128, dt=t[1], substeps=1)
    ref = ot.exact(m, t)
    _, g, phi, apar = ot.mode(m)
    _, back, back_phi, back_apar = ot.mode(dict(m, direction=-direction))
    # Reflect half the amplitude at the outlet. At equal speed this
    # subtracts one quarter of the incident energy from the signed flux.
    x = (np.arange(2 * m["ns"]) + 0.5) / m["ns"]
    start = 4 - x - 2 * t[:, None] / t[-1]
    reflected = 0.5j * np.where(start <= 2, ot.packet(start - 0.5), 0)
    data = dict(
        meta=m,
        t=t,
        y=g.reshape(-1, 1) * ref[:, None] + back.reshape(-1, 1) * reflected[:, None],
        phi=phi * ref + back_phi * reflected,
        apar=apar * ref + back_apar * reflected,
    )
    rows = {r["observable"]: r["measured"] for r in theory.score("P4", data)}
    assert rows["incident_mode_outflow_fraction"] == pytest.approx(1, abs=1e-4)
    assert rows["net_outflow_fraction"] == pytest.approx(0.75, abs=1e-4)
    assert rows["residual_energy_fraction"] == pytest.approx(0.25, abs=1e-4)
    assert abs(rows["energy_balance_defect"]) < 1e-4


def test_options():
    for case, kwargs in [
        ("M3", {"variant": "M3c", "pitch": 1}),
        ("M3", {"variant": "M3c", "pitch": 0.98}),
        ("M3", {"pitch": 0.95}),
        ("M3", {"variant": "M3a", "pitch": 0.9}),
        ("M3", {"variant": "M3b", "pitch": 1.02}),
        ("M3", {"variant": "M3d", "vpmax": 1.1}),
        ("M3", {"variant": "unknown"}),
        ("P2", {"nmu": 2}),
        ("D1", {"iy": 2}),
        ("P1", {"harmonic": 18}),
        ("P3", {"blocks": 1}),
        ("M1", {"nmu": 8}),
    ]:
        with pytest.raises(ValueError):
            configuration(case, **kwargs)
    for case, samples in [("P4", 0), ("P3", -1), ("M1", 8)]:
        with pytest.raises(ValueError, match="samples_per_block"):
            run(case, samples_per_block=samples)


def test_refinement_axes():
    from verification.orbit_scan import plan

    for case in ot.CASES:
        for closure in ("native", "sbp_4_2_linked"):
            points = dict(plan(case, closure, 160))
            for name, options in points.items():
                m = configuration(case, **{k: v for k, v in options.items() if k != "substeps"})
                if name.startswith("box"):
                    assert m["vpmax"] / m["nvpar"] == 2.5 / 64
                if not name.startswith("time"):
                    assert options["substeps"] == 160


def test_suite_plan():
    from verification.orbit_scan import suite

    points = list(suite())
    assert [c for c, name, _ in points if c == name] == list(ot.CASES)
    assert len({name for _, name, _ in points}) == len(points)
    for case, _, opts in points:
        grid = dict(opts)
        assert grid.pop("substeps") > 0
        m = configuration(case, **grid)
        assert m["disp_par"] == 0
        if case == "M4":
            assert m["vpmax"] / m["nvpar"] == 2.5 / 128
    assert [opts["variant"] for case, _, opts in points if case == "M3"] == ["M3d"]
    assert configuration("M3")["variant"] == "M3d"


def test_matched_report(tmp_path, monkeypatch):
    from verification import orbit_scan

    def campaign():
        yield "M3", "M3", dict(variant="M3c")

    reports = {}
    monkeypatch.setattr(
        orbit_scan.study_io, "execute", lambda root, job, *a, **kw: reports[job.name]
    )
    for closure in orbit_scan.CLOSURES:
        row = dict(reference=0.0, measured=0.1)
        data = dict(
            meta=configuration("M3", variant="M3c", closure=closure) | dict(dt=0.01),
            results=[
                dict(observable="max_relative_l2", **row),
                dict(observable="return_peak_resolved", reference=1, measured=0),
                dict(observable="bounce_period", reference=2, measured=2.1),
                dict(observable="phi_max", reference=0, measured=float(closure == "native")),
                dict(observable="ion_sum_max", reference=0, measured=0),
                dict(observable="electron_max", reference=0, measured=0),
            ],
        )
        reports[f"{closure}/M3"] = data
    orbit_scan.comparison(tmp_path, campaign)
    report = (tmp_path / "comparison.md").read_text()
    assert "unresolved | unresolved" in report
    assert "M3 (native)" in report and "M3 (sbp_4_2_linked)" not in report
    data["meta"]["dt"] *= 2
    with pytest.raises(ValueError, match="Unmatched runs"):
        orbit_scan.comparison(tmp_path, campaign)


@pytest.mark.parametrize("variant", ["M3b", "M3c"])
@pytest.mark.parametrize("pitch", [0.95, 1.05])
def test_reject_underresolved_packet(variant, pitch):
    with pytest.raises(ValueError, match="velocity intervals"):
        configuration("M3", variant=variant, pitch=pitch, ns=128, nvpar=256, vpmax=2.5)
    meta = configuration("M3", variant=variant, pitch=pitch)
    meta.update(ns=128, nvpar=256, vpmax=2.5, samples=40, substeps=1)
    t = np.linspace(0, ot.duration(meta), 41)
    meta["dt"] = t[1]
    with pytest.raises(ValueError, match="velocity intervals"):
        errors("M3", dict(meta=meta, t=t, y=np.zeros((41, 256, 128))))


def test_separatrix_plan():
    from verification.orbit_scan import separatrix

    points = list(separatrix())
    assert len({name for _, name, _ in points}) == len(points) == 16
    groups = {v: [] for v in ot.M3_VARIANTS}
    for case, _, opts in points:
        m = configuration(case, **{k: v for k, v in opts.items() if k != "substeps"})
        groups[m["variant"]].append(m)
    fixed = groups["M3b"]
    assert {m["pitch"] for m in fixed} == {0.8, 0.9, 0.95, 1.05, 1.1, 1.2}
    assert len({(m["ns"], m["nvpar"], ot.duration(m)) for m in fixed}) == 1
    for m in fixed:
        assert ot.shell_parameters(m)[1] == 0.05
        s, v, _ = ot.grid(m)
        invariant = v[:, None] ** 2 + np.sin(np.pi * s) ** 2
        y = ot.exact(m, np.array([0.0]))[0]
        assert np.any(y)
        assert not np.any(y[(invariant - 1) * (m["pitch"] - 1) <= 0])
    for pitch in (0.95, 1.05):
        group = [m for m in groups["M3c"] if m["pitch"] == pitch]
        spans = [m["midplane_support_intervals"] for m in group]
        np.testing.assert_allclose(spans, [8, 16, 32], rtol=0.1)
        assert all(ot.shell_parameters(m) == (pitch, 0.05) for m in group)
        assert len({(m["vpmax"], m["ns"] / m["nvpar"]) for m in group}) == 1


@pytest.mark.parametrize("variant", ["M3a", "M3d"])
def test_two_sided_mirror(variant):
    m = configuration("M3", variant=variant, ns=24, nvpar=48)
    t = np.linspace(0, ot.duration(m), 41)
    m.update(samples=40, substeps=1, dt=t[1])
    y = ot.exact(m, t).copy()
    s, v, _ = ot.grid(m)
    for i in (32, 34):
        x, u = s[12], v[i]
        invariant = u**2 + np.sin(np.pi * x) ** 2
        assert (invariant < 1) == (i == 32)
        # Independent scalar pendulum in angular coordinates, integrated backwards.
        sol = solve_ivp(
            lambda _, z: [z[1], -(np.pi**2) * np.sin(z[0])],
            (0, -t[-1]),
            [2 * np.pi * x, 2 * np.pi * u],
            t_eval=-t,
            rtol=1e-11,
            atol=1e-12,
        )
        envelope = np.exp(1 - 1 / (1 - ((invariant - 1) / 0.55) ** 2))
        expected = envelope if variant == "M3a" else envelope * np.cos(sol.y[0])
        np.testing.assert_allclose(y[:, i, 12], expected, atol=2e-9)
    d = dict(meta=m, t=t, y=y, leakage=np.zeros((len(t), 3)))
    err = errors("M3", d)
    assert "separatrix_leakage" not in err
    assert err["trapped_power_error"] == err["passing_power_error"] == 0
    y[-1, 32, 12] += 1
    err = errors("M3", d)
    assert err["trapped_power_error"] > 0
    assert err["passing_power_error"] == 0
