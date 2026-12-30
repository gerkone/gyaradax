"""Analytic discrete-velocity checks, independent of archived simulations."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from gyaradax.core.params import SBP_DISP
from verification import checkerboard as cb
from verification import operators
from verification.checkerboard_theory import VOLUME_FORMS, Chain, Polarizations, growing_roots
from verification.operators import Collocated
from verification.sbp_slab import check, recurrence

pytestmark = pytest.mark.verification

OPERATORS = [
    ("sbp_4_2_linked", "curvature"),
    ("sbp_4_2_linked", "upwind"),
    ("native", "curvature"),
]


def _dispersion_failures(*modes):
    return {
        f"CB7 {comparison} {observable} {mode}"
        for mode in modes
        for comparison in ("spatial", "continuum_combined")
        for observable in ("omega", "gamma", "electron_charge")
    }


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


@pytest.mark.parametrize("closure", ["sbp_4_2_linked", "native"])
@pytest.mark.parametrize("ns", [16, 17, 32, 33])
def test_checkerboard_diagnostics(ns, closure):
    chain = Chain(ns, closure=closure)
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
@pytest.mark.parametrize(
    "closure,method,strength", [(*x, 0.2) for x in OPERATORS if x[1] != "upwind"]
)
def test_driven_checkerboard(closure, method, strength):
    control = cb.driven(Collocated(closure, method), 16)
    assert control["trace_error"] < 1e-10
    assert control["net_gamma"] > 0
    assert control["g"]["null"] == pytest.approx(1)
    damped = cb.driven(Collocated(closure, method, strength), 16)
    assert damped["net_gamma"] < 0 and damped["energy_gain"] < 1
    assert all(cb.assess([damped], strength).values())
    # half the strength slows the growth on 16 cells but does not stop it
    weak = cb.driven(Collocated(closure, method, strength / 2), 16)
    assert damped["net_gamma"] < weak["net_gamma"] < control["net_gamma"]
    checks = cb.assess([weak], strength / 2)
    assert not checks.pop("absolute suppression")
    assert all(checks.values())
    for key in ("gamma", "omega"):
        assert control["physical"][key] == pytest.approx(control[key + "_ref"], rel=0.01)
        assert damped["physical"][key] == pytest.approx(control["physical"][key], rel=1e-10)


@pytest.mark.slow
@pytest.mark.parametrize(
    "closure,method,packets", [("sbp_4_2_linked", "upwind", 4), ("native", "curvature", 0)]
)
def test_checkerboard_slab_refinement(closure, method, packets):
    results = [cb.suite(Collocated(closure, method, 0.1), n) for n in (17, 33)]
    for report in results:
        failed = {k for k, passed in report["checks"].items() if not passed}
        assert failed == _dispersion_failures("edge")
        rows = report["rows"]
        assert sum(r["case"] == "CB2" for r in rows) == 4
        assert sum(r["case"] == "CB4" for r in rows) == 8
        assert sum(r["case"] == "CB5" for r in rows) == packets
    assert all(cb.refinement(*results).values())


@pytest.mark.parametrize("closure,method", OPERATORS)
def test_checkerboard_even_slab(closure, method):
    rows = cb.slab_cases(Collocated(closure, method, 0.1), 16)
    assert all(cb.assess(rows, 0.1).values())
    assert rows[0]["balance"] < 1e-11
    for row in rows:
        if row["case"] == "CB2":
            assert row["seed"]["null"] == pytest.approx(1)
            assert 0 < row["energy"] < 1
            if method == "upwind":
                assert row["other_peak"] < 1e-20
            else:
                assert row["other_peak"] > 1e-10


def test_checkerboard_detects_damping_error():
    operator = Collocated(damping="upwind", strength=SBP_DISP)
    chain, waves = operator.chain(32), Polarizations()
    central, total, _ = cb._probe(operator, chain, waves)
    for scale, passes in ((1.0, True), (1 + 1e-6, False)):
        rate = central + scale * (total - central)
        row = cb._spectrum(chain, waves, central, rate, operator.form, SBP_DISP)
        checks = cb.assess([row], SBP_DISP)
        assert all(checks[f"projected damping {c}"] == passes for c in waves.c)


@pytest.mark.parametrize(
    "closure,method,closed",
    [(*x, closed) for x in OPERATORS for closed in (True, False) if closed or x[0] != "native"],
)
def test_checkerboard_linked_pair(closure, method, closed):
    rows = cb.slab_cases(Collocated(closure, method, 0.1), 16, 2, closed)
    checks = cb.assess(rows, 0.1)
    assert all(checks.values()), checks
    assert sum(r["case"] == ("CB4" if closed else "CB5") for r in rows) == 4


def test_checkerboard_reports_failures(monkeypatch, capsys):
    def unresolved(*args, **kwargs):
        raise FloatingPointError("nonfinite")

    monkeypatch.setattr(cb, "driven", unresolved)
    monkeypatch.setattr("sys.argv", ["checkerboard", "--ns", "16", "17", "32", "--cases", "CB1"])
    assert cb.main() == 1
    reports = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["ns"] for r in reports] == [16, 17, 32]
    assert not any(r["checks"]["resolved driven"] for r in reports if r["ns"] % 2 == 0)
    assert reports[1]["checks"] == {} and "CB1" in reports[1]["skipped"]


@pytest.mark.parametrize("closure,method", OPERATORS)
def test_checkerboard_kinetic_cases(closure, method):
    result = cb.suite(Collocated(closure, method, 0.1), 16, cases=("CB6", "CB7", "CB8", "CB9"))
    failed = {k for k, passed in result["checks"].items() if not passed}
    # raw damping of f can add energy when the species speeds differ
    if closure == "native":
        assert "CB6 energy" in failed
        failed = {k for k in failed if " energy" not in k}
    assert failed == _dispersion_failures("null", "edge")
    rows = result["rows"]
    (separation,) = [r for r in rows if r["case"] == "CB6"]
    if closure == "native":
        assert separation["peak_charge"] == pytest.approx(0.8 * 5 ** (-0.25))
        assert separation["peak_energy_gain"] > 1
    else:
        assert separation["peak_energy_gain"] <= 1 + 1e-10
    modes = {r["mode"]: r for r in rows if r["case"] == "CB7"}
    assert modes["null"]["kpar_effective"] == 0
    assert modes["null"]["kpar_physical"] == pytest.approx(0.16)
    assert modes["edge"]["harmonic"] == 7
    assert modes["null"]["gamma"] == pytest.approx(modes["constant"]["gamma"])
    assert modes["edge"]["high"] > 0.9 and modes["resolved"]["high"] < 0.01
    triads = {r["parents"]: r["zonal"] for r in rows if r["case"] == "CB8"}
    assert triads["mixed"]["null"] == pytest.approx(1)
    assert triads["smooth"]["high"] < 1e-24
    assert triads["pair"]["null"] < 1e-24
    assert [r["q"] for r in rows if r["case"] == "CB9"] == [1, 4]


def test_checkerboard_kinetic_odd_and_equal_masses():
    control = cb.suite(
        Collocated(), 17, cases=("CB6", "CB7", "CB8", "CB9"), me=1.0, kperp=0.2, shear=0.0
    )
    failed = {k for k, passed in control["checks"].items() if not passed}
    assert failed == _dispersion_failures("edge")
    edge = next(r for r in control["rows"] if r.get("mode") == "edge")
    assert edge["harmonic"] == 8 and edge["kpar_physical"] == pytest.approx(0.8)
    assert control["rows"][0]["peak_charge"] < 1e-10
    assert not any(row.get("mode") == "null" for row in control["rows"])
    pair = next(r for r in control["rows"] if r.get("parents") == "pair")
    assert pair["zonal"]["high"] < 1e-24
    assert pair["zonal"]["chi6"] == pytest.approx(np.sin(np.pi / 17) ** 6)


def test_checkerboard_transit_roundoff():
    def report(ns, error):
        row = {"case": "CB4", "blocks": 1, "c": 1, "transit_error": error}
        row.update({name: {"high": 0.0} for name in ("g", "phi", "apar")})
        return {"ns": ns, "rows": [row]}

    coarse = report(16, 1e-14)
    assert all(cb.refinement(coarse, report(32, 1e-13)).values())
    assert not all(cb.refinement(coarse, report(32, 1e-11)).values())


def test_checkerboard_growing_edge():
    from verification import wave_theory
    from verification.checkerboard_theory import growing_drift

    me = 0.000272
    point = wave_theory.model("K7", k=0.25)
    point = replace(point, adiabatic=0.0, species=(*point.species, (me, -1, 1, 1, 0, 0)))
    kpar = 0.1 * np.sqrt(me) * 18
    count, root, electron = growing_drift(point, kpar)
    assert count == 1
    assert root == pytest.approx(0.978434577 + 0.475829749j)
    assert electron == pytest.approx(-0.33575871 - 0.40746531j)


def test_checkerboard_contour_near_floor():
    from verification import kinetic_checkerboard as kc
    from verification import wave_theory

    p = wave_theory.model("K7", k=0.25)
    p = replace(p, adiabatic=0.0, species=(*p.species, (0.04, -1, 1, 1, 0, 0)))
    edge = kc._continuum(p, 0.32)
    assert edge["count"] == 1
    assert edge["gamma"] == pytest.approx(0.04134376094)
    stable = kc._continuum(p, 0.4)
    assert stable == {"count": 0, "floor": 0.04}
    row = {"case": "CB7", "mode": "edge", "high": 1, "errors": {}, "continuum_physical": stable}
    for gamma in (0.03, 0.04, 0.05):
        branch = {"gamma": gamma, "omega": 1.0, "electron_charge": [1.0, 0.0]}
        row.update(
            branch,
            gaussian_effective={"unresolved": "no isolated root"},
            physical=branch,
            gaussian_physical={**branch, "gamma": 0.0907},
            continuum_effective=stable,
        )
        assert all(cb.assess([row], 0).values()) == (gamma < 0.04)


def test_checkerboard_competing_roots():
    # prescribe two unstable conjugate pairs through partial fractions
    poles = np.array([-3.0, -1.0, 1.0, 3.0])
    expected = np.array([1.0 + 0.5j, -1.0 + 0.4j])
    residues = np.array(
        [-np.prod(abs(p - expected) ** 2) / np.prod(p - poles[poles != p]) for p in poles]
    )
    np.testing.assert_allclose(growing_roots(poles, residues), expected, atol=1e-12, rtol=0)
    with pytest.raises(ValueError, match="No growing root"):
        growing_roots(poles, abs(residues))


def test_checkerboard_physical_dispersion(monkeypatch, capsys):
    args = ["checkerboard", "--ns", "32", "--cases", "CB7", "--me", "0.0002724486"]
    monkeypatch.setattr("sys.argv", args)
    assert cb.main() == 1
    report = json.loads(capsys.readouterr().out)
    failed = {k for k, passed in report["checks"].items() if not passed}
    assert failed == _dispersion_failures("null", "edge")
    modes = {r["mode"]: r for r in report["rows"]}
    null = modes["null"]
    assert null["gamma"] == pytest.approx(modes["constant"]["gamma"])
    assert null["harmonic"] == 16
    assert null["physical"]["gamma"] == pytest.approx(0.42367, abs=1e-5)
    assert null["physical"]["omega"] == pytest.approx(1.07330, abs=1e-5)
    assert abs(complex(*null["physical"]["electron_charge"])) == pytest.approx(0.4714, abs=1e-4)
    assert null["continuum_physical"]["gamma"] == pytest.approx(0.424390573)
    assert null["gaussian_physical"]["gamma"] == pytest.approx(0.42438, abs=1e-5)


def test_checkerboard_velocity_grid(monkeypatch, capsys):
    args = ["checkerboard", "--ns", "12", "--cases", "CB7", "--nvpar", "24", "--nmu", "16"]
    monkeypatch.setattr("sys.argv", args)
    assert cb.main() == 1
    rows = json.loads(capsys.readouterr().out)["rows"]
    assert rows and all((r["grid"]["nvpar"], r["grid"]["nmu"]) == (24, 16) for r in rows)
    assert all(r["errors"]["eigenpair"] < 1e-10 for r in rows)


def test_checkerboard_kinetic_failure(monkeypatch):
    def invalid(*args):
        return {"case": "CB6", "peak_phi": np.nan}

    monkeypatch.setattr(cb.kinetic, "separation", invalid)
    result = cb.suite(Collocated(strength=0.1), 16, cases=("CB6",))
    assert result["checks"] == {"resolved CB6": False}
    for case in ("CB6", "CB8", "CB9"):
        assert not all(cb.assess([{"case": case, "errors": {"field": 1e-5}}], 0.1).values())


def test_checkerboard_nonfinite_transfer(monkeypatch):
    ops = SimpleNamespace(
        compute_fields=lambda u, g, p: (u[0, 0, 0] * np.nan,),
        nonlinear_term_iii=lambda u, phi: u * np.nan,
    )
    monkeypatch.setattr(operators, "create_ops", lambda *args: ops)
    result = cb.suite(Collocated(strength=0.1), 16, cases=("CB8",))
    assert result["checks"] == {"resolved CB8": False}


def test_checkerboard_rejects_mismatched_volume(monkeypatch):
    form = VOLUME_FORMS["curvature"]
    wrong = replace(form, electrostatic=lambda *args: 1.01 * form.electrostatic(*args))
    monkeypatch.setitem(VOLUME_FORMS, "curvature", wrong)
    checks = cb.suite(Collocated(strength=0.1), 12, cases=("CB6",))["checks"]
    assert checks["CB6 central"] and checks["CB6 field"]
    assert not checks["CB6 damping"]


def test_mirror_band_power():
    from verification import orbit_run, orbit_theory

    meta = orbit_run.configuration("M1", ns=16, nvpar=8)
    t = np.array([0.0, 1.0])
    ref = orbit_theory.exact(meta, t)
    y = ref.copy()
    y[1] += (-1.0) ** np.arange(16) * np.linalg.norm(ref[0]) / np.sqrt(ref[0].size)
    rows = {k: v for k, _, v in orbit_theory.mirror_results({"meta": meta, "t": t, "y": y}, ref)}
    assert rows["upper_band_error_power"] == pytest.approx(1.0)
    # identical initial maxima must not mask a later loss of physical band power
    initial = (-1.0) ** np.arange(16) * np.ones_like(ref)
    target = initial.copy()
    target[1] *= 0.5
    initial[1] = 0
    data = {"meta": meta, "t": t, "y": initial}
    key, expected, actual = next(orbit_theory.mirror_results(data, target))
    assert key == "upper_band_power"
    assert expected == pytest.approx(0.25)
    assert actual == 0
