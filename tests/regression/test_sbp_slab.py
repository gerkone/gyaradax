"""Analytic discrete-velocity checks, independent of archived simulations."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import jn_zeros

from gyaradax.core.params import SBP_DISP
from verification import checkerboard as cb
from verification import kinetic_checkerboard as kinetic
from verification import operators, report
from verification.checkerboard_theory import VOLUME_FORMS, Chain, growing_roots
from verification.operators import Collocated
from verification.sbp_slab import recurrence_launch, slab
from verification.suite import ACCURACY, CASES, IDENTITY

pytestmark = pytest.mark.verification

OPERATORS = [
    ("sbp_4_2_linked", "curvature"),
    ("sbp_4_2_linked", "upwind"),
    ("native", "curvature"),
]


def measure(name, operator, ns, **options):
    """Return the measured values, the errors of the identities and the unresolved reason."""
    case = CASES[name]
    physics = {k: options.pop(k) for k in list(options) if k not in case.grid}
    grid = {**case.grid, "ns": ns, **options}
    point = report.measure(case, operator, grid, {**case.physics, **physics})
    pairs = point.get("values", {})
    errors = {k: abs(b - a) for k, (a, b) in pairs.items() if case.kind(k, operator) == IDENTITY}
    return {k: b for k, (_, b) in pairs.items()}, errors, point.get("unresolved")


@pytest.mark.slow
def test_nonlinear_recurrence():
    # the complex sideband profile checks propagation and bracket sign as well as work
    base, errors, _ = measure("recurrence", Collocated(), 36)
    damped, _, _ = measure("recurrence", Collocated(damping="upwind", strength=0.1), 36)
    assert errors["species_difference"] < 1e-11
    for values in (base, damped):
        assert values["half_error"] < 0.005 and values["return_error"] < 0.004
    assert abs(base["energy_loss"]) < 1e-8
    # sixth harmonic moment of the undamped trajectory, averaged in time
    zero = jn_zeros(0, 1)[0]
    moment = zero**2 / 4 + 45 * zero**4 / 64 + 25 * zero**6 / 256
    geom, p = slab(36, kx=1.0, mass_ratio=1.0, sidebands=10)
    period = recurrence_launch(geom, p)[1]
    leading = 0.2 * abs(float(geom["vpgr"][0])) * period * np.pi**6 * moment / 36**5
    assert damped["energy_loss"] == pytest.approx(leading, rel=0.05)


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
@pytest.mark.parametrize("closure", ["sbp_4_2_linked", "native"])
def test_driven_checkerboard(closure):
    runs = [cb.driven(Collocated(closure, strength=x), 16) for x in (0.0, 0.1, 0.2)]
    control, weak, damped = runs
    assert control["trace_error"] < 1e-10
    assert control["g"]["null"] == pytest.approx(1)
    assert max(r["transfer_from_constant"] + r["transfer_to_constant"] for r in runs) < 1e-10
    # half the strength slows the growth on 16 cells but does not stop it
    assert damped["net_gamma"] < 0 < weak["net_gamma"] < control["net_gamma"]
    assert damped["energy_gain"] < 1
    for key in ("gamma", "omega"):
        assert control["physical"][key] == pytest.approx(control[key + "_ref"], rel=0.01)
        assert damped["physical"][key] == pytest.approx(control["physical"][key], rel=1e-10)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["CB4", "CB5"])
def test_checkerboard_refinement(name):
    result = report.report(CASES[name], Collocated(), axes=("ns",), values=(17, 33))
    assert report.passed(result)
    rows = result["series"][0]["observables"]
    orders = [r["order"][0] for r in rows if r["kind"] == ACCURACY and r["order"][0] is not None]
    assert orders and min(orders) > 2


@pytest.mark.parametrize("closure,method", OPERATORS)
@pytest.mark.parametrize("name", ["CB2", "CB3", "CB4"])
def test_checkerboard_slab(name, closure, method):
    operator = Collocated(closure, method, 0.1)
    values, errors, unresolved = measure(name, operator, 16)
    assert unresolved is None and max(errors.values()) < report.ROUNDOFF, errors
    if name == "CB2":
        assert 0 < values["remaining_amplitude"] < 1
        assert ("opposite_waves" in errors) == (method == "upwind")
        assert (values["opposite_waves"] > 1e-5) == (method != "upwind")


def test_checkerboard_detects_damping_error():
    operator = Collocated(damping="upwind", strength=SBP_DISP)
    exact = cb.slab(operator, 32)
    for scale, passes in ((1.0, True), (1 + 1e-6, False)):
        rate = exact.central + scale * (exact.total - exact.central)
        rows = cb.spectrum(replace(exact, total=rate), operator.form, SBP_DISP)
        assert all((row["projected_damping"] < report.ROUNDOFF) == passes for row in rows)


def test_checkerboard_open_pair():
    values, errors, _ = measure("CB5", Collocated(damping="upwind", strength=0.1), 16)
    assert max(errors.values()) < report.ROUNDOFF and values["energy_budget"] < 1e-6
    assert values["carrier_volume_loss"] > values["smooth_volume_loss"] > 0
    assert "open ends" in measure("CB5", Collocated("native"), 16)[2]


def test_checkerboard_reports_failures(monkeypatch, capsys):
    from verification.__main__ import main

    def unresolved(*args, **kwargs):
        raise FloatingPointError("nonfinite evolution")

    monkeypatch.setattr(cb, "_fit", unresolved)
    assert main(["run", "CB1", "--refine", "ns", "--grids", "10", "11"]) == 1
    out = capsys.readouterr().out
    assert "ns=10: nonfinite evolution" in out and "ns=11: An odd grid" in out


@pytest.mark.parametrize("closure,method", OPERATORS)
def test_checkerboard_kinetic_cases(closure, method):
    operator = Collocated(closure, method, 0.1)
    results = {name: measure(name, operator, 16) for name in ("CB6", "CB7", "CB8", "CB9")}
    for name, (_, errors, unresolved) in results.items():
        assert unresolved is None and max(errors.values()) < report.ROUNDOFF, (name, errors)
    separation, modes, triads, _ = (values for values, _, _ in results.values())
    if closure == "native":
        # raw damping of f can add energy when the species speeds differ
        assert "energy_growth" not in results["CB6"][1] and separation["energy_growth"] > 1e-10
        assert separation["peak_charge"] == pytest.approx(0.8 * 5 ** (-0.25))
        assert separation["peak_energy_gain"] > 1
    else:
        assert separation["peak_energy_gain"] <= 1 + 1e-10
    assert modes["null_growth"] == pytest.approx(modes["constant_growth"])
    assert modes["resolved_combined"] < 0.01 < min(modes["null_combined"], modes["edge_combined"])
    assert triads["smooth_upper_band"] < 1e-24 and triads["mixed_upper_band"] > 0.9


def test_checkerboard_kinetic_odd_and_equal_masses():
    separation, errors, _ = measure("CB6", Collocated(strength=0.1), 17, me=1.0, k=0.2)
    assert max(errors.values()) < report.ROUNDOFF and separation["peak_charge"] < 1e-10
    modes, errors, _ = measure("CB7", Collocated(), 17, me=1.0)
    assert max(errors.values()) < report.ROUNDOFF
    assert "edge_growth" in modes and "null_growth" not in modes
    assert measure("CB8", Collocated(), 17)[0]["pair_upper_band"] < 1e-24
    assert max(measure("CB9", Collocated(), 17, shear=0.0)[1].values()) < report.ROUNDOFF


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


def test_checkerboard_contour_near_floor(monkeypatch):
    from verification import kinetic_checkerboard as kc
    from verification import wave_theory

    p = wave_theory.model("K7", k=0.25)
    p = replace(p, adiabatic=0.0, species=(*p.species, (0.04, -1, 1, 1, 0, 0)))
    edge = kc._continuum(p, 0.32)
    assert edge["count"] == 1
    assert edge["gamma"] == pytest.approx(0.04134376094)
    stable = kc._continuum(p, 0.4)
    assert stable == {"count": 0, "floor": 0.04}
    unresolved = {"unresolved": "several contours"}
    for gamma in (0.03, 0.05):
        branch = {"gamma": gamma, "omega": 1.0, "electron_charge": [1.0, 0.0]}
        row = {
            **branch,
            "mode": "edge",
            "high": 1,
            "errors": {},
            "physical": branch,
            "gaussian_physical": unresolved,
            "continuum_effective": unresolved,
            "continuum_physical": stable,
        }
        monkeypatch.setattr(cb.kinetic, "dispersion", lambda *args, row=row: [row])
        rows = {r["observable"]: r for r in cb.kinetic_response(Collocated(), 16, 2, 1, 0.04)}
        excess = rows["edge_combined_excess_growth"]["measured"]
        assert excess == pytest.approx(max(0, gamma - 0.04))
        assert rows["edge_spatial"]["measured"] == 0 and "unresolved" in rows["edge_velocity"]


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


def test_checkerboard_physical_dispersion():
    rows = kinetic.dispersion(Collocated(), 32, 0.0002724486, 32, 64)
    modes = {r["mode"]: r for r in rows}
    null = modes["null"]
    assert null["gamma"] == pytest.approx(modes["constant"]["gamma"])
    assert null["harmonic"] == 16
    assert null["physical"]["gamma"] == pytest.approx(0.42367, abs=1e-5)
    assert null["physical"]["omega"] == pytest.approx(1.07330, abs=1e-5)
    assert abs(complex(*null["physical"]["electron_charge"])) == pytest.approx(0.4714, abs=1e-4)
    assert null["continuum_physical"]["gamma"] == pytest.approx(0.424390573)
    assert null["gaussian_physical"]["gamma"] == pytest.approx(0.42438, abs=1e-5)


def test_checkerboard_velocity_grid():
    coarse, fine = (
        measure("CB7", Collocated(), 12, nvpar=n, nmu=2 * n)[0]["resolved_velocity"]
        for n in (16, 32)
    )
    assert 1.8 < np.log2(coarse / fine) < 2.2


def test_checkerboard_kinetic_failure(monkeypatch):
    row = {"errors": {"field": 1e-5}, "energy_growth": 0.0, "peak_charge": np.nan}
    row.update(peak_phi=1.0, peak_energy_gain=1.0)
    monkeypatch.setattr(cb.kinetic, "separation", lambda *args: row)
    _, errors, unresolved = measure("CB6", Collocated(strength=0.1), 16)
    assert unresolved == "peak_charge: nonfinite" and errors["field"] > report.ROUNDOFF


def test_checkerboard_nonfinite_transfer(monkeypatch):
    ops = SimpleNamespace(
        compute_fields=lambda u, g, p: (u[0, 0, 0] * np.nan,),
        nonlinear_term_iii=lambda u, phi: u * np.nan,
    )
    monkeypatch.setattr(operators, "create_ops", lambda *args: ops)
    assert measure("CB8", Collocated(strength=0.1), 16)[2] == "Nonfinite zonal transfer"


def test_checkerboard_rejects_mismatched_volume(monkeypatch):
    form = VOLUME_FORMS["curvature"]
    wrong = replace(form, electrostatic=lambda *args: 1.01 * form.electrostatic(*args))
    monkeypatch.setitem(VOLUME_FORMS, "curvature", wrong)
    errors = measure("CB6", Collocated(strength=0.1), 12)[1]
    assert max(errors["central_rate"], errors["field"]) < report.ROUNDOFF < errors["damping_rate"]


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
