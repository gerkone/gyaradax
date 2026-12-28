"""Analytic discrete-velocity checks, independent of archived simulations."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from gyaradax.core.params import SBP_DISP
from verification import checkerboard as cb
from verification.checkerboard_theory import VOLUME_FORMS, Chain, Polarizations, growing_roots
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
    control = cb.driven(16, method, 0.0, closure=closure)
    assert control["trace_error"] < 1e-10
    assert control["net_gamma"] > 0
    assert control["g"]["null"] == pytest.approx(1)
    damped = cb.driven(16, method, strength, closure=closure)
    assert damped["net_gamma"] < 0 and damped["energy_gain"] < 1
    assert all(cb.assess([damped], strength).values())
    # half the strength slows the growth on 16 cells but does not stop it
    weak = cb.driven(16, method, strength / 2, closure=closure)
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
    results = [cb.suite(n, method, 0.1, closure=closure) for n in (17, 33)]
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
    rows = cb.slab_cases(Chain(16, closure=closure), method, 0.1)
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
    chain, waves = Chain(32), Polarizations()
    central, total, _ = cb._probe(chain, waves, "upwind", SBP_DISP)
    for scale, passes in ((1.0, True), (1 + 1e-6, False)):
        rate = central + scale * (total - central)
        row = cb._spectrum(chain, waves, central, rate, chain.form("upwind"), SBP_DISP)
        checks = cb.assess([row], SBP_DISP)
        assert all(checks[f"projected damping {c}"] == passes for c in waves.c)


@pytest.mark.parametrize(
    "closure,method,closed",
    [(*x, closed) for x in OPERATORS for closed in (True, False) if closed or x[0] != "native"],
)
def test_checkerboard_linked_pair(closure, method, closed):
    rows = cb.slab_cases(Chain(16, 2, closed, closure), method, 0.1)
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
    result = cb.suite(16, method, 0.1, closure=closure, cases=("CB6", "CB7", "CB8", "CB9"))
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
        17, "curvature", 0.0, cases=("CB6", "CB7", "CB8", "CB9"), me=1.0, kperp=0.2, shear=0.0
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


def test_energy_residual_roundoff():
    from gyaradax.diagnostics.diag import ModeData, mode_residuals

    def observe(x, y):
        return ModeData((x,), (x,), (y,), {})

    x = np.ones(2)
    state = observe(x, x)
    for delta in (np.finfo(float).eps, 1e-4):
        offset = delta * np.array([1.0, -1.0])
        rate = observe(x + offset, x - offset)
        _, errors = mode_residuals(state, rate, (1.0,))
        assert float(errors["energy"]) == (0 if delta < 1e-10 else np.inf)


@pytest.mark.parametrize("tolerance,passed", [(None, None), (0.01, False), (0.1, True)])
def test_step_extended_mode(monkeypatch, tmp_path, tolerance, passed):
    from workflows.comparisons import step_pilot as step

    cfg = step.OmegaConf.create({"grid": {"nkx": 3}, "geometry": {}})
    monkeypatch.setattr(step, "compute_geometry_from_config", lambda c: {"kxmax": 1})
    monkeypatch.setattr(step, "gkparams_from_config", lambda c: None)
    monkeypatch.setattr(step, "prepare_solver", lambda g, p: None)

    def estimate(df):
        assert df.shape == (5, 2)
        return 1j, {"energy": 0.02, "phi": 0.0}

    monkeypatch.setattr(step, "mode_estimator", lambda solver, rate: estimate)
    units = SimpleNamespace(rate=1)
    assert step.check_extended_mode(cfg, np.ones((3, 2)), 5, units, tmp_path, tolerance) is passed
    assert json.loads((tmp_path / "extended-mode.json").read_text())["passed"] is passed


def test_step_default_config_roundtrip(monkeypatch, tmp_path):
    from workflows.comparisons import step_pilot as step

    def save(args):
        _, _, cfg = step.configuration(args)
        step.OmegaConf.save(cfg, args.output / "config.yaml")
        return False, None

    monkeypatch.setattr(step, "run", save)
    assert step.main(["hybrid", str(tmp_path), "--windows", "1"]) == 0
    cfg = step.OmegaConf.load(tmp_path / "config.yaml")
    assert step.gkparams_from_config(cfg).parallel_closure == "sbp_4_2_linked"


@pytest.mark.parametrize("turns,grid", [(65, []), (4, ["--grid", "9", "3", "8", "4"])])
def test_step_invalid_chain_before_setup(monkeypatch, tmp_path, turns, grid):
    from workflows.comparisons import step_pilot as step

    monkeypatch.setattr(step, "prepare_solver", lambda *args: pytest.fail("unexpected setup"))
    path = tmp_path / "pilot"
    with pytest.raises(ValueError, match="--check-turns"):
        step.main(["mtm", str(path), "--windows", "1", "--check-turns", str(turns), *grid])
    assert not path.exists()


def test_step_exit_status(monkeypatch, tmp_path):
    from workflows.comparisons import step_pilot as step

    args = ["hybrid", str(tmp_path), "--windows", "5"]
    required = [*args, "--mode-tolerance", "0.01"]
    wide = [*required, "--check-turns", "5"]

    def incomplete(args):
        assert args.parallel_closure == "sbp_4_2_linked"
        return False, None

    monkeypatch.setattr(step, "run", incomplete)
    assert step.main(args) == 0
    assert step.main(required) == 1
    monkeypatch.setattr(step, "run", lambda args: (True, None))
    assert step.main(required) == 0
    monkeypatch.setattr(step, "run", lambda args: (True, False))
    assert step.main(wide) == 1
    monkeypatch.setattr(step, "run", lambda args: (True, True))
    assert step.main(wide) == 0


def test_mode_residual_detects_magnetic_cancellation():
    from gyaradax.diagnostics.diag import ModeData, mode_residuals
    from workflows.comparisons.step_pilot import mode_window

    def observe(x):
        f = x * np.array([1e-10, 1.0])
        return ModeData((x,), (f,), (f,), {"apar": x[:1], "phi": x[1:]})

    state = observe(np.array([1.0, 0.0]))
    rate = observe(np.array([1j, 1e-5]))
    value, residuals = mode_residuals(state, rate, (1.0,))
    assert complex(value) == pytest.approx(1j)
    assert float(residuals["mixed"]) < 5e-4
    assert float(residuals["energy"]) == pytest.approx(1 / np.sqrt(2))
    assert float(residuals["physical"]) > 0.99
    assert float(residuals["phi"]) == 1
    assert float(residuals["apar"]) == 0
    errors = list(map(float, residuals.values()))
    assert mode_window("mtm", (0, 1), 1j, 1j, errors, 5e-4, 4) == (True, 0)
    assert mode_window("mtm", (0, 1), 1j, 1j, [0], 5e-4, 4) == (True, 5)
    assert mode_window("hybrid", (0, 1), 1j, 1j, [0], 5e-4, 4) == (False, 0)
    assert mode_window("hybrid", (1, 0), 1j, 1.01j, [0], 5e-4, 4) == (True, 0)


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
    result = cb.suite(16, "curvature", 0.1, cases=("CB6",))
    assert result["checks"] == {"resolved CB6": False}
    for case in ("CB6", "CB8", "CB9"):
        assert not all(cb.assess([{"case": case, "errors": {"field": 1e-5}}], 0.1).values())


def test_checkerboard_nonfinite_transfer(monkeypatch):
    ops = SimpleNamespace(
        compute_fields=lambda u, g, p: (u[0, 0, 0] * np.nan,),
        nonlinear_term_iii=lambda u, phi: u * np.nan,
    )
    monkeypatch.setattr(cb.kinetic, "create_ops", lambda *args: ops)
    result = cb.suite(16, "curvature", 0.1, cases=("CB8",))
    assert result["checks"] == {"resolved CB8": False}


def test_checkerboard_rejects_mismatched_volume(monkeypatch):
    form = VOLUME_FORMS["curvature"]
    wrong = replace(form, electrostatic=lambda *args: 1.01 * form.electrostatic(*args))
    monkeypatch.setitem(VOLUME_FORMS, "curvature", wrong)
    checks = cb.suite(12, "curvature", 0.1, cases=("CB6",))["checks"]
    assert checks["CB6 central"] and checks["CB6 field"]
    assert not checks["CB6 damping"]


def test_parallel_winding_and_critical_drive():
    from verification.common import winding
    from verification.parallel import dispersion, response
    from verification.wave_theory import marginal

    box = dispersion.Window()
    w = box.contour(512)
    count, moment = winding(lambda z: (z - 1j) * (z - 1 - 2j) * (z + 1j), w)
    assert count == 2
    assert moment == pytest.approx(1 + 3j, abs=1e-4)
    with pytest.raises(ValueError, match="Singular"):
        winding(lambda z: z - w[0], w)
    with pytest.raises(ValueError, match="Underresolved"):
        winding(lambda z: np.where(z == w[1], -1.0, 1.0), w)
    zeta, _ = marginal(0.5)
    for j in (1, 3):
        slab = response.model("K4", drive=j)
        assert abs(slab.dielectric(j, j * zeta)[0, 0]) < 1e-12
    slab = response.model("K4", drive=1.2)
    count, root = dispersion.continuum(slab, 1, box)
    assert count == 1 and box.contains(root)
    assert dispersion.continuum(slab, 2, box) == (0, None)
    # a real growth threshold with an independently known displacement
    onset = dispersion.boundary(slab, 3, np.array([[-3.0]]), np.eye(1), -0.15, 1.0e-6)
    assert onset["relative_shift"] == pytest.approx(0.050001)
    assert "unresolved" in dispersion.boundary(slab, 3, np.zeros((1, 1)), np.eye(1), -9.0, 1e-6)


@pytest.mark.parametrize("name,n", [("AB", 8), ("K7", 9)])
def test_parallel_blocks(monkeypatch, name, n):
    from verification.parallel import dispersion, harmonics, probe, response

    slab = response.model(name)
    ref = response.Discrete(slab, 10, 2, 4.0)
    op = probe.operator(slab, {"ns": n, "nvpar": 10, "nmu": 2, "vpmax": 4.0}, 0.1, 0.5)
    speed = harmonics.acoustic(ref)
    monkeypatch.setattr(dispersion, "continuum", lambda *_: (0, None))

    def measure(block, j):
        return harmonics.compare(
            ref, block, j, n, 0.1, 0.5, speed, dispersion.Window(), [1 + 0.5j], 0.01
        )

    blocks = dict(probe.blocks(op, ref))
    assert list(blocks) == list(range(n // 2 + 1))
    for j, block in blocks.items():
        row = measure(block, j)
        assert max(row["errors"].values()) < 1e-10
        assert row["checks"]["velocity nonpositive"] and row["checks"]["spatial nonpositive"]
        assert row["spatial"]["charge_source"] < 1.0e-10
        if name == "AB":
            assert row["checks"]["conservative work"]
    assert row["velocity"]["min_rate"] < 0
    assert not row["checks"]["screening velocity"]
    altered = replace(block, conservative=block.conservative + np.eye(len(ref.mass)), leakage=1.0)
    bad = measure(altered, j)
    assert not bad["checks"]["generator"]
    assert not bad["checks"]["leakage"]
    assert not bad["checks"]["forced"]
    assert not bad["checks"]["undamped count"]


def test_parallel_wrapped_zonal_transfer():
    from verification.parallel.triads import triads

    result = triads(8, zonal=True, em=True)
    assert all(result["checks"].values())
    assert len(result["rows"]) == 4 * 9**2
    for row in result["rows"]:
        if row["parents"] == [4, 4] and row["parities"] == [1, 1]:
            assert row["wrapped"]
            assert row["sampled_error"] == pytest.approx(2)
            assert row["galerkin_error"] == pytest.approx(1)
            break
    else:
        pytest.fail("Missing odd-odd Nyquist product")


def test_parallel_transit_refinement():
    from verification.parallel.__main__ import refinement
    from verification.parallel.geometry import transit

    points = [
        transit({"ns": n, "nvpar": 4, "nmu": 2, "vpmax": 3.0}, 0.4, coupled=True) for n in (10, 18)
    ]
    assert all(all(row["checks"].values()) for row in points)
    coarse, fine = points
    coarse["ns"], fine["ns"] = 10, 18
    refinement(coarse, fine, ["error", "upper_error"])
    assert all(fine["checks"].values())


def test_parallel_transit_rejects_wrong_speed(monkeypatch, tmp_path):
    from verification.parallel import __main__ as driver

    def wrong_speed(*args, **kwargs):
        return {"error": 1.0, "upper_error": 0.0, "checks": {"work": True, "field": True}}

    monkeypatch.setattr(driver.geometry, "transit", wrong_speed)
    monkeypatch.setattr("sys.argv", ["parallel", "--out", str(tmp_path), "passive"])
    assert driver.main() == 1
    report = json.loads((tmp_path / "passive-12.json").read_text())
    assert not report["checks"]["transit rate"]


def test_parallel_unresolved_exit(monkeypatch, tmp_path):
    from verification.parallel import __main__ as driver

    def result(args, n, name):
        return {"error": np.nan if n == 8 else 1 / n, "checks": {"field": True}}, ["error"]

    monkeypatch.setattr(driver, "run", result)
    monkeypatch.setattr(
        "sys.argv",
        ["parallel", "--out", str(tmp_path), "--ns", "8", "--ns", "9", "--ns", "10", "passive"],
    )
    assert driver.main() == 1
    reports = [json.loads((tmp_path / f"passive-{n}.json").read_text()) for n in (8, 9, 10)]
    assert [r["status"] for r in reports] == ["fail", "pass", "fail"]
    assert "reason" in reports[0]
    assert reports[2]["from_ns"] == 8
    assert not reports[2]["checks"]["refinement resolved"]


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


def test_cb7_staggered_residual():
    from verification import wave_run, wave_theory
    from verification.checkerboard_theory import charge_response, kinetic_roots
    from verification.staggered import Reference, quadrature
    from verification.staggered.checkerboards import Checkerboards, unpack

    me = 0.000272
    point = wave_theory.model("K7", k=0.25)
    point = replace(point, adiabatic=0.0, species=(*point.species, (me, -1, 1, 1, 0, 0)))
    kpar = 0.1 * np.sqrt(me) * 18
    grid = {"ns": 36, "nvpar": 6, "nmu": 8, "vpmax": 4.0}
    g, p, _ = wave_run.setup(point, grid, "curvature", 0.0, 1, ffun=kpar / (36 * np.pi))
    op = Reference(
        quadrature(g), p, spatial_damping=0.0, velocity_damping=0.0, constrain_origin=False
    )
    v, u, lift, b, polar = charge_response(point.k, me, 6, 8, 4.0, axis_correction=True)
    roots, velocity = kinetic_roots(point, kpar, v, u, b, polar)
    omega = roots[0]
    velocity *= lift
    profile = (-1.0 + 0j) ** np.arange(36)
    x = Checkerboards.lift(velocity, profile)[..., None] * profile
    value, residuals = op.mode_estimate(unpack(x[..., None, None]), 0)
    assert complex(value) == pytest.approx(-1j * omega)
    assert max(map(float, residuals.values())) < 1e-10


def test_staggered_axis_quadrature():
    from verification import wave_run, wave_theory
    from verification.orbit_theory import axis_factors
    from verification.staggered import Reference, quadrature

    point = wave_theory.model("C2", nu=0.1)
    grid = {"ns": 8, "nvpar": 8, "nmu": 16, "vpmax": 4.0}
    raw, p, _ = wave_run.setup(point, grid, "curvature", 0.0, 1)
    p = replace(p, coll_mass_conserve=True, coll_mom_conservation=True, coll_ene_conservation=True)
    g = quadrature(raw)
    np.testing.assert_allclose(g["intmu"] / raw["intmu"], axis_factors(16), rtol=1e-14)
    y = 2 * np.asarray(g["mugr"])
    for power, exact in enumerate((1, 1, 2)):
        assert g["intmu"] @ (y**power * np.exp(-y)) == pytest.approx(np.pi * exact, rel=2e-4)
    with pytest.raises(ValueError, match="corrected"):
        Reference(raw, p, spatial_damping=0.0, velocity_damping=0.0, constrain_origin=False)

    op = Reference(g, p, spatial_damping=0.0, velocity_damping=0.0, constrain_origin=False)
    rng = np.random.default_rng(5)
    state = op.project([rng.normal(size=s) * t.fm for s, t in zip(op.shapes, op.grids)])
    weight = np.outer(op.g["intvp"], g["intmu"])
    v = np.asarray(op.g["vpgr"])[:, None]
    even, odd = (np.asarray(c)[..., 0, 0] for c in op.parts(state)[0]["collisions"])
    for rate, moment in ((even, 1.0), (even, v**2 + y), (odd, v)):
        terms = (weight * moment)[..., None] * rate
        assert abs(terms.sum(axis=(-3, -2))).max() < 1e-12 * abs(terms).sum()


def test_staggered_refinement_exit_status(monkeypatch, tmp_path):
    from verification.staggered import __main__ as driver

    def check(n, *args, **kwargs):
        row = {"case": "CB5", "c": 1, "seeded": False, "energy_error": n / 100}
        return {"ns": n, "checks": {"budget": True}, "rows": [row]}

    monkeypatch.setattr(driver, "checker", check)
    monkeypatch.setattr(
        "sys.argv",
        [
            "staggered",
            "--out",
            str(tmp_path),
            "--ns",
            "16",
            "--ns",
            "17",
            "--ns",
            "32",
            "slab",
        ],
    )
    assert driver.main() == 1
    assert "refinement" not in json.loads((tmp_path / "slab-17.json").read_text())
    report = json.loads((tmp_path / "slab-32.json").read_text())
    assert report["status"] == "fail"
    assert report["refinement"] == {"from_ns": 16, "checks": {"packet c=1": False}}


def test_parallel_resolves_electron_scale_and_small_channels():
    from verification.parallel import dispersion, response

    slab = response.model("K6")
    box = dispersion.Window.for_slab(slab)
    count, root = dispersion.continuum(slab, 1, box)
    assert count == 1 and root.real < -6 and root.imag > 1
    assert dispersion.coverage(np.array([root]), 1, box)[0] == 1
    narrow = dispersion.Window()
    count, excluded = dispersion.coverage(np.array([root]), 1, narrow)
    assert count == 0
    np.testing.assert_array_equal(excluded, [root])
    mixture = response.model("K3")
    assert dispersion.continuum(mixture, 1, dispersion.Window.for_slab(mixture)) == (0, None)
    field = np.array([[0.1, 8.0], [1.0e-3, 1.0]])
    changed = field.copy()
    changed[1, 0] *= 1.25
    assert dispersion.channel_error(changed, field, 1.0) == pytest.approx(0.25)
    assert dispersion.channel_error(np.array([0.0036]), np.array([0.003]), 1.0) == pytest.approx(
        0.2
    )
    assert dispersion.channel_error(np.array([1.0e-15]), np.zeros(1), 1.0) < 1.0e-6


def test_parallel_driven_survey():
    from verification.parallel import dispersion, harmonics, response

    slab = response.model("K4", drive=2.9)
    result = harmonics.survey(
        slab,
        {"ns": 8, "nvpar": 12, "nmu": 4, "vpmax": 4.0},
        0.0,
        0.0,
        dispersion.Window.for_slab(slab),
        [1 + 0.5j],
        0.01,
        1.0e-6,
    )
    rows = result["rows"]
    assert [r["continuum_count"] for r in rows] == [0, 1, 1, 0, 0]
    assert all(r["checks"]["undamped count"] for r in rows)
    first = rows[1]
    assert first["undamped_root_error"].real > 0
    assert not first["checks"]["undamped frequency"]
    assert "undamped polarization" not in first["checks"]
    onset = first["undamped_boundary"]["onset_ratio"]
    assert onset > 1.01
    for row in rows[1:]:
        assert row["undamped_boundary"]["onset_ratio"] == pytest.approx(onset)
        assert not row["checks"]["undamped onset"]
        assert row["drive_ratio"] == pytest.approx(2.9 / row["harmonic"])


def test_parallel_driven_polarization():
    from verification.parallel import dispersion, harmonics, probe, response

    slab = response.model("AB-ITG")
    ref = response.Discrete(slab, 10, 3, 4.0)
    op = probe.operator(slab, {"ns": 8, "nvpar": 10, "nmu": 3, "vpmax": 4.0}, 0.1, 1.0)
    block = next(b for j, b in probe.blocks(op, ref) if j == 1)
    row = harmonics.compare(
        ref,
        block,
        1,
        8,
        0.1,
        1.0,
        harmonics.acoustic(ref),
        dispersion.Window.for_slab(slab),
        [1 + 0.5j],
        0.01,
    )
    assert row["checks"]["undamped count"]
    assert row["continuum_count"] == 1
    assert max(row["undamped_polarization_errors"].values()) > 0.01
    vector = np.linalg.svd(slab.dielectric(1, row["continuum_root"]))[2][-1].conj()
    measured = vector * (1 - 3j)
    assert max(dispersion.polarization_errors(ref, measured, vector).values()) < 1e-12
    for i, field in enumerate(slab.fields):
        changed = measured.copy()
        changed[i] = 0
        anchor = np.argmax(abs(np.diag(dispersion.vacuum_matrix(ref))) * abs(vector) ** 2)
        if i == anchor:
            with pytest.raises(ValueError, match="anchor"):
                dispersion.polarization_errors(ref, changed, vector)
        else:
            assert dispersion.polarization_errors(ref, changed, vector)[field] == pytest.approx(1)
    assert not row["checks"]["undamped polarization"]


def test_parallel_refinement_rejects_plateau():
    from verification.parallel.__main__ import refinement

    previous = {"ns": 8, "error": 0.5}
    fine = {"ns": 16, "error": 0.49, "checks": {}}
    refinement(previous, fine, ["error"])
    assert not fine["checks"]["refine error"]
    assert fine["observed_order"]["error"] < 1


def test_parallel_resolved_kinetic_screening():
    from verification.parallel import dispersion, probe, response

    slab = response.model("K1")
    ref = response.Discrete(slab, 24, 16, 4.0)
    op = probe.operator(slab, {"ns": 8, "nvpar": 24, "nmu": 16, "vpmax": 4.0}, 0.0, 0.0)
    block = next(b for j, b in probe.blocks(op, ref) if j == 1)
    result = dispersion.frequency_response(ref, block, 1, 1 + 0.5j)
    for k in ("velocity_error", "total_error", "charge_velocity_error", "charge_total_error"):
        assert result[k] < 0.01


def test_staggered_landau_build_failure(monkeypatch, tmp_path):
    import subprocess

    from verification.staggered import __main__ as driver
    from verification.staggered import landau

    def missing(*args, **kwargs):
        raise FileNotFoundError("missing g++")

    def build(*args):
        with monkeypatch.context() as patch:
            patch.setattr(subprocess, "run", missing)
            landau._moments.__wrapped__()

    monkeypatch.setattr(driver, "identities", build)
    monkeypatch.setattr(driver, "checker", lambda *args, **kwargs: {"checks": {"ok": True}})
    monkeypatch.setattr(
        "sys.argv", ["staggered", "--out", str(tmp_path), "--collisions", "identities", "CB6"]
    )
    assert driver.main() == 1
    result = json.loads((tmp_path / "identities-16.json").read_text())
    assert result["status"] == "unresolved" and "missing g++" in result["reason"]
    assert json.loads((tmp_path / "CB6-16.json").read_text())["status"] == "pass"


def test_staggered_cb7_grid_report(monkeypatch, tmp_path):
    from verification.staggered import __main__ as driver

    def unresolved(point, kpar):
        raise ValueError("unresolved Gaussian root")

    monkeypatch.setattr(driver.kc, "_gaussian", unresolved)
    args = ["staggered", "--out", str(tmp_path), "--ns", "10", "--mass", "0.04", "CB7"]
    args.extend(["--nvpar", "24", "--nmu", "16", "--refine", "2", "--steps", "3"])
    monkeypatch.setattr("sys.argv", args)
    status = driver.main()
    report = json.loads((tmp_path / "CB7-10.json").read_text())
    assert "refine" not in report and "steps" not in report
    assert report["rows"] and status == int(not all(report["checks"].values()))
    for row in report["rows"]:
        assert row["gaussian_physical"] == {"unresolved": "unresolved Gaussian root"}
        assert (row["grid"]["nvpar"], row["grid"]["nmu"]) == (24, 16)
        assert row["errors"]["eigenpair"] < 1e-10


def test_staggered_recurrence_substeps(monkeypatch):
    from verification.staggered import __main__ as driver

    def sample(x, g, p, pre, duration, samples, safety, observe, substeps, *, velocity_damping):
        return x, np.stack([observe(x)] * (samples + 1)), duration / (samples * substeps)

    monkeypatch.setattr(driver, "integrate", sample)
    coarse, fine = (driver.recurrence(10, steps, 0.0) for steps in (1, 2))
    assert fine["dt"] == coarse["dt"] / 2


@pytest.mark.parametrize("grid", [(16, 8, 4.0), (24, 12, 4.0)])
def test_staggered_landau_exchange(grid):
    from verification import landau, landau_reference
    from verification.staggered.landau import Pairs

    me = 0.04
    p = replace(landau.params(me), coll_mass_conserve=True)
    z, r, w = landau.velocity(grid)
    energy = (z**2 + r**2).ravel()
    thermal = np.r_[energy - 1.5, 1.5 - energy]
    matrix = Pairs(p, 32).matrix(z[:, 0], r[0], w, 0.0)
    assert thermal @ matrix @ thermal / 3 == pytest.approx(landau_reference.rates(me)[1], rel=0.01)

    # a unit fractional density perturbation samples the Maxwellian exchange at fixed Coulomb log
    te = 1.5
    temps = np.array([1.0, te])
    p = replace(p, tmp=temps, vthrat=np.sqrt(temps / [1, me]))
    matrix = Pairs(p, 32).matrix(z[:, 0], r[0], w, 0.0)
    scale = np.sqrt(2) * (14.8 - 0.5 * np.log(0.1) + np.log(te)) / (17.3 - 0.5 * np.log(0.2))
    loss = 2 * np.sqrt(2 / np.pi) * scale * (1 - te) / (me * (1 + te / me) ** 1.5)
    for density in np.eye(2):
        rate = matrix @ np.repeat(density, len(energy))
        exchange = temps * (rate.reshape(2, -1) @ energy)
        np.testing.assert_allclose(exchange, [loss, -loss], rtol=0.01)
        assert abs(exchange.sum()) < 1e-10


def test_staggered_landau_gyrophases():
    from verification.staggered.landau import ring_tensor

    def ring(v, r):
        return SimpleNamespace(v=np.array([v]), r=np.array([r]), thermal=1.0)

    def gradients(ring, q, angle):
        radial = np.column_stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)))
        velocity = ring.r * radial + ring.v * np.array([0, 0, 1])
        axial = np.broadcast_to([0, 0, 1], radial.shape)
        phase = np.broadcast_to([1j * q, 0, 0], radial.shape)
        gradient = np.stack((axial, radial, phase), axis=1)
        return velocity, gradient * np.exp(1j * q * velocity[:, 0])[:, None, None]

    a, b = ring(-0.4, 0.8), ring(0.7, 1.3)
    qa, qb = 0.75, -0.3
    angles = 2 * np.pi * np.arange(64) / 64
    va, ga = gradients(a, qa, angles)
    vb, gb = gradients(b, qb, angles)
    relative = va[:, None] - vb[None, :]
    speed = np.linalg.norm(relative, axis=-1)
    unit = relative / speed[..., None]
    kernel = (np.eye(3) - unit[..., :, None] * unit[..., None, :]) / speed[..., None, None]

    def average(left, right):
        return (left.conj() @ kernel @ right.swapaxes(-1, -2)).mean(axis=(0, 1)).real

    left, right = ga[:, None], gb[None, :]
    aa, bb, ab = average(left, left), average(right, right), average(left, right)
    ix = ([0, 0, 1, 2], [0, 1, 1, 2])
    expected = np.r_[aa[ix], bb[ix], ab.ravel()]
    actual = ring_tensor(a, b, slice(None), qa, qb, 32)[0, 0]
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-13)


def test_staggered_landau_work(monkeypatch):
    from verification.staggered import identities as audit

    reference = audit.Reference

    def corrupt_one_table(g, p, **kwargs):
        op = reference(g, p, **kwargs)
        if p.adiabatic_electrons:
            table = op.tables[0]
            table.blocks = table.blocks.at[-1].multiply(-1)
        return op

    monkeypatch.setattr(audit, "Reference", corrupt_one_table)
    result = audit.identities(8, 0.04, 0.4, True, 0.0)
    failed = {k for k, passed in result["checks"].items() if not passed}
    assert failed == {
        f"{model} adiabatic centre minimum relative work" for model in ("circ", "miller")
    }
    for key in failed:
        assert result["collision_work"][key] == pytest.approx(-1)


def test_staggered_linked_slab_and_transfer():
    from verification.staggered.checkerboards import checker

    result = checker(10, 0.04, 0.05, ["slab", "CB8"], velocity_damping=0.0)
    assert all(result["checks"].values()), [k for k, v in result["checks"].items() if not v]


def test_staggered_rotating_identities():
    from verification.staggered.identities import identities

    result = identities(10, 0.04, 0.4, False, 0.1)
    assert all(result["checks"].values()), [k for k, v in result["checks"].items() if not v]
