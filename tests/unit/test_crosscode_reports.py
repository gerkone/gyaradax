"""Contract checks for the archived comparison estimators, trace readers and the STEP pilot."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from workflows.em_validation.registry import records
from workflows.em_validation.rollouts import Rollout, checkpoint_row, dataset_metrics
from workflows.comparisons.statistics import (
    compare_config,
    compare_linear,
    run_window,
    standard_error,
)


def test_rollout_interpolates_only_on_overlapping_gkw_times(tmp_path):
    registry = tmp_path / "index.json"
    case = {"regime": "linear", "setting": "scan", "case": "one"}
    registry.write_text(json.dumps({"cases": [dict(case, stage=s) for s in ("short", "full")]}))
    (selected,) = records(registry, tmp_path, stage="short")
    paths = selected["paths"]
    gy, gkw = paths["gyaradax"], paths["gkw"]
    gy.mkdir(parents=True)
    gkw.mkdir(parents=True)
    np.save(gy / "time.npy", [1.0, 2.5, 6.0])
    np.save(gy / "fluxes.npy", [2.0, 5.0, 12.0])
    (gkw / "time.dat").write_text("0 10\n1 20\n2 30\n5 40\n7 50\n")
    (gkw / "fluxes.dat").write_text("0\n1.0+000\n-2\n5\n7\n")
    rollout = Rollout(selected)
    sim, ref = rollout.aligned("fluxes")
    np.testing.assert_array_equal(rollout.times, [1, 2, 5])
    np.testing.assert_array_equal(sim[:, 0], [2, 4, 10])
    np.testing.assert_array_equal(ref[:, 0], [1, -2, 5])
    row = dataset_metrics(
        sim, ref, times=rollout.times, rel_floor=1e-30, abs_threshold=100, explosive_ratio=100
    )
    assert row["median_rel_diff"] == 1
    assert row["max_rel_diff"] == 3
    assert row["sign_agreement"] == pytest.approx(2 / 3)
    assert row["log_amplitude_corr_median"] == pytest.approx(1)
    assert rollout.aligned("fluxes_em") is None
    np.save(gy / "fluxes.npy", np.ones((3, 2)))
    with pytest.raises(ValueError, match="channel counts"):
        Rollout(selected).aligned("fluxes")
    np.save(gy / "fluxes.npy", [2.0, 5.0, 12.0])
    np.save(gy / "time.npy", [8.0, 9.0, 10.0])
    assert Rollout(selected).aligned("fluxes") is None
    np.save(gy / "time.npy", [1.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="increasing"):
        Rollout(selected).aligned("fluxes")


def test_saved_long_horizon_windows_and_species(tmp_path):
    directory = tmp_path / "long_horizon/shear"
    nl, lin = directory / "nonlinear", directory / "linear"
    nl.mkdir(parents=True)
    lin.mkdir()
    time = np.arange(5)
    spec = np.tile([5.0, 1.0, 3.0], (5, 1))
    ref = {
        "time": time.tolist(),
        "species": ["ion", "electron"],
        "average": {"window": [2, 4]},
        "ky_spectrum": spec.tolist(),
        "kx_spectrum": spec.tolist(),
        "growth": spec.tolist(),
        "fluxes": {"electron": {"heat": time.tolist(), "particle": [0] * 5, "momentum": [0] * 5}},
    }
    flux = np.zeros((5, 2, 3))
    flux[:, 1, 1] = time + 1
    np.savez(nl / "fluxes.npz", time=time, fluxes=flux)
    np.savez(nl / "kyspec.npz", time=time, ky_spec=spec)
    for path in (nl, lin):
        np.savez(path / "growth.npz", time=time, growth=spec)
    assert compare_linear(lin, {"ky": [0, 1, 2], "gamma": [0, 1, 3]})["max_rel_diff"] == 0
    scores = compare_config([nl], ref, species=1)
    assert scores["eflux"]["sim_mean"] == 4
    assert scores["eflux"]["ref_mean"] == 3
    assert "pflux" not in scores
    assert scores["growth"]["sim_scalar_mean"] == 2.5
    assert scores["ky_spec"]["ks_stat"] == 0
    assert run_window([0, 3], ref) is None
    assert run_window([3, 5], ref) is None
    assert run_window([0, 3, 2, 4], ref) is None
    np.savez(nl / "growth.npz", time=time - 1, growth=spec)
    assert "growth" not in compare_config([nl], ref, species=1)
    np.savez(nl / "fluxes.npz", time=time - 1, fluxes=flux)
    assert compare_config([nl], ref, species=1) is None
    # Archived effective count for uncorrelated samples is N/(2 tau).
    mean, se, tau, n = standard_error(np.tile([1.0, -1.0], 10))
    assert (mean, tau, n) == (0, 1, 10)
    assert se == pytest.approx(np.sqrt(2 / 19))


def test_singleton_rollout_accepts_only_roundoff_at_boundary(tmp_path):
    case = {"paths": {"gyaradax": tmp_path, "gkw": tmp_path}}
    np.save(tmp_path / "time.npy", [0.02000000000000001])
    np.save(tmp_path / "fluxes.npy", [1.0])
    (tmp_path / "fluxes.dat").write_text("1")
    (tmp_path / "time.dat").write_text("0.02")
    rollout = Rollout(case)
    sim, ref = rollout.aligned("fluxes")
    np.testing.assert_array_equal(rollout.times, [0.02])
    np.testing.assert_array_equal(sim, ref)
    (tmp_path / "time.dat").write_text("0.019999999999")
    assert Rollout(case).aligned("fluxes") is None


def test_independent_spectral_time_axes(tmp_path):
    import matplotlib.pyplot as plt

    from gyaradax.diagnostics.plot_utils import plot_run_spectra
    from gyaradax.io.rundir import load_run
    from scripts.animate_sim import frame_diagnostics

    flux = np.arange(24).reshape(4, 2, 3)
    np.savez(tmp_path / "fluxes.npz", time=[0, 1, 2, 3], fluxes=flux)
    np.savez(tmp_path / "kyspec.npz", time=[0, 2], ky_spec=[[2, 4], [6, 8]])
    np.savez(tmp_path / "kxspec.npz", time=[1, 2, 3], kx_spec=[[1, 5], [3, 7], [5, 9]])
    run = load_run(tmp_path)
    for source in (run, tmp_path):
        fig = plot_run_spectra({"run": source}, window=(1, 2), ky=[1, 2], kx=[1, 2])
        np.testing.assert_array_equal(fig.axes[0].lines[0].get_ydata(), [6, 8])
        np.testing.assert_array_equal(fig.axes[1].lines[0].get_ydata(), [2, 6])
        plt.close(fig)
    heat, clock, ky, kx = frame_diagnostics(tmp_path, [], [2, 3])
    np.testing.assert_array_equal(heat, flux[:, 0, 1])
    np.testing.assert_array_equal(clock, np.arange(4))
    np.testing.assert_array_equal(ky, [[6, 8], [6, 8]])
    np.testing.assert_array_equal(kx, [[3, 7], [5, 9]])


def test_registry_rejects_missing_ambiguous_and_unsafe_ids(tmp_path):
    path = tmp_path / "index.json"
    row = {"case": "one", "regime": "linear", "stage": "window_001"}
    path.write_text(json.dumps({"cases": [row, row]}))
    with pytest.raises(ValueError, match="Duplicate"):
        records(path, tmp_path)
    with pytest.raises(FileNotFoundError, match="missing"):
        records(path, tmp_path, cases=["two"])
    with pytest.raises(ValueError, match="No matching"):
        records(path, tmp_path, regime="nonlinear")
    path.write_text(json.dumps({"cases": [dict(row, case="../one")]}))
    with pytest.raises(ValueError, match="Invalid"):
        records(path, tmp_path)


def test_checkpoint_row_requires_unique_matching_time(tmp_path):
    assert checkpoint_row(tmp_path, 0.02) is None
    clock = tmp_path / "time.dat"
    clock.write_text("0.01\n0.02\n")
    assert checkpoint_row(tmp_path, 0.02) == 1
    with pytest.raises(ValueError, match="found 0"):
        checkpoint_row(tmp_path, 0.05)
    clock.write_text("0.02\n0.02\n")
    with pytest.raises(ValueError, match="found 2"):
        checkpoint_row(tmp_path, 0.02)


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
    from workflows.comparisons.step import mode_window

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
