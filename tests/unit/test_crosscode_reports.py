"""Contract checks for the archived comparison estimators and trace readers."""

import json

import numpy as np
import pytest

from workflows.comparisons.em_rollout import aligned_dataset, rollout_cases, summary
from workflows.comparisons.gkw_cases import geometry_profiles, growth_curve, growth_summary
from workflows.comparisons.statistics import (
    compare_config,
    compare_linear,
    report_cases,
    run_window,
    standard_error,
)


def test_rollout_interpolates_only_on_overlapping_gkw_times(tmp_path):
    registry = tmp_path / "index.json"
    case = dict(regime="linear", setting="scan", case="one")
    registry.write_text(json.dumps({"cases": [dict(case, stage=s) for s in ("short", "full")]}))
    (selected,) = rollout_cases(registry, "short", tmp_path)
    paths = selected["paths"]
    gy, gkw = paths["gyaradax"], paths["gkw"]
    gy.mkdir(parents=True)
    gkw.mkdir(parents=True)
    np.save(gy / "time.npy", [1.0, 2.5, 6.0])
    np.save(gy / "fluxes.npy", [2.0, 5.0, 12.0])
    (gkw / "time.dat").write_text("0 10\n1 20\n2 30\n5 40\n7 50\n")
    (gkw / "fluxes.dat").write_text("0\n1.0+000\n-2\n5\n7\n")
    times, sim, ref, labels = aligned_dataset(selected, "fluxes")
    np.testing.assert_array_equal(times, [1, 2, 5])
    np.testing.assert_array_equal(sim[:, 0], [2, 4, 10])
    np.testing.assert_array_equal(ref[:, 0], [1, -2, 5])
    assert labels == ("ion_p",)
    row, *missing = summary([selected])
    assert row["median_rel"] == 1
    assert row["max_rel"] == 3
    assert row["sign_agreement"] == pytest.approx(2 / 3)
    assert row["log_corr_median"] == pytest.approx(1)
    assert all(r["points"] == 0 for r in missing)
    np.save(gy / "fluxes.npy", np.ones((3, 2)))
    with pytest.raises(ValueError, match="channel counts"):
        aligned_dataset(selected, "fluxes")
    np.save(gy / "fluxes.npy", [2.0, 5.0, 12.0])
    np.save(gy / "time.npy", [8.0, 9.0, 10.0])
    assert aligned_dataset(selected, "fluxes") is None
    np.save(gy / "time.npy", [1.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="increasing"):
        aligned_dataset(selected, "fluxes")


def test_gkw_sign_and_peak_normalization():
    geometry = dict(sgrid=[0, 1], bn=[1, 4], ffun=[2, 3], efun=[-5, 4])
    ref = dict(bn=[2, 4], F=[2, 3], E_eps_zeta=[5, -4])
    profiles = geometry_profiles(geometry, ref)
    assert profiles["bn"][2] == 0.25
    assert profiles["E_eps_zeta"][2] == 0
    assert profiles["F"][2] == 0


def test_archived_gkw_growth_window():
    growth = -np.arange(21.0)[:, None]
    np.testing.assert_allclose(growth_curve(growth)[:, 0], [-9.5, -10.5])
    ref = np.array([[1.0, -10.0]])
    assert growth_summary(growth[:10], ref) is None
    assert growth_summary(growth, ref)["magnitude_error_percent"] == 55
    opposite = growth_summary(-growth, ref)
    assert opposite["opposite_sign"] and opposite["mean_gamma"] == 15.5
    assert opposite["reference_gamma"] == -10


def test_saved_long_horizon_windows_and_species(tmp_path):
    directory = tmp_path / "long_horizon/shear"
    nl, lin = directory / "nonlinear", directory / "linear"
    nl.mkdir(parents=True)
    lin.mkdir()
    (tmp_path / "manifest.json").write_text('{"cases":{}}')
    (directory.parent / "index.json").write_text('{"cases":["shear"]}')
    time = np.arange(5)
    spec = np.tile([5.0, 1.0, 3.0], (5, 1))
    ref = dict(
        time=time.tolist(),
        species=["ion", "electron"],
        average={"window": [2, 4]},
        ky_spectrum=spec.tolist(),
        kx_spectrum=spec.tolist(),
        growth=spec.tolist(),
        fluxes={"electron": dict(heat=time.tolist(), particle=[0] * 5, momentum=[0] * 5)},
    )
    (directory / "nonlinear.json").write_text(json.dumps(ref))
    (directory / "linear.json").write_text('{"ky":[0,1,2],"gamma":[0,1,3]}')
    flux = np.zeros((5, 2, 3))
    flux[:, 1, 1] = time + 1
    np.savez(nl / "fluxes.npz", time=time, fluxes=flux)
    np.savez(nl / "kyspec.npz", time=time, ky_spec=spec)
    for path in (nl, lin):
        np.savez(path / "growth.npz", time=time, growth=spec)
    (case,), missing = report_cases(tmp_path, tmp_path, tmp_path)
    assert not missing
    assert compare_linear(case["lin_dir"], case["lin_ref"])["max_rel_diff"] == 0
    scores = compare_config([case["nl_dir"]], case["nl_ref"], species=1)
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
    t, sim, ref, _ = aligned_dataset(case, "fluxes")
    np.testing.assert_array_equal(t, [0.02])
    np.testing.assert_array_equal(sim, ref)
    (tmp_path / "time.dat").write_text("0.019999999999")
    assert aligned_dataset(case, "fluxes") is None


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
    from workflows.comparisons.registry import records

    path = tmp_path / "index.json"
    row = dict(case="one", regime="linear", stage="window_001")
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
    from workflows.comparisons.rollouts import checkpoint_row

    assert checkpoint_row(tmp_path, 0.02) is None
    clock = tmp_path / "time.dat"
    clock.write_text("0.01\n0.02\n")
    assert checkpoint_row(tmp_path, 0.02) == 1
    with pytest.raises(ValueError, match="found 0"):
        checkpoint_row(tmp_path, 0.05)
    clock.write_text("0.02\n0.02\n")
    with pytest.raises(ValueError, match="found 2"):
        checkpoint_row(tmp_path, 0.02)


def test_statistics_report_preserves_denominators_and_undefined_scores():
    from workflows.comparisons.statistics import aggregate_results, results_to_markdown

    rows = {
        "a": dict(
            ky_spec=dict(ks_stat=0.1, pearson_p=np.nan),
            growth=dict(sim_scalar_mean=2.0, sim_scalar_std=0.1),
        ),
        "b": dict(ky_spec=dict(ks_stat=0.3, pearson_p=0.0001)),
        "missing": None,
    }
    result = aggregate_results(rows)
    assert result["n_configs"] == 2
    assert result["ky_spec"]["ks_stat"]["mean"] == pytest.approx(0.2)
    assert result["ky_spec"]["pearson_p"]["n"] == 1
    table = results_to_markdown(result)
    assert "< 0.001" in table and "2.0000 (0.1000)" in table
