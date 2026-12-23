"""gyaradax run: run-directory contents, resume from a run directory, debug outputs."""

import json
import os

import numpy as np
import pytest
from omegaconf import OmegaConf

from gyaradax.cli import main
from tests.support.cases import config_path

STATE_KEYS = (
    "df",
    "time",
    "step",
    "accumulated_norm_factor",
    "window_start_amp",
    "window_elapsed",
    "last_growth_rate",
    "next_dt",
)


@pytest.fixture
def tiny_config(tmp_path):
    cfg = OmegaConf.load(config_path("em/nl_em_waltz_b01.yaml"))
    for key, value in dict(nvpar=8, nmu=2, ns=8, nkx=11, nky=5).items():
        cfg.grid[key] = value
    cfg.solver.backend = "jax"
    path = tmp_path / "tiny.yaml"
    OmegaConf.save(cfg, path)
    return str(path)


def _run(*argv):
    assert main(["run", *argv]) == 0


@pytest.mark.parametrize(
    "sharded", [False, pytest.param(True, marks=pytest.mark.multi_device)], ids=["single", "mesh"]
)
def test_resume_from_run_directory_is_bitwise(tmp_path, tiny_config, sharded):
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    common = ["--from-scratch", "--block-size", "2", "--backend", "jax"]
    if sharded:
        common.extend(["--n-gpus-sp", "2"])
    _run(tiny_config, *common, "--n-steps", "4", "--output-dir", a)
    _run(tiny_config, *common, "--n-steps", "2", "--output-dir", b)
    _run(b, "--n-steps", "2")

    for name in (
        "step_000004", "fluxes", "fluxes_em", "growth", "kyspec", "kxspec", "dt_history"
    ):
        with (
            np.load(os.path.join(a, f"{name}.npz")) as ca,
            np.load(os.path.join(b, f"{name}.npz")) as cb,
        ):
            assert set(ca.files) == set(cb.files)
            if name == "step_000004":
                assert set(STATE_KEYS) <= set(ca.files)
                assert ca["next_dt"] > 0
            if name == "dt_history":
                assert {"dt_used", "dt_edge", "damping", "drive", "retries"} <= set(ca.files)
            for key in ca.files:
                np.testing.assert_array_equal(cb[key], ca[key], err_msg=f"{name}.{key}")

    # only the latest snapshot is kept, the resumed one included
    for run_dir in (a, b):
        assert sorted(f for f in os.listdir(run_dir) if f.startswith("step_")) == [
            "step_000004.npz"
        ]
    eff = OmegaConf.load(os.path.join(b, "config.yaml"))
    assert eff.solver.n_steps == 4 and eff.run.block_size == 2 and eff.solver.backend == "jax"
    assert eff.solver.parallel_closure == "sbp_4_2_linked"
    assert eff.solver.sbp_damping == "curvature"
    assert eff.solver.sbp_disp == 0.1 and eff.solver.sbp_origin == "constrained" and "disp_par" not in eff.solver
    assert os.path.exists(os.path.join(b, "geometry.pkl"))
    with open(os.path.join(b, "run_info.jsonl")) as fh:
        assert [json.loads(line)["start_step"] for line in fh] == [0, 2]

    # the run directory already reached solver.n_steps
    assert main(["run", b]) == 0
    assert not os.path.exists(os.path.join(b, "step_000006.npz"))


@pytest.mark.parametrize("missing", ["sbp_disp", "sbp_origin"])
def test_resume_rejects_unknown_sbp_setup(tmp_path, tiny_config, missing):
    run = tmp_path / "legacy"
    run.mkdir()
    config = OmegaConf.load(tiny_config)
    config.solver.update(parallel_closure="sbp_4_2_linked", sbp_disp=1.0, sbp_origin="frozen")
    del config.solver[missing]
    OmegaConf.save(config, run / "config.yaml")
    (run / "step_000002.npz").touch()
    with pytest.raises(SystemExit, match=rf"without solver\.{missing}"):
        _run(str(run), "--n-steps", "2")


@pytest.mark.parametrize("explicit", [False, True], ids=["directory", "snapshot"])
def test_resume_rejects_unknown_stencil_before_writing(tmp_path, tiny_config, explicit):
    run = tmp_path / "legacy"
    run.mkdir()
    config = run / "config.yaml"
    original = OmegaConf.load(tiny_config)
    assert "parallel_closure" not in original.solver
    OmegaConf.save(original, config)
    snapshot = run / "step_000002.npz"
    snapshot.touch()
    args = [str(config), "--resume-from", str(snapshot)] if explicit else [str(run)]
    with pytest.raises(SystemExit, match=r"cannot resume without solver\.parallel_closure"):
        _run(*args, "--n-steps", "2")
    assert OmegaConf.load(config) == original
    assert set(run.iterdir()) == {config, snapshot}


@pytest.mark.parametrize("missing", ["window_elapsed", "next_dt"])
def test_resume_rejects_incomplete_state(tmp_path, tiny_config, missing):
    out = tmp_path / "incomplete"
    _run(tiny_config, "--from-scratch", "--n-steps", "2", "--output-dir", str(out))
    snapshot = out / "step_000002.npz"
    with np.load(snapshot) as data:
        assert data["window_elapsed"] > 0
        incomplete = {key: data[key] for key in data.files if key != missing}
    np.savez(snapshot, **incomplete)
    with pytest.raises(SystemExit, match=f"lacks .*{missing}"):
        main(["run", str(out), "--n-steps", "2"])


def test_debug_writes_telemetry_and_profile(tmp_path, tiny_config):
    out = str(tmp_path / "c")
    _run(
        tiny_config,
        "--from-scratch",
        "--n-steps",
        "4",
        "--block-size",
        "2",
        "--output-dir",
        out,
        "--debug",
    )
    with open(os.path.join(out, "telemetry.jsonl")) as fh:
        records = [json.loads(line) for line in fh]
    assert [r["event"] for r in records] == ["start", "compile", "block", "block", "end"]
    assert [r["profiled"] for r in records if r["event"] == "block"] == [True, False]
    with open(os.path.join(out, "profile_summary.json")) as fh:
        import jax

        summary = json.load(fh)
        assert summary["n_steps"] == 2
        if jax.default_backend() == "gpu":
            assert summary["kernels"]
        else:
            assert summary["kernels"] == [] and summary["gpu_ms_per_step"] == 0
    assert os.path.isdir(os.path.join(out, "profile"))


def _snapshots(run_dir):
    return sorted(f for f in os.listdir(run_dir) if f.startswith("step_"))


def test_snapshot_cadence(tmp_path, tiny_config):
    common = ["--from-scratch", "--block-size", "1", "--n-steps", "5", "--snapshot-every", "2"]
    every, rolling = str(tmp_path / "every"), str(tmp_path / "rolling")
    _run(tiny_config, *common, "--save-dumps", "--output-dir", every)
    _run(tiny_config, *common, "--output-dir", rolling)

    # every second block and the last one; diagnostics still every block
    assert _snapshots(every) == [f"step_{k:06d}.npz" for k in (0, 2, 4, 5)]
    assert _snapshots(rolling) == ["step_000005.npz"]
    with np.load(os.path.join(rolling, "fluxes.npz")) as fh:
        assert fh["step"].tolist() == [0, 1, 2, 3, 4, 5]
    assert OmegaConf.load(os.path.join(rolling, "config.yaml")).run.snapshot_every == 2


def test_batched_run_matches_single_runs(tmp_path, tiny_config):
    cfg = OmegaConf.load(tiny_config)
    paths = []
    for name, rlt in (("ma", 9.0), ("mb", 6.0)):
        cfg.run.name = name
        cfg.physics.rlt = [rlt, rlt]
        path = str(tmp_path / f"{name}.yaml")
        OmegaConf.save(cfg, path)
        paths.append(path)
    batch = str(tmp_path / "batch")
    common = ["--from-scratch", "--block-size", "2", "--backend", "jax"]
    _run(*paths, *common, "--n-steps", "4", "--output-dir", batch)
    _run(os.path.join(batch, "ma"), os.path.join(batch, "mb"), "--n-steps", "2")

    for name, path in zip(("ma", "mb"), paths):
        single = str(tmp_path / f"single_{name}")
        _run(path, *common, "--n-steps", "6", "--output-dir", single)
        member = os.path.join(batch, name)
        assert _snapshots(member) == ["step_000006.npz"]
        with (
            np.load(os.path.join(member, "step_000006.npz")) as cb,
            np.load(os.path.join(single, "step_000006.npz")) as cs,
        ):
            for key in STATE_KEYS:
                np.testing.assert_array_equal(cb[key], cs[key])
        with (
            np.load(os.path.join(member, "fluxes.npz")) as fb,
            np.load(os.path.join(single, "fluxes.npz")) as fs,
        ):
            np.testing.assert_array_equal(fb["step"], fs["step"])
            np.testing.assert_array_equal(fb["fluxes"], fs["fluxes"])
        with open(os.path.join(member, "run_info.jsonl")) as fh:
            assert [json.loads(line)["start_step"] for line in fh] == [0, 4]


def test_config_returns_ready_solver(tiny_config):
    from gyaradax import gk_from_config

    solver, initial = gk_from_config(tiny_config, backend="jax")
    result = solver.run(initial, steps=1)
    assert int(result.state.time_state.step) == 1
    assert result.state.df.shape == solver.shape


def test_component_benchmarks_and_baselines(tmp_path, tiny_config):
    cfg = OmegaConf.load(tiny_config)
    cfg.solver.parallel_closure = "native"
    OmegaConf.save(cfg, tiny_config)
    directory = tmp_path / "baselines"
    report = tmp_path / "measurements.json"
    common = ["bench", tiny_config, "--backend", "jax", "--blocks", "1", "--dp"]
    assert main([*common, "--component", "all", "--write-baselines", str(directory),
                 "--report", str(report)]) == 0
    data = json.loads(report.read_text())
    assert data["config"]["solver"]["mixed_precision"] is False
    assert set(data["components"]) == {
        "parallel", "parallel_pair", "vpar_d1", "vpar_d4", "vpar_pair", "linear",
        "nonlinear", "fields", "pack", "unpack", "rk4_linear_1", "rk4_nonlinear_1",
    }
    with np.load(directory / "rk4_nonlinear_1.npz") as saved:
        assert saved[f"arr_{STATE_KEYS.index('next_dt')}"] > 0
    check = [*common, "--component", "fields", "--check-baselines", str(directory)]
    assert main(check) == 0
    path = directory / "fields.npz"
    with np.load(path) as saved:
        fields = [saved[key] for key in saved.files]
    fields[0] += 1
    np.savez(path, *fields)
    with pytest.raises(ValueError, match="relative L2"):
        main(check)


def test_solver_bench_with_gkw_timings(tmp_path, tiny_config):
    (tmp_path / "perform.dat").write_text(
        "region calls seconds percent\n-----------------\n"
        "   explicit RK4  100  0.25000E+01  50.00\n"
        "incomplete 1\ninvalid 2 NaN 0.0\n"
    )
    (tmp_path / "perfloop.dat").write_text("1 2.0\n2 3.0\n")
    (tmp_path / "slurm-42.out").write_text("numtasks=4 numnodes=2\nRunning on master node: a\n")
    report = tmp_path / "results.json"
    assert main(["bench", tiny_config, "--steps", "2", "--blocks", "2", "--backend", "jax",
                 "--gkw-dir", str(tmp_path), "--report", str(report)]) == 0
    data = json.loads(report.read_text())
    assert data["steps_per_s"] == pytest.approx(2 / data["block_s"][1])
    gkw = data["gkw"]
    assert gkw["loops"]["total_s"] == 5
    assert gkw["regions"] == {"explicit RK4": {"calls": 100, "seconds": 2.5, "percent": 50.0}}
    assert gkw["slurm"]["slurm-42.out"] == dict(numtasks=4, numnodes=2, node="a")


def test_failed_first_batch_member_leaves_healthy_member_advancing(tmp_path, tiny_config):
    cfg = OmegaConf.load(tiny_config)
    out = tmp_path / "batch"
    paths = []
    for name, amplitude in [("failed", float("nan")), ("healthy", 0.001)]:
        cfg.run.name = name
        cfg.solver.amp_init = amplitude
        path = tmp_path / f"{name}.yaml"
        OmegaConf.save(cfg, path)
        paths.append(str(path))
    status = main(["run", *paths, "--n-steps", "4", "--block-size", "2", "--output-dir", str(out)])
    assert status == 2
    assert (out / "failed" / "DIVERGED").is_file()
    assert not (out / "failed" / "step_000004.npz").exists()
    with np.load(out / "healthy" / "step_000004.npz") as final:
        assert final["step"] == 4 and np.isfinite(final["df"]).all()
