"""gyaradax run --dataset: run folders of the unified data schema, statistics, restart, cut and final mark."""

import json
import os
import shutil
import types

import numpy as np
import pytest
from omegaconf import OmegaConf

from gyaradax.io import dataset as ds
from gyaradax.io.schema import LIGHT, SCHEMA_VERSION, TREE_PATHS, flatten_metadata, nest_metadata, write_run
from gyaradax.cli import main

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CASES = {
    "kinetic": ("em/nl_em_waltz_b01.yaml", dict(nvpar=8, nmu=2, ns=8, nkx=11, nky=5)),
    "adiabatic": ("adiabatic/nonlinear/itg_flat_density.yaml", dict(nvpar=8, nmu=2, ns=8, nkx=11, nky=6)),
}


def test_zstd16_roundtrip_over_several_chunks():
    bits = np.random.default_rng(0).integers(0, 2**16, size=3 * ds.CHUNK_BYTES // 4 + 7, dtype=np.uint16)
    buf = ds.zstd16_encode(bits)
    assert buf[:4] == ds.MAGIC and len(buf) > ds.ALIGN
    np.testing.assert_array_equal(ds.zstd16_decode(buf), bits)


@pytest.mark.parametrize("nkx", [11, 12])
def test_real_to_df_inverts_df_to_real(nkx):
    rng = np.random.default_rng(nkx)
    df = rng.standard_normal((2, 3, nkx, 5)) + 1j * rng.standard_normal((2, 3, nkx, 5))
    np.testing.assert_allclose(np.asarray(ds.real_to_df(ds.df_to_real(df))), df, atol=1e-5)


def _manifest(traj):
    with open(os.path.join(traj, "manifest.json")) as fh:
        return json.load(fh)


@pytest.mark.parametrize("kind", list(CASES))
def test_run_writes_a_run_folder(tmp_path, kind):
    src, grid = CASES[kind]
    cfg = OmegaConf.load(os.path.join(REPO_ROOT, "configs", src))
    for key, value in grid.items():
        cfg.grid[key] = value
    cfg.run.pop("data_dir", None)
    name = "kv9_00000" if kind == "kinetic" else "av9_00000"
    cfg.run.name = name
    if kind == "kinetic":
        cfg.solver.nlapar = False
    config = str(tmp_path / "tiny.yaml")
    OmegaConf.save(cfg, config)
    run, root = str(tmp_path / "run"), str(tmp_path / "data")
    common = ["--from-scratch", "--backend", "jax", "--block-size", "2", "--dataset", root]
    assert main(["run", config, *common, "--n-steps", "4", "--output-dir", run]) == 0

    traj = ds.trajectory_path(root, name)
    assert sorted(os.listdir(traj)) == ["conditions.json", "diagnostics.npz", "fields", "manifest.json", "restart"]
    man = _manifest(traj)
    assert man["run_id"] == name and man["mode"] == kind and man["contents"] == ["f", "phi", "diagnostics", "restart"]
    assert man["frames"][-1]["t"] == man["restart"]["time"] and man["restart"]["frame"] == 1
    assert man["segments"] == [{"id": 0, "simulator": "gyaradax-jax", "frames": [0, 1], "t": [f["t"] for f in man["frames"]]}]
    assert man["command"]["configs"]["config.yaml"]["run"]["name"] == name
    # the light set leaves out the per-element moments; the full set keeps them
    assert "metadata.pkl:stats.df.mean" in man["provenance"]["key_map"]
    assert not any(k.startswith(f"{LIGHT}:stats.df.mean") for k in man["provenance"]["key_map"])
    with np.load(os.path.join(traj, "diagnostics.npz")) as z:
        assert set(z.files) == set(man["npz"]["diagnostics.npz"]) and z["frames.solver_steps"].tolist() == [2, 4]
    meta = ds.load_metadata(traj)
    assert meta["solver_steps"].tolist() == [2, 4]
    n_species = 2 if kind == "kinetic" else 1
    assert meta["n_species"] == n_species and len(meta["species"]) == n_species
    assert tuple(meta["df_shape"][:2]) == (2, n_species) and meta["flux"].shape == (2, n_species, 3)
    assert meta["electron_species_index"] == (1 if kind == "kinetic" else -1)
    for key in ("ion_temp_grad", "density_grad", "electron_temp_grad", "temp_ratio", "eps", "coll_freq"):
        assert meta[key].shape == (1,)
    assert meta["df_mean"].ndim == len(meta["df_shape"]) and meta["phi_mean"].shape == (2, *meta["phi_shape"])
    assert meta["quantization"] == "bf16"
    assert set(meta["geometry"]) == {*ds.GEOMETRY_KEYS, "adiabatic", "beta", "nlapar", "nlbpar"}
    # bf16 loss tracker: phi and heat fluxes recomputed from the stored df
    assert meta["quant_flux_err"].shape == meta["flux"].shape and "quant_phi_err" not in meta
    assert np.all((meta["quant_phi_df_err"] > 1e-5) & (meta["quant_phi_df_err"] < 1e-1))
    eflux = list(meta["flux_labels"]).index("eflux")
    assert np.all(np.abs(meta["quant_flux_err"][..., eflux]) < 5e-2)
    # heat-flux ky spectrum per frame and species, summing to the heat flux
    assert meta["fluxspec"].shape == (2, n_species, meta["kyspec"].shape[-1])
    np.testing.assert_allclose(meta["fluxspec"].sum(-1), meta["flux"][..., eflux], rtol=1e-10, atol=1e-14)
    with np.load(os.path.join(run, "fluxspec.npz")) as z:
        np.testing.assert_allclose(z["fluxspec"], meta["fluxspec"], rtol=1e-12)
    with open(os.path.join(traj, "conditions.json")) as fh:
        cond = json.load(fh)
    assert cond["geometry"]["geometry_model"] == cfg.geometry.geometry_model
    assert (cond["physics"]["rlt_e"] is None) == (kind == "adiabatic")

    # the last frame: df as the bf16 real-space transform of the final state, phi unrounded with every ky
    with np.load(os.path.join(run, "step_000004.npz")) as ck:
        want_df, want_phi = ds.df_frame_bits(ck["df"]), ds.phi_to_reim(ck["phi"])
    got_df = ds.read_frame(ds.frame_path(traj, "timestep", 1, "zstd16"), meta["df_shape"])
    got_phi = np.fromfile(ds.poten_path(traj, 1), np.float32).reshape(2, *meta["phi_shape"])
    np.testing.assert_array_equal(got_df.view(np.uint32).ravel() >> 16, want_df)
    np.testing.assert_array_equal(got_phi, want_phi)
    assert sorted(os.listdir(os.path.join(traj, "fields", "phi"))) == ["000000.f32.bin", "000001.f32.bin"]
    assert meta["phi_layout"] == "reim" and meta["phi_source"] == "solver_exact"

    # resuming the run directory appends to the same run folder
    assert main(["run", run, "--n-steps", "2"]) == 0
    meta = ds.load_metadata(traj)
    assert meta["solver_steps"].tolist() == [2, 4, 6] and len(_manifest(traj)["frames"]) == 3
    assert OmegaConf.load(os.path.join(run, "config.yaml")).dataset.name == name

    # statistics can be recomputed over a later window: frames 1 and 2 only
    assert main(["dataset-stats", traj, "--from-time", str(float(meta["timesteps"][1]))]) == 0
    meta = ds.load_metadata(traj)
    phis = [np.fromfile(ds.poten_path(traj, i), np.float32).reshape(2, *meta["phi_shape"]) for i in (1, 2)]
    np.testing.assert_allclose(meta["phi_mean"], np.mean(phis, axis=0), rtol=1e-3, atol=1e-6)
    assert meta["phi_mean"].dtype == np.float32 and "phic_mean" not in meta


def test_f32_frames_store_the_unrounded_df(tmp_path):
    src, grid = CASES["adiabatic"]
    cfg = OmegaConf.load(os.path.join(REPO_ROOT, "configs", src))
    for key, value in grid.items():
        cfg.grid[key] = value
    cfg.run.pop("data_dir", None)
    cfg.run.name = "av9_00001"
    config = str(tmp_path / "tiny.yaml")
    OmegaConf.save(cfg, config)
    run, root = str(tmp_path / "run"), str(tmp_path / "data")
    common = ["--from-scratch", "--backend", "jax", "--block-size", "2", "--dataset", root, "--dataset-bits", "f32"]
    assert main(["run", config, *common, "--n-steps", "4", "--output-dir", run]) == 0
    traj = ds.trajectory_path(root, "av9_00001")
    assert ds.frame_bits(traj) == "f32" and os.path.exists(os.path.join(traj, "fields", "f", "000001.f32.bin"))
    meta = ds.load_metadata(traj)
    assert meta["quantization"] == "f32"
    with np.load(os.path.join(run, "step_000004.npz")) as ck:
        want = np.asarray(ds.df_to_real(ck["df"]), np.float32)
    got = ds.read_frame(ds.frame_path(traj, "timestep", 1, "f32"), meta["df_shape"])
    np.testing.assert_array_equal(got.ravel(), want.ravel())
    # a resumed leg keeps writing f32 frames, and the statistics read them
    assert main(["run", run, "--n-steps", "2"]) == 0
    assert os.path.exists(os.path.join(traj, "fields", "f", "000002.f32.bin"))
    meta = ds.load_metadata(traj)
    meta = ds.write_statistics(traj, float(meta["timesteps"][2]))
    axes = tuple(int(a) for a in meta["df_stats_agg_axes"])
    last = ds.read_frame(ds.frame_path(traj, "timestep", 2, "f32"), meta["df_shape"])
    np.testing.assert_allclose(meta["df_mean"], last.mean(axis=axes, keepdims=True), rtol=1e-4, atol=1e-7)


def test_reim_phi_frames_keep_every_ky_mode():
    rng = np.random.default_rng(0)
    phi = rng.standard_normal((3, 7, 6)) + 1j * rng.standard_normal((3, 7, 6))
    frame = ds.phi_to_reim(phi)
    assert frame.shape == (2, 7, 3, 6)
    np.testing.assert_allclose(ds.reim_to_phi(frame), phi, atol=1e-6)
    # the real frame keeps ky <= nky / 2 only
    real = np.moveaxis(np.fft.fftshift(np.fft.rfftn(ds.phi_to_real(phi), axes=(0, 2), norm="forward"), axes=0), 1, 0)
    np.testing.assert_allclose(real[..., 1:3], phi[..., 1:3], atol=1e-6)
    assert real.shape[-1] == 4


def test_writer_takes_run_ids_and_refuses_other_folders(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text("run: {}\n")
    monkeypatch.setattr(ds, "_static_metadata", lambda *args: {"phi_shape": (6, 3, 5), "source_config": str(config)})
    root, kinetic = str(tmp_path / "data"), types.SimpleNamespace(adiabatic_electrons=False)
    plain = ds.DatasetWriter(root, "kv9_00000", {}, kinetic, str(config))
    assert plain.static["phi_layout"] == "reim" and plain.static["phi_source"] == "solver_exact"
    for name in ("case", "av9_00000", "kv9_0000"):
        with pytest.raises(ValueError, match="not a run id"):
            ds.DatasetWriter(root, name, {}, kinetic, str(config))
    os.makedirs(os.path.join(root, "kv9_00001", "data"))
    with pytest.raises(FileExistsError, match="not a run folder"):
        ds.DatasetWriter(root, "kv9_00001", {}, kinetic, str(config))
    os.symlink(os.path.join(root, "kv9_00001"), os.path.join(root, "kv9_00002"))
    with pytest.raises(FileExistsError, match="symlink"):
        ds.DatasetWriter(root, "kv9_00002", {}, kinetic, str(config))
    assert os.listdir(os.path.join(root, "kv9_00001")) == ["data"]


def _tiny_kinetic(tmp_path, name):
    src, grid = CASES["kinetic"]
    cfg = OmegaConf.load(os.path.join(REPO_ROOT, "configs", src))
    for key, value in grid.items():
        cfg.grid[key] = value
    cfg.run.pop("data_dir", None)
    cfg.run.name = name
    cfg.solver.nlapar = False
    path = str(tmp_path / f"{name}.yaml")
    OmegaConf.save(cfg, path)
    return path


def test_trajectory_extends_from_its_restart_state(tmp_path):
    root = str(tmp_path / "data")
    common = ["--from-scratch", "--backend", "jax", "--dump-dt", "0.013", "--dataset", root]
    # reference: one leg to t = 0.065
    ref = _tiny_kinetic(tmp_path, "kv9_00001")
    assert main(["run", ref, *common, "--t-end", "0.065", "--output-dir", str(tmp_path / "ref_run")]) == 0
    # two legs: to t = 0.026 with an f64 restart state, then from the run folder alone
    case = _tiny_kinetic(tmp_path, "kv9_00000")
    first = str(tmp_path / "first_run")
    assert main(["run", case, *common, "--t-end", "0.026", "--resume-dtype", "f64", "--output-dir", first]) == 0
    traj, ref_traj = ds.trajectory_path(root, "kv9_00000"), ds.trajectory_path(root, "kv9_00001")
    with np.load(ds.resume_path(traj)) as r:
        assert r["df"].dtype == np.complex128 and float(r["time"]) == 2 * 0.013 and int(r["frame"]) == 1
    shutil.rmtree(first)
    second = str(tmp_path / "second_run")
    assert main(["run", traj, "--t-end", "0.065", "--output-dir", second]) == 0

    meta, want = ds.load_metadata(traj), ds.load_metadata(ref_traj)
    np.testing.assert_array_equal(meta["timesteps"], want["timesteps"])
    np.testing.assert_array_equal(meta["solver_steps"], want["solver_steps"])
    # f64 restart: the extension equals the uninterrupted run bitwise
    np.testing.assert_array_equal(meta["flux"], want["flux"])
    for i in range(len(meta["timesteps"])):
        for kind in ("timestep", "poten"):
            with open(ds.frame_path(traj, kind, i, "zstd16"), "rb") as a, open(ds.frame_path(ref_traj, kind, i, "zstd16"), "rb") as b:
                assert a.read() == b.read()
    with np.load(ds.resume_path(traj)) as r, np.load(os.path.join(second, "step_000015.npz")) as ck:
        # the leg's own restart state keeps the dtype its config carries
        assert r["df"].dtype == np.complex128 and int(r["frame"]) == 4
        np.testing.assert_array_equal(r["df"], ck["df"])
    assert "df_mean" in meta
    # the first leg ended at its t_end: the second one is an extension, in a segment of its own
    assert meta["extension_start"] == 2 and "extension_start" not in want
    np.testing.assert_array_equal(meta["fluxspec"], want["fluxspec"])
    man = _manifest(traj)
    assert man["command"]["configs"]["config.yaml"]["solver"]["t_end"] == 0.026
    assert man["command"]["configs"]["resume/config.yaml"]["solver"]["t_end"] == 0.065
    assert [s["frames"] for s in man["segments"]] == [[0, 1], [2, 4]] and man["extended"]["extension_start"] == 2
    assert OmegaConf.load(os.path.join(traj, "restart", "config.yaml")).solver.t_end == 0.065


def test_f32_restart_state_extends_the_trajectory_on_the_same_grid(tmp_path):
    root = str(tmp_path / "data")
    case = _tiny_kinetic(tmp_path, "kv9_00000")
    run = str(tmp_path / "run")
    common = ["--from-scratch", "--backend", "jax", "--dump-dt", "0.013", "--dataset", root]
    assert main(["run", case, *common, "--t-end", "0.026", "--output-dir", run]) == 0
    traj = ds.trajectory_path(root, "kv9_00000")
    with np.load(ds.resume_path(traj)) as r, np.load(os.path.join(run, "step_000006.npz")) as ck:
        assert r["df"].dtype == np.complex64
        np.testing.assert_array_equal(r["df"], ck["df"].astype(np.complex64))
    assert main(["run", "--resume-from", traj, os.path.join(traj, "restart", "config.yaml"),
                 "--n-blocks", "2", "--output-dir", str(tmp_path / "more")]) == 0
    meta = ds.load_metadata(traj)
    np.testing.assert_array_equal(meta["timesteps"], np.arange(1, 5) * 0.013)
    # a new run from scratch in another run directory does not overwrite the run folder
    with pytest.raises(FileExistsError, match="holds the run of"):
        main(["run", case, *common, "--t-end", "0.026", "--output-dir", str(tmp_path / "other")])
    assert len(ds.load_metadata(traj)["timesteps"]) == 4


def test_extension_keeps_the_trajectory_metadata(tmp_path):
    root = str(tmp_path / "data")
    case = _tiny_kinetic(tmp_path, "kv9_00000")
    common = ["--from-scratch", "--backend", "jax", "--dump-dt", "0.013", "--dataset", root]
    assert main(["run", case, *common, "--t-end", "0.026", "--output-dir", str(tmp_path / "run")]) == 0
    traj = ds.trajectory_path(root, "kv9_00000")
    meta = ds.load_metadata(traj)
    meta.update(phi_source_frames=np.array(["hybrid", "existing"]), phi_source="mixed",
                thinned_from=np.array([5, 6]), saturation_time=0.013, hand_label="saturated")
    ds.write_metadata(traj, meta)
    assert main(["run", traj, "--t-end", "0.052", "--output-dir", str(tmp_path / "more")]) == 0
    meta = ds.load_metadata(traj)
    assert len(meta["timesteps"]) == 4 and meta["hand_label"] == "saturated"
    assert meta["saturation_time"] == 0.013
    assert meta["phi_source_frames"].tolist() == ["hybrid", "existing", "solver_exact", "solver_exact"]
    assert meta["phi_source"] == "mixed" and meta["thinned_from"].tolist() == [5, 6, 7, 8]
    assert meta["flux"].shape[0] == 4 and "species" in meta


def test_linear_frames_are_spectral_with_a_species_axis(tmp_path):
    rng = np.random.default_rng(0)
    df = rng.standard_normal((4, 2, 3, 6, 5)) + 1j * rng.standard_normal((4, 2, 3, 6, 5))
    phi = rng.standard_normal((3, 6, 5)) + 1j * rng.standard_normal((3, 6, 5))
    ds.write_linear_frames(str(tmp_path), ds.linear_frames(df, phi))
    assert sorted(os.listdir(tmp_path)) == sorted(ds.LINEAR_FILES)
    lin = np.fromfile(tmp_path / "linear.bin", np.float32).reshape((2, 1, *df.shape))
    np.testing.assert_array_equal(lin[0, 0] + 1j * lin[1, 0], df.astype(np.complex64))
    pot = np.fromfile(tmp_path / "linear_poten.bin", np.float32).reshape((2, *phi.shape))
    np.testing.assert_array_equal(pot[0] + 1j * pot[1], phi.astype(np.complex64))
    meta = ds.linear_metadata(ds.linear_frames(df, phi), "run", 1.5)
    assert set(meta) <= set(TREE_PATHS) and meta["linear_shape"] == (2, 1, 4, 2, 3, 6, 5)
    assert meta["linear_poten_shape"] == (2, 3, 6, 5) and meta["linear_space"] == "spectral"


def test_a_linear_run_without_a_dataset_attaches_later_like_one_with_a_dataset(tmp_path):
    case = _tiny_kinetic(tmp_path, "kv9_00002")
    common = ["--from-scratch", "--backend", "jax"]
    for root in ("a", "b"):
        assert main(["run", case, *common, "--dump-dt", "0.013", "--t-end", "0.026", "--dataset", str(tmp_path / root),
                     "--output-dir", str(tmp_path / f"nl_{root}")]) == 0
    cfg = OmegaConf.load(case)
    cfg.solver.non_linear = False
    lin_case = str(tmp_path / "lin.yaml")
    OmegaConf.save(cfg, lin_case)
    out = str(tmp_path / "lin")
    assert main(["run", lin_case, *common, "--dump-dt", "0.013", "--t-end", "0.026", "--output-dir", out,
                 "--dataset", str(tmp_path / "a"), "--dataset-name", "kv9_00002"]) == 0
    out2 = str(tmp_path / "lin2")
    assert main(["run", lin_case, *common, "--dump-dt", "0.013", "--t-end", "0.026", "--output-dir", out2]) == 0
    assert main(["dataset-linear", ds.trajectory_path(str(tmp_path / "b"), "kv9_00002"), out2]) == 0

    a, b = (ds.trajectory_path(str(tmp_path / r), "kv9_00002") for r in ("a", "b"))
    for name in ds.LINEAR_FILES:
        assert open(os.path.join(a, "linear", name), "rb").read() == open(os.path.join(b, "linear", name), "rb").read()
    ma, mb = ds.load_metadata(a), ds.load_metadata(b)
    keys = [k for k in ma if k.startswith("linear_")]
    assert keys and all(np.array_equal(np.asarray(ma[k]), np.asarray(mb[k])) for k in keys if k != "linear_source")
    assert mb["linear_source"] == os.path.abspath(out2)


def test_metadata_keys_need_a_place_in_the_schema(tmp_path):
    with pytest.raises(KeyError, match="odd_key"):
        write_run(str(tmp_path), {"timesteps": np.zeros(1), "n_species": 1, "odd_key": 1}, {})
    assert not os.listdir(tmp_path)


def test_schema_tree_round_trips_and_matches_neugk():
    flat = {"timesteps": np.arange(2.0), "ion_temp_grad": np.ones(1), "ds": 0.1, "geometry": {"kxrh": np.ones(3)},
            "linear_hist_t": np.zeros(0), "linear_rms": np.float64(1.0), "df_mean": np.zeros(2),
            "df_stats_agg_axes": (2, 4), "sus_underresolved": True, "odd_key": 1}
    tree = nest_metadata(flat)
    assert tree["schema"] == SCHEMA_VERSION and tree["geometry"]["ds"] == 0.1 and "ds" not in flat["geometry"]
    assert tree["linear"]["history"]["t"].size == 0 and tree["stats"]["df"]["agg_axes"] == (2, 4)
    assert tree["flags"]["sus_underresolved"] and tree["extra"] == {"odd_key": 1}
    back = flatten_metadata(tree)
    assert back.keys() == flat.keys() and back["geometry"].keys() == flat["geometry"].keys()
    neugk = pytest.importorskip("neugk_jax.dataset.schema")
    assert neugk.TREE_VERSION == SCHEMA_VERSION and neugk.TREE_PATHS == TREE_PATHS
    assert neugk.FLUX_LABELS == ds.FLUX_LABELS and neugk.LIGHT_DROP_KEYS == ds.LIGHT_DROP_KEYS


@pytest.mark.parametrize("config,grid", [
    ("em/nl_em_waltz_b01.yaml", dict(nvpar=8, nmu=2, ns=8, nkx=11, nky=5)),
    ("adiabatic/nonlinear/itg_flat_density.yaml", dict(nvpar=8, nmu=2, ns=8, nkx=11, nky=6)),
])  # fmt: skip
def test_writer_output_passes_the_neugk_run_check(tmp_path, config, grid):
    check_run = pytest.importorskip("neugk_jax.dataset.schema").check_run
    cfg = OmegaConf.load(os.path.join(REPO_ROOT, "configs", config))
    for key, value in grid.items():
        cfg.grid[key] = value
    cfg.run.pop("data_dir", None)
    path = tmp_path / "case.yaml"
    OmegaConf.save(cfg, path)
    root, name = str(tmp_path / "data"), "kv9_00000" if "em/" in config else "av9_00000"
    assert main(["run", str(path), "--from-scratch", "--backend", "jax", "--n-steps", "20", "--block-size", "10",
                 "--output-dir", str(tmp_path / "run"), "--dataset", root, "--dataset-name", name]) == 0
    assert check_run(ds.trajectory_path(root, name)) == []


def test_no_frames_keeps_diagnostics_statistics_and_restart_across_legs(tmp_path):
    root = str(tmp_path / "data")
    common = ["--from-scratch", "--backend", "jax", "--dump-dt", "0.013", "--dataset", root]
    ref = _tiny_kinetic(tmp_path, "kv9_00001")
    assert main(["run", ref, *common, "--t-end", "0.065", "--resume-dtype", "f64", "--output-dir", str(tmp_path / "ref_run")]) == 0
    # legs without frame files: a stop at t = 0.039, the run directory resumed from an older snapshot, then extended
    case = _tiny_kinetic(tmp_path, "kv9_00000")
    run = str(tmp_path / "case_run")
    assert main(["run", case, *common, "--t-end", "0.039", "--resume-dtype", "f64", "--dataset-frames", "none",
                 "--save-dumps", "--output-dir", run]) == 0
    # the accumulator is kept for every snapshot, by solver step
    assert sorted(f for f in os.listdir(run) if f.startswith("dataset_stats_")) == [
        f"dataset_stats_{s:06d}.npz" for s in (3, 6, 9)]
    assert main(["run", run, "--resume-from", os.path.join(run, "step_000006.npz"), "--t-end", "0.039", "--overwrite"]) == 0
    traj, want_traj = ds.trajectory_path(root, "kv9_00000"), ds.trajectory_path(root, "kv9_00001")
    assert main(["run", traj, "--t-end", "0.065", "--output-dir", str(tmp_path / "more")]) == 0

    assert sorted(os.listdir(traj)) == ["conditions.json", "diagnostics.npz", "manifest.json", "restart"]
    meta, want = ds.load_metadata(traj), ds.load_metadata(want_traj)
    np.testing.assert_array_equal(meta["timesteps"], want["timesteps"])
    np.testing.assert_array_equal(meta["flux"], want["flux"])
    np.testing.assert_array_equal(meta["kyspec"], want["kyspec"])
    for key in ("df_mean", "df_var", "df_min", "df_max", "phi_mean", "phi_var", "phi_min", "phi_max"):
        np.testing.assert_allclose(meta[key], want[key], rtol=1e-5, atol=1e-7, err_msg=key)
    assert meta["frames_dropped_count"] == len(meta["timesteps"]) == 5 and len(meta["frames_dropped"]) == 10
    assert "frames_dropped" not in want and meta["extension_start"] == 3
    man = _manifest(traj)
    assert man["contents"] == ["diagnostics", "restart"] and not any(f["stored"] for f in man["frames"])
    with np.load(ds.resume_path(traj)) as r, np.load(ds.resume_path(want_traj)) as w:
        assert int(r["frame"]) == int(w["frame"]) == len(meta["timesteps"]) - 1
        np.testing.assert_array_equal(r["df"], w["df"])
    # a trajectory without frame files is not continued with frames, and has no frames to recompute statistics from
    with pytest.raises(ValueError, match="no frame files"):
        main(["run", traj, "--t-end", "0.078", "--dataset-frames", "all", "--output-dir", str(tmp_path / "x")])
    with pytest.raises(ValueError, match="no frame files"):
        ds.write_statistics(traj)
    # without the accumulator of the snapshot it resumes from, the run stops before it writes
    os.remove(os.path.join(run, "dataset_stats_000006.npz"))
    with pytest.raises(ValueError, match="no statistics accumulator at step 6"):
        main(["run", run, "--resume-from", os.path.join(run, "step_000006.npz"), "--t-end", "0.039", "--overwrite"])


def test_a_kill_after_a_snapshot_loses_no_frame(tmp_path, monkeypatch):
    from gyaradax.solver import driver

    class Killed(Exception):
        pass

    root = str(tmp_path / "data")
    common = ["--from-scratch", "--backend", "jax", "--dump-dt", "0.013", "--t-end", "0.065", "--dataset", root,
              "--dataset-frames", "none"]
    ref = _tiny_kinetic(tmp_path, "kv9_00001")
    assert main(["run", ref, *common, "--output-dir", str(tmp_path / "ref_run")]) == 0
    real = driver.save_dumps_fn

    def dies_after_snapshot_9(*args, **kwargs):
        out = real(*args, **kwargs)
        if kwargs.get("save_dumps") and int(np.asarray(args[4].step)) == 9:
            raise Killed
        return out

    monkeypatch.setattr(driver, "save_dumps_fn", dies_after_snapshot_9)
    case, run = _tiny_kinetic(tmp_path, "kv9_00000"), str(tmp_path / "run")
    with pytest.raises(Killed):
        main(["run", case, *common, "--output-dir", run])
    monkeypatch.setattr(driver, "save_dumps_fn", real)
    # the snapshot at step 9 has its frame, so the resumed run continues without a gap
    traj = ds.trajectory_path(root, "kv9_00000")
    assert ds.load_metadata(traj)["solver_steps"].tolist() == [3, 6, 9]
    open(os.path.join(traj, "manifest.json.tmp99999"), "w").close()
    assert main(["run", run]) == 0
    assert "manifest.json.tmp99999" not in os.listdir(traj)
    meta, want = (ds.load_metadata(ds.trajectory_path(root, n)) for n in ("kv9_00000", "kv9_00001"))
    np.testing.assert_array_equal(meta["timesteps"], want["timesteps"])
    for key in ("phi_mean", "phi_var", "df_mean", "df_var"):
        np.testing.assert_allclose(meta[key], want[key], rtol=1e-5, atol=1e-7, err_msg=key)


def test_cut_head_moves_frames_to_the_removed_frames_and_a_final_mark_ends_with_a_new_leg(tmp_path):
    root = str(tmp_path / "data")
    case = _tiny_kinetic(tmp_path, "kv9_00000")
    common = ["--from-scratch", "--backend", "jax", "--dump-dt", "0.013", "--dataset", root]
    assert main(["run", case, *common, "--t-end", "0.065", "--output-dir", str(tmp_path / "run")]) == 0
    traj = ds.trajectory_path(root, "kv9_00000")
    before = ds.load_metadata(traj)

    def path(kind, i):
        return ds.frame_path(traj, kind, i, "zstd16")

    frames = {i: (open(path("timestep", i), "rb").read(), open(path("poten", i), "rb").read()) for i in range(5)}

    assert main(["dataset-cut", traj, "--before", "0.03"]) == 0
    meta = ds.load_metadata(traj)
    np.testing.assert_array_equal(meta["timesteps"], before["timesteps"][2:])
    np.testing.assert_array_equal(meta["flux"], before["flux"][2:])
    assert meta["thinned_from"].tolist() == [2, 3, 4] and meta["clipped_t_start"] == before["timesteps"][2]
    assert "outcome" not in meta
    for sub in ("f", "phi"):
        assert len(os.listdir(os.path.join(traj, "fields", sub))) == 3
    for i in range(3):
        assert open(path("timestep", i), "rb").read() == frames[i + 2][0]
        assert open(path("poten", i), "rb").read() == frames[i + 2][1]
    man = _manifest(traj)
    assert man["removed_frames"] == {"count": 2, "t_range": [float(before["timesteps"][0]), float(before["timesteps"][1])], "passes": 1}
    assert man["restart"]["frame"] == 2 and len(man["frames"]) == 3
    with np.load(os.path.join(traj, "diagnostics.npz")) as z:
        assert z["removed.dropped_index"].tolist() == [0, 1]
        np.testing.assert_array_equal(z["removed.t"], before["timesteps"][:2])
        np.testing.assert_array_equal(z["removed.flux"], before["flux"][:2])
    with np.load(ds.resume_path(traj)) as r:
        assert int(r["frame"]) == 2
    phis = [np.frombuffer(frames[i][1], np.float32).reshape(2, *meta["phi_shape"]) for i in (2, 3, 4)]
    np.testing.assert_allclose(meta["phi_mean"], np.mean(phis, axis=0), rtol=1e-3, atol=1e-6)
    with pytest.raises(FileExistsError, match="cut before"):
        ds.cut_head(traj, 0.05)

    assert main(["dataset-final", traj, "--stopped", "decayed", "--message", "test"]) == 0
    meta = ds.load_metadata(traj)
    assert meta["outcome"]["final"] and meta["outcome"]["stopped"] == "decayed" and meta["outcome"]["frames"] == 3
    # a new leg past the config's end: an extension, and the trajectory is no longer final
    assert main(["run", traj, "--t-end", "0.078", "--output-dir", str(tmp_path / "more")]) == 0
    meta = ds.load_metadata(traj)
    assert len(meta["timesteps"]) == 4 and meta["extension_start"] == 3 and meta["outcome"]["final"] is False
    assert meta["thinned_from"].tolist() == [2, 3, 4, 5] and _manifest(traj)["removed_frames"]["count"] == 2
    with np.load(ds.resume_path(traj)) as r:
        assert int(r["frame"]) == 3


def test_a_dataset_run_names_its_backend_and_geometry_model(tmp_path):
    case = _tiny_kinetic(tmp_path, "kv9_00000")
    common = ["--from-scratch", "--dump-dt", "0.013", "--t-end", "0.026", "--dataset", str(tmp_path / "data"),
              "--output-dir", str(tmp_path / "run"), "--dry-run"]
    with pytest.raises(SystemExit, match="--backend jax or cuda"):
        main(["run", case, "--backend", "auto", *common])
    cfg = OmegaConf.load(case)
    del cfg.geometry["geometry_model"]
    OmegaConf.save(cfg, case)
    with pytest.raises(SystemExit, match="geometry_model"):
        main(["run", case, "--backend", "jax", *common])
    # without a dataset nothing changes
    assert main(["run", case, "--backend", "auto", *common[:5], *common[7:]]) == 0


def test_final_mark_drops_the_frames_of_a_stable_run_and_keeps_its_statistics(tmp_path):
    root = str(tmp_path / "data")
    case = _tiny_kinetic(tmp_path, "kv9_00000")
    common = ["--from-scratch", "--backend", "jax", "--dump-dt", "0.013", "--dataset", root]
    assert main(["run", case, *common, "--t-end", "0.039", "--output-dir", str(tmp_path / "run")]) == 0
    traj = ds.trajectory_path(root, "kv9_00000")
    want = ds.write_statistics(traj)

    assert main(["dataset-final", traj, "--stopped", "decayed", "--drop-frames"]) == 0
    meta = ds.load_metadata(traj)
    assert not os.path.exists(os.path.join(traj, "fields"))
    assert meta["outcome"]["final"] and meta["frames_dropped_count"] == len(want["timesteps"]) == 3
    np.testing.assert_array_equal(meta["flux"], want["flux"])
    for key in ("phi_mean", "phi_var", "df_mean", "df_var"):
        np.testing.assert_array_equal(meta[key], want[key], err_msg=key)
    assert all(not f["stored"] for f in _manifest(traj)["frames"])


def test_without_statistics_frames_can_leave_while_the_run_goes_on_and_a_final_mark_still_works(tmp_path):
    root = str(tmp_path / "data")
    case = _tiny_kinetic(tmp_path, "kv9_00001")
    cfg = OmegaConf.load(case)
    cfg.dataset = {**(cfg.get("dataset") or {}), "stats_from": float("inf")}
    OmegaConf.save(cfg, case)
    common = ["--from-scratch", "--backend", "jax", "--dump-dt", "0.013", "--dataset", root]
    assert main(["run", case, *common, "--t-end", "0.039", "--output-dir", str(tmp_path / "run")]) == 0
    traj = ds.trajectory_path(root, "kv9_00001")
    meta = ds.load_metadata(traj)
    assert "phi_mean" not in meta and "df_mean" not in meta
    shutil.rmtree(os.path.join(traj, "fields"))

    assert main(["dataset-final", traj, "--stopped", "stable", "--drop-frames"]) == 0
    meta = ds.load_metadata(traj)
    assert meta["outcome"]["final"] and meta["frames_dropped_count"] == 3 and "phi_mean" not in meta


def test_a_trajectory_without_flux_spectra_extends_with_nan_for_its_old_frames(tmp_path):
    root = str(tmp_path / "data")
    common = ["--from-scratch", "--backend", "jax", "--dump-dt", "0.013", "--dataset", root]
    case = _tiny_kinetic(tmp_path, "kv9_00000")
    assert main(["run", case, *common, "--t-end", "0.026", "--output-dir", str(tmp_path / "first")]) == 0
    traj = ds.trajectory_path(root, "kv9_00000")
    meta = ds.load_metadata(traj)
    meta.pop("fluxspec")
    ds.write_metadata(traj, meta)
    assert "fluxspec" not in ds.load_metadata(traj)
    assert main(["run", traj, "--t-end", "0.052", "--output-dir", str(tmp_path / "second")]) == 0
    spec = ds.load_metadata(traj)["fluxspec"]
    assert spec.shape[:2] == (4, 2) and np.isnan(spec[:2]).all() and np.isfinite(spec[2:]).all()


def test_heat_flux_spectrum_sums_to_the_em_heat_flux():
    from gyaradax.diagnostics.fluxes import heat_flux_spectrum
    from gyaradax.solver.driver import _diagnostics, gk_init
    from gyaradax.core.params import gkparams_from_config
    from gyaradax.geometry.geom import compute_geometry_from_config
    from gyaradax.operators.precompute import linear_precompute as precompute

    cfg = OmegaConf.load(os.path.join(REPO_ROOT, "configs", "em", "nl_em_apar.yaml"))
    cfg.grid.update({"nvpar": 8, "nmu": 2, "ns": 8, "nkx": 7, "nky": 4})
    params = gkparams_from_config(cfg)
    assert params.nlapar
    df, geom, _ = gk_init(compute_geometry_from_config(cfg), params)
    pre = precompute(geom, params)
    phi, fluxes = _diagnostics(df, geom, params, pre)
    spec = np.asarray(heat_flux_spectrum(df, phi, geom, params, pre))
    eflux = np.asarray(fluxes).reshape(spec.shape[0], 3)[:, 1]
    np.testing.assert_allclose(spec.sum(-1), eflux, rtol=1e-10, atol=1e-14)
