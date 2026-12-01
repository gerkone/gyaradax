"""gyaradax run --dataset: preprocessed frames, metadata, statistics and resume."""

import glob
import os
import pickle
import shutil

import numpy as np
import pytest
from omegaconf import OmegaConf

from gyaradax.io import dataset as ds
from gyaradax.io.schema import TREE_PATHS, SCHEMA_VERSION, flatten_metadata, nest_metadata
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


@pytest.mark.parametrize("kind", list(CASES))
def test_run_writes_preprocessed_trajectory(tmp_path, kind):
    src, grid = CASES[kind]
    cfg = OmegaConf.load(os.path.join(REPO_ROOT, "configs", src))
    for key, value in grid.items():
        cfg.grid[key] = value
    cfg.run.pop("data_dir", None)
    cfg.run.name = f"tiny_{kind}"
    if kind == "kinetic":
        cfg.solver.nlapar = False
    config = str(tmp_path / "tiny.yaml")
    OmegaConf.save(cfg, config)
    run, root = str(tmp_path / "run"), str(tmp_path / "data")
    common = ["--from-scratch", "--backend", "jax", "--block-size", "2", "--dataset", root]
    assert main(["run", config, *common, "--n-steps", "4", "--output-dir", run]) == 0

    traj = ds.trajectory_path(root, f"tiny_{kind}")
    with open(os.path.join(traj, "metadata.pkl"), "rb") as fh:
        tree = pickle.load(fh)
    assert tree["schema"] == SCHEMA_VERSION and "extra" not in tree
    assert tree["frames"]["solver_steps"].tolist() == [2, 4] and tree["params"]["n_species"] in (1, 2)
    meta = flatten_metadata(tree)
    assert meta.keys() == ds.load_metadata(traj).keys()
    assert meta["solver_steps"].tolist() == [2, 4]
    n_species = 2 if kind == "kinetic" else 1
    assert meta["n_species"] == n_species and len(meta["species"]) == n_species
    assert meta["df_shape"][:2] == (2, n_species) and meta["flux"].shape == (2, n_species, 3)
    assert meta["electron_species_index"] == (1 if kind == "kinetic" else -1)
    for key in ("ion_temp_grad", "density_grad", "electron_temp_grad", "temp_ratio", "eps", "coll_freq"):
        assert meta[key].shape == (1,)
    assert meta["df_mean"].ndim == len(meta["df_shape"]) and meta["phi_mean"].shape == (2, *meta["phi_shape"])
    assert meta["quantization"] == "bf16"
    assert set(meta["geometry"]) == {*ds.GEOMETRY_KEYS, "adiabatic", "beta", "nlapar", "nlbpar"}
    with open(os.path.join(traj, "metadata_light.pkl"), "rb") as fh:
        assert not {"df_mean", "phi_var"} & set(flatten_metadata(pickle.load(fh)))
    # bf16 loss tracker: phi and heat fluxes recomputed from the stored df
    assert meta["quant_flux_err"].shape == meta["flux"].shape and "quant_phi_err" not in meta
    assert np.all((meta["quant_phi_df_err"] > 1e-5) & (meta["quant_phi_df_err"] < 1e-1))
    eflux = list(meta["flux_labels"]).index("eflux")
    assert np.all(np.abs(meta["quant_flux_err"][..., eflux]) < 5e-2)

    # the last frame: df as the bf16 real-space transform of the final state, phi unrounded with every ky
    with np.load(os.path.join(run, "step_000004.npz")) as ck:
        want_df, want_phi = ds.df_frame_bits(ck["df"]), ds.phi_to_reim(ck["phi"])
    got_df = ds.read_frame(ds.frame_path(traj, "timestep", 1, "zstd16"), meta["df_shape"])
    got_phi = np.fromfile(ds.poten_path(traj, 1), np.float32).reshape(2, *meta["phi_shape"])
    np.testing.assert_array_equal(got_df.view(np.uint32).ravel() >> 16, want_df)
    np.testing.assert_array_equal(got_phi, want_phi)
    assert not glob.glob(os.path.join(traj, "data", "potenc_*")) and len(glob.glob(os.path.join(traj, "data", "poten_*"))) == 2
    assert meta["phi_layout"] == "reim" and meta["phi_source"] == "solver_exact"

    # resuming the run directory appends to the same trajectory
    assert main(["run", run, "--n-steps", "2"]) == 0
    with open(os.path.join(traj, "metadata.pkl"), "rb") as fh:
        meta = flatten_metadata(pickle.load(fh))
    assert meta["solver_steps"].tolist() == [2, 4, 6]
    assert OmegaConf.load(os.path.join(run, "config.yaml")).dataset.name == f"tiny_{kind}"

    # statistics can be recomputed over a later window: frames 1 and 2 only
    assert main(["dataset-stats", traj, "--from-time", str(float(meta["timesteps"][1]))]) == 0
    with open(os.path.join(traj, "metadata.pkl"), "rb") as fh:
        meta = flatten_metadata(pickle.load(fh))
    phis = [np.fromfile(ds.poten_path(traj, i), np.float32).reshape(2, *meta["phi_shape"]) for i in (1, 2)]
    np.testing.assert_allclose(meta["phi_mean"], np.mean(phis, axis=0), rtol=1e-3, atol=1e-6)
    assert meta["phi_mean"].dtype == np.float32 and "phic_mean" not in meta


def test_f32_frames_store_the_unrounded_df(tmp_path):
    src, grid = CASES["adiabatic"]
    cfg = OmegaConf.load(os.path.join(REPO_ROOT, "configs", src))
    for key, value in grid.items():
        cfg.grid[key] = value
    cfg.run.pop("data_dir", None)
    cfg.run.name = "tiny_f32"
    config = str(tmp_path / "tiny.yaml")
    OmegaConf.save(cfg, config)
    run, root = str(tmp_path / "run"), str(tmp_path / "data")
    common = ["--from-scratch", "--backend", "jax", "--block-size", "2", "--dataset", root, "--dataset-bits", "f32"]
    assert main(["run", config, *common, "--n-steps", "4", "--output-dir", run]) == 0
    traj = ds.trajectory_path(root, "tiny_f32")
    assert ds.frame_bits(traj) == "f32" and os.path.exists(os.path.join(traj, "data", "timestep_00001.bin"))
    meta = ds.load_metadata(traj)
    assert meta["quantization"] == "f32"
    with np.load(os.path.join(run, "step_000004.npz")) as ck:
        want = np.asarray(ds.df_to_real(ck["df"]), np.float32)
    got = ds.read_frame(ds.frame_path(traj, "timestep", 1, "f32"), meta["df_shape"])
    np.testing.assert_array_equal(got.ravel(), want.ravel())
    # a resumed leg keeps writing f32 frames, and the statistics read them
    assert main(["run", run, "--n-steps", "2"]) == 0
    assert os.path.exists(os.path.join(traj, "data", "timestep_00002.bin"))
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


def test_writer_stores_one_complex_potential_and_refuses_old_layouts(tmp_path, monkeypatch):
    monkeypatch.setattr(ds, "_static_metadata", lambda *args: {"phi_shape": (6, 3, 5)})
    config = tmp_path / "config.yaml"
    config.write_text("run: {}\n")
    root = str(tmp_path / "data")
    plain = ds.DatasetWriter(root, "plain", {}, None, str(config))
    assert plain.static["phi_layout"] == "reim" and plain.static["phi_source"] == "solver_exact"
    ds._claim(ds.trajectory_path(root, "old"), str(tmp_path))
    old = {"phi_shape": (6, 3, 5), "phi_layout": "real"}
    ds.write_metadata(ds.trajectory_path(root, "old"), old)
    with pytest.raises(ValueError, match="predates the schema"):
        ds.DatasetWriter(root, "old", {}, None, str(config))
    ds.write_metadata(ds.trajectory_path(root, "old"), {**old, "species": ("ion",)})
    with pytest.raises(ValueError, match="legacy real poten"):
        ds.DatasetWriter(root, "old", {}, None, str(config))


def test_writer_refuses_trajectories_of_other_runs(tmp_path):
    root, mine, other = tmp_path / "data", str(tmp_path / "run_a"), str(tmp_path / "run_b")
    traj = ds.trajectory_path(str(root), "case")
    ds._claim(traj, mine)
    ds._claim(traj, mine)
    with pytest.raises(FileExistsError, match="belongs to the run"):
        ds._claim(traj, other)
    # a stored trajectory without an owner, and a symlink to one
    stored = ds.trajectory_path(str(root), "stored")
    os.makedirs(os.path.join(stored, "data"))
    open(os.path.join(stored, "metadata.pkl"), "wb").close()
    with pytest.raises(FileExistsError, match="not written by a gyaradax run"):
        ds._claim(stored, mine)
    os.symlink(stored, ds.trajectory_path(str(root), "linked"))
    with pytest.raises(FileExistsError, match="symlink"):
        ds._claim(ds.trajectory_path(str(root), "linked"), mine)
    assert sorted(os.listdir(stored)) == ["data", "metadata.pkl"]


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


def test_trajectory_extends_from_its_resume_dump(tmp_path):
    root = str(tmp_path / "data")
    common = ["--from-scratch", "--backend", "jax", "--dump-dt", "0.013", "--dataset", root]
    # reference: one leg to t = 0.065
    ref = _tiny_kinetic(tmp_path, "ref")
    assert main(["run", ref, *common, "--t-end", "0.065", "--output-dir", str(tmp_path / "ref_run")]) == 0
    # two legs: to t = 0.026 with an f64 resume dump, then from the trajectory alone
    case = _tiny_kinetic(tmp_path, "case")
    first = str(tmp_path / "first_run")
    assert main(["run", case, *common, "--t-end", "0.026", "--resume-dtype", "f64", "--output-dir", first]) == 0
    traj = ds.trajectory_path(root, "case")
    with np.load(ds.resume_path(traj)) as r:
        assert r["df"].dtype == np.complex128 and float(r["time"]) == 2 * 0.013 and int(r["frame"]) == 1
    shutil.rmtree(first)
    second = str(tmp_path / "second_run")
    assert main(["run", traj, "--t-end", "0.065", "--output-dir", second]) == 0

    meta, want = ds.load_metadata(traj), ds.load_metadata(ds.trajectory_path(root, "ref"))
    np.testing.assert_array_equal(meta["timesteps"], want["timesteps"])
    np.testing.assert_array_equal(meta["solver_steps"], want["solver_steps"])
    # f64 resume: the extension equals the uninterrupted run bitwise
    np.testing.assert_array_equal(meta["flux"], want["flux"])
    for i in range(len(meta["timesteps"])):
        np.testing.assert_array_equal(
            ds.read_frame(ds.stored_frame(traj, "timestep", i), meta["df_shape"]),
            ds.read_frame(ds.stored_frame(ds.trajectory_path(root, "ref"), "timestep", i), meta["df_shape"]),
        )
        np.testing.assert_array_equal(
            np.fromfile(ds.poten_path(traj, i), np.float32),
            np.fromfile(ds.poten_path(ds.trajectory_path(root, "ref"), i), np.float32),
        )
    with np.load(ds.resume_path(traj)) as r, np.load(os.path.join(second, "step_000015.npz")) as ck:
        # the leg's own resume dump keeps the dtype its config carries
        assert r["df"].dtype == np.complex128 and int(r["frame"]) == 4
        np.testing.assert_array_equal(r["df"], ck["df"])
    assert "df_mean" in meta
    # the first leg ended at its t_end: the second one is an extension; config.yaml stays the first leg's
    assert meta["extension_start"] == 2 and "extension_start" not in want
    assert OmegaConf.load(os.path.join(traj, "config.yaml")).solver.t_end == 0.026
    assert OmegaConf.load(os.path.join(traj, "resume", "config.yaml")).solver.t_end == 0.065
    # the trajectory now belongs to the extending run
    with open(os.path.join(traj, ds.OWNER_FILE)) as fh:
        assert fh.read().strip() == second


def test_f32_resume_dump_extends_the_trajectory_on_the_same_grid(tmp_path):
    root = str(tmp_path / "data")
    case = _tiny_kinetic(tmp_path, "case")
    run = str(tmp_path / "run")
    common = ["--from-scratch", "--backend", "jax", "--dump-dt", "0.013", "--dataset", root]
    assert main(["run", case, *common, "--t-end", "0.026", "--output-dir", run]) == 0
    traj = ds.trajectory_path(root, "case")
    with np.load(ds.resume_path(traj)) as r, np.load(os.path.join(run, "step_000006.npz")) as ck:
        assert r["df"].dtype == np.complex64
        np.testing.assert_array_equal(r["df"], ck["df"].astype(np.complex64))
    assert main(["run", "--resume-from", traj, os.path.join(traj, "resume", "config.yaml"),
                 "--n-blocks", "2", "--output-dir", str(tmp_path / "more")]) == 0
    meta = ds.load_metadata(traj)
    np.testing.assert_array_equal(meta["timesteps"], np.arange(1, 5) * 0.013)
    # the original run directory no longer owns the trajectory
    with pytest.raises(FileExistsError, match="belongs to the run"):
        main(["run", run, "--t-end", "0.1"])


def test_extension_keeps_the_trajectory_metadata(tmp_path):
    root = str(tmp_path / "data")
    case = _tiny_kinetic(tmp_path, "case")
    common = ["--from-scratch", "--backend", "jax", "--dump-dt", "0.013", "--dataset", root]
    assert main(["run", case, *common, "--t-end", "0.026", "--output-dir", str(tmp_path / "run")]) == 0
    traj = ds.trajectory_path(root, "case")
    meta = ds.load_metadata(traj)
    meta.update(phi_source_frames=np.array(["hybrid", "existing"]), phi_source="mixed",
                thinned_from=np.array([5, 6]), linear_gamma=np.arange(3.0), hand_label="saturated")
    ds.write_metadata(traj, meta)
    assert main(["run", traj, "--t-end", "0.052", "--output-dir", str(tmp_path / "more")]) == 0
    meta = ds.load_metadata(traj)
    assert len(meta["timesteps"]) == 4 and meta["hand_label"] == "saturated"
    np.testing.assert_array_equal(meta["linear_gamma"], np.arange(3.0))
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


def test_metadata_keys_need_a_place_in_the_schema(tmp_path):
    with pytest.raises(KeyError, match="odd_key"):
        ds.write_metadata(str(tmp_path), {"timesteps": np.zeros(1), "odd_key": 1})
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
    assert neugk.SCHEMA_VERSION == SCHEMA_VERSION and neugk.TREE_PATHS == TREE_PATHS
    assert neugk.FLUX_LABELS == ds.FLUX_LABELS and neugk.LIGHT_DROP_KEYS == ds.LIGHT_DROP_KEYS


@pytest.mark.parametrize("config,grid", [
    ("em/nl_em_waltz_b01.yaml", dict(nvpar=8, nmu=2, ns=8, nkx=11, nky=5)),
    ("adiabatic/nonlinear/itg_flat_density.yaml", dict(nvpar=8, nmu=2, ns=8, nkx=11, nky=6)),
])  # fmt: skip
def test_writer_output_meets_the_neugk_contract(tmp_path, config, grid):
    check_trajectory = pytest.importorskip("neugk_jax.dataset.schema").check_trajectory
    cfg = OmegaConf.load(os.path.join(REPO_ROOT, "configs", config))
    for key, value in grid.items():
        cfg.grid[key] = value
    cfg.run.pop("data_dir", None)
    path = tmp_path / "case.yaml"
    OmegaConf.save(cfg, path)
    root = str(tmp_path / "data")
    assert main(["run", str(path), "--from-scratch", "--backend", "jax", "--n-steps", "20", "--block-size", "10",
                 "--output-dir", str(tmp_path / "run"), "--dataset", root, "--dataset-name", "case"]) == 0
    assert check_trajectory(ds.trajectory_path(root, "case")) == []


def test_no_frames_keeps_metadata_statistics_and_resume_across_legs(tmp_path):
    root = str(tmp_path / "data")
    common = ["--from-scratch", "--backend", "jax", "--dump-dt", "0.013", "--dataset", root]
    ref = _tiny_kinetic(tmp_path, "ref")
    assert main(["run", ref, *common, "--t-end", "0.065", "--resume-dtype", "f64", "--output-dir", str(tmp_path / "ref_run")]) == 0
    # two legs without frame files: a stop at t = 0.026, then the run directory resumed
    case = _tiny_kinetic(tmp_path, "case")
    run = str(tmp_path / "case_run")
    assert main(["run", case, *common, "--t-end", "0.026", "--resume-dtype", "f64", "--dataset-frames", "none", "--output-dir", run]) == 0
    assert main(["run", run, "--t-end", "0.065"]) == 0

    traj, want_traj = ds.trajectory_path(root, "case"), ds.trajectory_path(root, "ref")
    data = os.path.join(traj, "data")
    assert not os.path.isdir(data) or not os.listdir(data)
    meta, want = ds.load_metadata(traj), ds.load_metadata(want_traj)
    np.testing.assert_array_equal(meta["timesteps"], want["timesteps"])
    np.testing.assert_array_equal(meta["flux"], want["flux"])
    np.testing.assert_array_equal(meta["kyspec"], want["kyspec"])
    for key in ("df_mean", "df_var", "df_min", "df_max", "phi_mean", "phi_var", "phi_min", "phi_max"):
        np.testing.assert_allclose(meta[key], want[key], rtol=1e-5, atol=1e-7, err_msg=key)
    assert meta["frames_dropped_count"] == len(meta["timesteps"]) == 5 and len(meta["frames_dropped"]) == 10
    assert "frames_dropped" not in want
    with np.load(ds.resume_path(traj)) as r, np.load(ds.resume_path(want_traj)) as w:
        assert int(r["frame"]) == int(w["frame"]) == len(meta["timesteps"]) - 1
        np.testing.assert_array_equal(r["df"], w["df"])
    # a trajectory without frame files is not continued with frames, and has no frames to recompute statistics from
    with pytest.raises(ValueError, match="no frame files"):
        main(["run", run, "--t-end", "0.078", "--dataset-frames", "all"])
    with pytest.raises(ValueError, match="no frame files"):
        ds.write_statistics(traj)


def test_cut_head_keeps_the_dropped_frames_and_a_final_mark_ends_with_a_new_leg(tmp_path):
    root = str(tmp_path / "data")
    case = _tiny_kinetic(tmp_path, "case")
    common = ["--from-scratch", "--backend", "jax", "--dump-dt", "0.013", "--dataset", root]
    assert main(["run", case, *common, "--t-end", "0.065", "--output-dir", str(tmp_path / "run")]) == 0
    traj = ds.trajectory_path(root, "case")
    before = ds.load_metadata(traj)
    frames = {i: (open(ds.stored_frame(traj, "timestep", i), "rb").read(), open(ds.poten_path(traj, i), "rb").read())
              for i in range(5)}

    meta = ds.cut_head(traj, 0.03)
    np.testing.assert_array_equal(meta["timesteps"], before["timesteps"][2:])
    np.testing.assert_array_equal(meta["flux"], before["flux"][2:])
    assert meta["thinned_from"].tolist() == [2, 3, 4] and meta["clipped_t_start"] == before["timesteps"][2]
    assert meta["outcome"]["final"] and meta["outcome"]["stopped"] is None
    assert sorted(os.listdir(os.path.join(traj, "data"))) == sorted(
        [f"timestep_{i:05d}.zstd16.bin" for i in range(3)] + [f"poten_{i:05d}.bin" for i in range(3)])
    for i in range(3):
        assert open(ds.stored_frame(traj, "timestep", i), "rb").read() == frames[i + 2][0]
        assert open(ds.poten_path(traj, i), "rb").read() == frames[i + 2][1]
    with open(os.path.join(traj, ds.PRUNED_FILE), "rb") as fh:
        pruned = pickle.load(fh)
    assert pruned["dropped_index"].tolist() == [0, 1]
    np.testing.assert_array_equal(pruned["timesteps"], before["timesteps"][:2])
    np.testing.assert_array_equal(pruned["flux"], before["flux"][:2])
    phis = [np.frombuffer(frames[i][1], np.float32).reshape(2, *meta["phi_shape"]) for i in (2, 3, 4)]
    np.testing.assert_allclose(meta["phi_mean"], np.mean(phis, axis=0), rtol=1e-3, atol=1e-6)
    with pytest.raises(FileExistsError, match="cut before"):
        ds.cut_head(traj, 0.05)

    meta = ds.mark_final(traj, "decayed", "test")
    assert meta["outcome"]["final"] and meta["outcome"]["stopped"] == "decayed" and meta["outcome"]["frames"] == 3
    assert ds.load_metadata(traj)["outcome"] == meta["outcome"]
    # a new leg past the config's end: an extension, and the trajectory is no longer final
    assert main(["run", traj, "--t-end", "0.078", "--output-dir", str(tmp_path / "more")]) == 0
    meta = ds.load_metadata(traj)
    assert len(meta["timesteps"]) == 4 and meta["extension_start"] == 3 and meta["outcome"]["final"] is False
    assert meta["thinned_from"].tolist() == [2, 3, 4, 5]
    with np.load(ds.resume_path(traj)) as r:
        assert int(r["frame"]) == 3


def test_a_dataset_run_names_its_backend_and_geometry_model(tmp_path):
    case = _tiny_kinetic(tmp_path, "case")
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
