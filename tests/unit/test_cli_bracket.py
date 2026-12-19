"""CUDA bracket diagnostics with a simulated device probe."""

from types import SimpleNamespace

import jax
import pytest

from gyaradax import backends, cli
from gyaradax.backends._cuda import CUDAOps
from gyaradax.backends.cuda import library
from gyaradax.core.params import GKParams
from gyaradax.diagnostics import telemetry


@pytest.fixture(autouse=True)
def cuda_device(monkeypatch, fft_strides):
    monkeypatch.setattr(library, "is_available", lambda: True)
    monkeypatch.setattr(library, "register_ffi", lambda: None)
    monkeypatch.setattr(library, "device_sm", lambda: 900)
    monkeypatch.setattr(
        library, "cufftdx_build", lambda fp64, sm=None: ((800, 900), (128,) if fp64 else (96,))
    )


@pytest.mark.parametrize(
    "options, mrad, expected",
    [
        ({}, "auto", "cufftdx (128 x 96)"),
        ({"mixed_precision": False}, "auto", "cufftdx (128 x 128)"),
        ({"nlapar": True}, "288", "cufftdx (288 x 96)"),
    ],
)
def test_bracket_telemetry(monkeypatch, options, mrad, expected):
    monkeypatch.setenv("GYARADAX_BRACKET_MRAD", mrad)
    monkeypatch.setattr(telemetry, "RunTelemetry", lambda path, info, devices: info)
    params = GKParams(backend="cuda", non_linear=True, **options)
    df = SimpleNamespace(shape=(8, 2, 8, 85, 32), ndim=5)
    pre = SimpleNamespace(
        grid=SimpleNamespace(ixzero=42),
        spectral=SimpleNamespace(mphi=96, mrad=144),
        fields=SimpleNamespace(apar_chi_vfac=None),
        native=None,
        sbp=None,
        collisions=None,
    )
    ops = CUDAOps(pre, mixed_precision=params.mixed_precision)
    plan = ops.plan(df, params)
    precision = "mixed" if params.mixed_precision else "fp64"
    assert f"bracket={expected} {precision}" in str(plan)
    setup = dict(
        telemetry=True,
        solver=SimpleNamespace(params=params, ops=ops, plan=plan),
        initial=SimpleNamespace(df=df),
        output_dir=".",
        config_path="run.yaml",
        resumed_from=None,
        start_step=0,
        n_steps=1,
        block_size=1,
        snapshot_every=1,
    )
    monkeypatch.setenv("GYARADAX_BRACKET_MRAD", "native")
    assert cli._run_telemetry(setup)["bracket"] == expected


def test_bracket_info_by_precision(monkeypatch, capsys):
    monkeypatch.setattr(cli, "configure_runtime_env", lambda **kwargs: None)
    assert cli.main(["info"]) == 0
    output = capsys.readouterr().out
    assert "cuFFTDx rows, cuFFT columns (SM 80, 90)" in output
    assert "96 (nky <= 32)" in output
    assert "128 (nky <= 43)" in output


def test_jax_fft_layout_does_not_change_cuda_pytree(monkeypatch):
    monkeypatch.setattr(backends, "devices", lambda: [SimpleNamespace(platform="gpu")])
    pre = SimpleNamespace()
    for backend in ("jax", "cuda"):
        ops = [
            backends.create_ops(pre, GKParams(backend=backend, use_z2z=mode))
            for mode in (False, True)
        ]
        same = jax.tree.structure(ops[0]) == jax.tree.structure(ops[1])
        assert same == (backend == "cuda")
