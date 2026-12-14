"""CUDA plane diagnostics with a simulated device probe."""

from types import SimpleNamespace

import pytest

from gyaradax import cli
from gyaradax.backends._cuda import CUDAOps
from gyaradax.backends.cuda import library
from gyaradax.core.params import GKParams
from gyaradax.diagnostics import telemetry


@pytest.fixture(autouse=True)
def plane_device(monkeypatch):
    monkeypatch.setenv("GYARADAX_BRACKET", "plane")
    monkeypatch.delenv("GYARADAX_BRACKET_MRAD", raising=False)
    monkeypatch.setattr(library, "is_available", lambda: True)
    monkeypatch.setattr(library, "register_ffi", lambda: None)
    monkeypatch.setattr(library, "has_bracket_v6", False)
    monkeypatch.setattr(library, "plane_mrad", lambda nkx: {85: 128, 191: 288}.get(nkx, 0))


@pytest.mark.parametrize(
    "options, ixzero, mrad, expected",
    [
        ({}, 42, "auto", "plane (128 x 96)"),
        ({"mixed_precision": False}, 42, "auto", "plane unavailable"),
        ({"nlapar": True}, 42, "auto", "plane (128 x 96)"),
        ({}, 41, "auto", "plane unavailable"),
        ({}, 42, "288", "plane unavailable"),
    ],
)
def test_plane_telemetry(monkeypatch, options, ixzero, mrad, expected):
    monkeypatch.setenv("GYARADAX_BRACKET_MRAD", mrad)
    monkeypatch.setattr(telemetry, "RunTelemetry", lambda path, info, devices: info)
    params = GKParams(backend="cuda", non_linear=True, **options)
    df = SimpleNamespace(shape=(8, 2, 8, 85, 32), ndim=5)
    pre = SimpleNamespace(
        grid=SimpleNamespace(ixzero=ixzero),
        spectral=SimpleNamespace(mphi=96),
        fields=SimpleNamespace(apar_chi_factor=None),
        native=None,
        sbp=None,
        collisions=None,
    )
    ops = CUDAOps(pre, mixed_precision=params.mixed_precision)
    if expected == "plane unavailable":
        with pytest.raises(ValueError, match="GYARADAX_BRACKET=plane"):
            ops.plan(df, params, pre)
        return
    plan = ops.plan(df, params, pre)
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
    monkeypatch.setenv("GYARADAX_BRACKET", "v5")  # telemetry must use the resolved plan
    assert cli._run_telemetry(setup)["bracket"].startswith(expected)


def test_plane_info_filters_forced_padding(monkeypatch, capsys):
    monkeypatch.setenv("GYARADAX_BRACKET_MRAD", "288")
    monkeypatch.setattr(cli, "configure_runtime_env", lambda **kwargs: None)
    assert cli.main(["info"]) == 0
    output = capsys.readouterr().out
    assert "plane (288 x 96)" in output
    assert "128 x 96" not in output
    assert "requires mixed precision, supports ES and EM" in output
