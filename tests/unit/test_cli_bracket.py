"""CUDA plane diagnostics with a simulated device probe."""

from types import SimpleNamespace

import pytest

from gyaradax import cli
from gyaradax.backends import _cuda
from gyaradax.core.params import GKParams
from gyaradax.diagnostics import telemetry


@pytest.fixture(autouse=True)
def plane_device(monkeypatch):
    monkeypatch.setenv("GYARADAX_BRACKET", "plane")
    monkeypatch.delenv("GYARADAX_BRACKET_MRAD", raising=False)
    monkeypatch.setattr(_cuda, "is_available", lambda: True)
    monkeypatch.setattr(_cuda, "_register_ffi", lambda: None)
    monkeypatch.setattr(_cuda, "_has_bracket_v6", False)
    monkeypatch.setattr(_cuda, "plane_mrad", lambda nkx: {85: 128, 191: 288}.get(nkx, 0))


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
    setup = dict(
        telemetry=True, params=GKParams(backend="cuda", non_linear=True, **options),
        df=SimpleNamespace(shape=(8, 2, 8, 85, 32)), pre={"ixzero": ixzero, "nl_mphi": 96},
        mesh=None, output_dir=".", config_path="run.yaml", resumed_from=None,
        start_step=0, n_steps=1, block_size=1, snapshot_every=1,
    )
    assert cli._run_telemetry(setup)["bracket"].startswith(expected)


def test_plane_info_filters_forced_padding(monkeypatch, capsys):
    monkeypatch.setenv("GYARADAX_BRACKET_MRAD", "288")
    monkeypatch.setattr(cli, "configure_runtime_env", lambda **kwargs: None)
    assert cli.main(["info"]) == 0
    output = capsys.readouterr().out
    assert "plane (288 x 96)" in output
    assert "128 x 96" not in output
    assert "requires mixed precision, supports ES and EM" in output
