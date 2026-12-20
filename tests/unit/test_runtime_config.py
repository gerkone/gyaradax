"""Tests for pre-JAX runtime environment configuration."""

from __future__ import annotations

import importlib
import os
import sys

import pytest

from scripts import _runtime_config_loader


@pytest.fixture(autouse=True)
def _restore_device_order(monkeypatch):
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.delenv("CUDA_DEVICE_ORDER")


def test_runtime_config_module_does_not_import_jax(monkeypatch) -> None:
    monkeypatch.delitem(sys.modules, "jax", raising=False)

    importlib.reload(_runtime_config_loader)
    assert "jax" not in sys.modules


def test_device_sets_cuda_visible_devices(monkeypatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    _runtime_config_loader.configure_runtime_env(device=3)

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"


def test_device_sets_pci_order_unless_set(monkeypatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)

    _runtime_config_loader.configure_runtime_env(device=1)
    assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"

    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    _runtime_config_loader.configure_runtime_env(device=2)
    assert os.environ["CUDA_DEVICE_ORDER"] == "FASTEST_FIRST"


def test_device_warns_when_replacing_visible_devices(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")

    with pytest.warns(UserWarning, match="CUDA_VISIBLE_DEVICES=3"):
        _runtime_config_loader.configure_runtime_env(device=0)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"


def test_device_list_takes_precedence(monkeypatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    _runtime_config_loader.configure_runtime_env(device=3, device_list="0,2")

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,2"


def test_device_minus_one_leaves_existing_cuda_visible_devices(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")

    _runtime_config_loader.configure_runtime_env(device=-1)

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "7"


def test_preallocate_defaults_false_without_overriding_existing(monkeypatch) -> None:
    monkeypatch.delenv("XLA_PYTHON_CLIENT_PREALLOCATE", raising=False)

    _runtime_config_loader.configure_runtime_env()
    assert os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"

    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
    _runtime_config_loader.configure_runtime_env(preallocate=False)
    assert os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "true"


def test_preallocate_none_leaves_environment_untouched(monkeypatch) -> None:
    monkeypatch.delenv("XLA_PYTHON_CLIENT_PREALLOCATE", raising=False)

    _runtime_config_loader.configure_runtime_env(preallocate=None)

    assert "XLA_PYTHON_CLIENT_PREALLOCATE" not in os.environ


def test_multi_gpu_axes_append_existing_xla_flags(monkeypatch) -> None:
    monkeypatch.setenv("XLA_FLAGS", "--existing=true")

    _runtime_config_loader.configure_runtime_env(n_gpus_sp=1, n_gpus_vp=2, n_gpus_mu=1)

    xla_flags = os.environ["XLA_FLAGS"]
    assert xla_flags.startswith("--existing=true ")
    assert "--xla_gpu_enable_latency_hiding_scheduler=true" in xla_flags
    assert "--xla_gpu_enable_pipelined_all_reduce=true" in xla_flags
    assert "--xla_gpu_enable_pipelined_all_gather=true" in xla_flags
    assert "--xla_gpu_enable_while_loop_double_buffering=true" in xla_flags


def test_cli_config_mesh_sets_each_xla_flag_once(tmp_path, monkeypatch):
    from argparse import Namespace

    from gyaradax import cli

    path = tmp_path / "mesh.yaml"
    path.write_text("grid: {nvpar: 8, nmu: 4}\nsharding: {n_gpus_vp: 2}\n")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,2")
    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_enable_pipelined_all_reduce=false")
    args = Namespace(device=None, device_list=None, n_gpus_sp=0, n_gpus_vp=0, n_gpus_mu=0)
    for _ in range(2):
        assert cli._configure_env(args, [cli._peek_config(str(path))]) == (1, 2, 1)
    flags = os.environ["XLA_FLAGS"].split()
    assert len(flags) == len({flag.split("=")[0] for flag in flags}) == 4
    assert "--xla_gpu_enable_pipelined_all_reduce=false" in flags
