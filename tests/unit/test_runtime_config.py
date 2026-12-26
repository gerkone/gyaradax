"""Tests for pre-JAX runtime environment configuration."""

from __future__ import annotations

import os

import pytest

from gyaradax.core.runtime_config import launched_processes, split_nodes
from tests.support.process import run_fresh_python
from workflows import runtime


@pytest.fixture(autouse=True)
def _restore_device_order(monkeypatch):
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.delenv("CUDA_DEVICE_ORDER")


def test_rollout_import_leaves_runtime_configuration_to_main() -> None:
    run_fresh_python(
        """
import os
import sys
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
sys.argv = ["run_gyaradax", "--device", "1"]
import workflows.em_validation.run_gyaradax
assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"
assert "jax" not in sys.modules
"""
    )


def test_device_sets_cuda_visible_devices(monkeypatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    runtime.configure_runtime_env(device=3)

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"


def test_device_sets_pci_order_unless_set(monkeypatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)

    runtime.configure_runtime_env(device=1)
    assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"

    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    runtime.configure_runtime_env(device=2)
    assert os.environ["CUDA_DEVICE_ORDER"] == "FASTEST_FIRST"


def test_device_warns_when_replacing_visible_devices(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")

    with pytest.warns(UserWarning, match="CUDA_VISIBLE_DEVICES=3"):
        runtime.configure_runtime_env(device=0)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"


def test_device_list_takes_precedence(monkeypatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    runtime.configure_runtime_env(device=3, device_list="0,2")

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,2"


def test_device_minus_one_leaves_existing_cuda_visible_devices(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")

    runtime.configure_runtime_env(device=-1)

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "7"


def test_preallocate_defaults_false_without_overriding_existing(monkeypatch) -> None:
    monkeypatch.delenv("XLA_PYTHON_CLIENT_PREALLOCATE", raising=False)

    runtime.configure_runtime_env()
    assert os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"

    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
    runtime.configure_runtime_env(preallocate=False)
    assert os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "true"


def test_preallocate_none_leaves_environment_untouched(monkeypatch) -> None:
    monkeypatch.delenv("XLA_PYTHON_CLIENT_PREALLOCATE", raising=False)

    runtime.configure_runtime_env(preallocate=None)

    assert "XLA_PYTHON_CLIENT_PREALLOCATE" not in os.environ


def test_multi_gpu_axes_append_existing_xla_flags(monkeypatch) -> None:
    monkeypatch.setenv("XLA_FLAGS", "--existing=true")

    runtime.configure_runtime_env(n_gpus_sp=1, n_gpus_vp=2, n_gpus_mu=1)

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


@pytest.mark.parametrize(
    "env, expected",
    [
        ({}, 1),
        ({"SLURM_NTASKS": "4"}, 1),
        ({"SLURM_NTASKS": "4", "SLURM_STEP_ID": "0"}, 4),
        ({"SLURM_NTASKS": "4", "SLURM_STEP_ID": "0", "SLURM_STEP_NUM_TASKS": "1"}, 1),
        ({"JAX_COORDINATOR_ADDRESS": "host:1", "JAX_NUM_PROCESSES": "2"}, 2),
    ],
    ids=["none", "batch-script", "step", "one-task-step", "coordinator"],
)
def test_launched_processes(monkeypatch, env, expected):
    for name in [name for name in os.environ if name.startswith(("SLURM_", "JAX_"))]:
        monkeypatch.delenv(name)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert launched_processes() == expected


def test_nodes_split_species_then_mu_and_never_vpar():
    assert split_nodes((2, 1, 4), 2) == (2, 1, 1)
    assert split_nodes((2, 2, 4), 4) == (2, 1, 2)
    assert split_nodes((1, 2, 4), 4) == (1, 1, 4)
    for mesh, nodes in (((1, 4, 1), 2), ((2, 1, 1), 4), ((1, 1, 1), 2)):
        with pytest.raises(ValueError, match="must divide sp"):
            split_nodes(mesh, nodes)
