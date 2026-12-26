"""gyaradax run on several processes: CPU devices with gloo collectives stand in for nodes."""

import json
import os
import socket
import subprocess
import sys

import numpy as np
import pytest
from omegaconf import OmegaConf

from tests.support.cases import REPO_ROOT, config_path

DEVICES = 4
OUTPUTS = ("fluxes", "fluxes_em", "growth", "kyspec", "kxspec", "dt_history", "step_000006")

GATHER = """
import numpy as np
from gyaradax import sharding
from gyaradax.core.params import GKParams
sharding.initialize()
mesh = sharding.build_mesh(GKParams(n_gpus_vp=2, n_gpus_mu=2).execution)
assert [d.process_index for d in mesh.devices.reshape(2, 2)[0]] == [0, 1]
shape = (4, 6, 5, 3, 7)
x = np.arange(np.prod(shape, dtype=float)).reshape(shape)
y = sharding.shard_df(x, mesh, sharding.GridShape(1, *shape))
assert not y.is_fully_addressable
for size in (1, x.nbytes // 2, x.nbytes):
    np.testing.assert_array_equal(sharding.to_host(y, chunk_bytes=size), x)
assert sharding.agree(sharding.is_writer())
"""


def _free_port():
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


def _launch(processes, *argv):
    """Output of each of ``processes`` interpreters that share ``DEVICES`` CPU devices."""
    local = DEVICES // processes
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "JAX_", "XLA_"))}
    env.update(
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"--xla_force_host_platform_device_count={local}",
        CUDA_VISIBLE_DEVICES=",".join(map(str, range(local))),
        PYTHONPATH=REPO_ROOT,
    )
    if processes > 1:
        env.update(
            JAX_CPU_COLLECTIVES_IMPLEMENTATION="gloo",
            JAX_COORDINATOR_ADDRESS=f"localhost:{_free_port()}",
            JAX_NUM_PROCESSES=str(processes),
        )
    launched = [
        subprocess.Popen(
            [sys.executable, *argv],
            env={**env, "JAX_PROCESS_ID": str(i)},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for i in range(processes)
    ]
    try:
        logs = [p.communicate(timeout=900)[0] for p in launched]
    finally:
        for p in launched:
            p.kill()
    assert not any(p.returncode for p in launched), "\n".join(logs)[-6000:]
    return logs


def _run(processes, *argv):
    return _launch(processes, "-m", "gyaradax.cli", "run", *argv)


def test_gather_in_slices_returns_the_whole_array():
    _launch(2, "-c", GATHER)


@pytest.mark.slow
@pytest.mark.parametrize("axes", [("sp", "mu"), ("vp", "mu")], ids=["split-species", "split-mu"])
@pytest.mark.parametrize("closure", ["sbp_4_2_linked", "native"])
def test_two_processes_match_one(tmp_path, axes, closure):
    """Compare a run, its restart and a step retry on the same four-device mesh."""
    cfg = OmegaConf.load(config_path("em/nl_em_waltz_b01.yaml"))
    cfg.grid.update(dict(nvpar=8, nmu=4, ns=9, nkx=11, nky=3))
    cfg.solver.update(backend="jax", amp_init=1.0, parallel_closure=closure)
    config = str(tmp_path / "tiny.yaml")
    OmegaConf.save(cfg, config)
    mesh = [arg for axis in axes for arg in (f"--n-gpus-{axis}", "2")]
    steps = ["--from-scratch", "--block-size", "2", "--n-steps", "4"]
    results = {}
    for processes in (1, 2):
        out = tmp_path / f"p{processes}"
        logs = _run(processes, config, *steps, *mesh, "--telemetry", "--output-dir", str(out))
        assert ["completed in" in log for log in logs] == [True, False][:processes]

        # an oversized proposal forces a retry in the first resumed step
        with np.load(out / "step_000004.npz") as data:
            oversized = {**data, "next_dt": np.array(3e-3)}
        np.savez(out / "step_000004.npz", **oversized)
        _run(processes, str(out), "--n-steps", "2")

        records = [json.loads(line) for line in (out / "run_info.jsonl").read_text().splitlines()]
        assert [(r["start_step"], r["nodes"]) for r in records] == [(0, processes), (4, processes)]
        assert [path.name for path in out.glob("step_*")] == ["step_000006.npz"]
        results[processes] = {}
        for name in OUTPUTS:
            with np.load(out / f"{name}.npz") as data:
                results[processes].update({f"{name}.{key}": data[key] for key in data.files})

    one, two = results[1], results[2]
    assert one.keys() == two.keys()
    assert np.any(one["step_000006.df"]) and one["dt_history.retries"][4] >= 1
    for key, value in one.items():
        atol = 1e-12 * np.nanmax(np.abs(value), initial=0.0)
        np.testing.assert_allclose(two[key], value, rtol=0, atol=atol, err_msg=key)
