"""Multi-node sharding: mesh layout, host helpers and multi-process runs.

The multi-process test runs on CPU devices with the gloo collectives, so it
needs no GPU.
"""

import os
import socket
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax import sharding

WORKER = os.path.join(os.path.dirname(__file__), "multiprocess_worker.py")


def test_mesh_from_layout_rejects_nodes_that_do_not_divide():
    with pytest.raises(ValueError, match="do not divide"):
        sharding.mesh_from_layout((1, 3, 1), (1, 2, 1))


def test_mesh_from_layout_needs_one_process_per_node():
    with pytest.raises(RuntimeError, match="one process per node"):
        sharding.mesh_from_layout((1, 2, 1), (1, 2, 1))


def test_mesh_from_layout_rejects_too_many_devices():
    n = len(jax.devices()) + 1
    with pytest.raises(RuntimeError, match="visible"):
        sharding.mesh_from_layout((1, n, 1))


def test_single_process_helpers():
    x = jnp.arange(6.0)
    np.testing.assert_array_equal(sharding.to_host(x), np.arange(6.0))
    assert sharding.is_writer()
    assert sharding.agree(True) is True


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


def _run_workers(tmp_path, shape, nodes, devices):
    n = int(np.prod(nodes))
    out = tmp_path / f"{''.join(map(str, shape))}_{''.join(map(str, nodes))}.npz"
    port = str(_free_port())
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    procs = [
        subprocess.Popen(
            [sys.executable, WORKER, port, str(n), str(p), str(devices // n),
             ",".join(map(str, shape)), ",".join(map(str, nodes)), str(out)],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        for p in range(n)
    ]
    logs = [p.communicate(timeout=1200)[0] for p in procs]
    assert all(p.returncode == 0 for p in procs), "\n".join(logs)[-4000:]
    assert not any("Connection refused" in log for log in logs), "processes did not shut down cleanly"
    return np.load(out)


@pytest.mark.slow
@pytest.mark.parametrize(
    "shape, nodes", [((1, 2, 2), (1, 2, 1)), ((1, 2, 2), (1, 1, 2)), ((2, 2, 1), (2, 1, 1))]
)
def test_two_processes_match_one(tmp_path, shape, nodes):
    """Two processes of two CPU devices give the bits of one process with four (gloo sums in a fixed order)."""
    one = _run_workers(tmp_path, shape, (1, 1, 1), 4)
    two = _run_workers(tmp_path, shape, nodes, 4)
    for key in ("df", "phi", "fluxes"):
        np.testing.assert_array_equal(two[key].view(np.uint8), one[key].view(np.uint8))
