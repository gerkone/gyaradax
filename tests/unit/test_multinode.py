"""Multi-node sharding: mesh layout, ordered sums and multi-process runs.

The multi-process test runs on CPU devices with the gloo collectives, so it
needs no GPU. The in-process tests on a mesh need at least 2 or 4 devices.
"""

import os
import re
import socket
import subprocess
import sys
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from conftest import HAS_CUDA, noisy_case, rel_l2  # type: ignore[import-not-found]

from gyaradax import sharding
from gyaradax.core.params import GKParams
from gyaradax.operators.precompute import linear_precompute

WORKER = os.path.join(os.path.dirname(__file__), "multiprocess_worker.py")


def _summing_all_reduces(hlo: str) -> list[str]:
    """Op names of the all-reduces in ``hlo`` whose reduction is an addition."""
    bodies: dict[str, str] = {}
    name = None
    for line in hlo.splitlines():
        if line and not line.startswith(" ") and "{" in line:
            name = line.split()[0]
            bodies[name] = ""
        elif name is not None:
            bodies[name] += line
    found = []
    for line in hlo.splitlines():
        if re.search(r" all-reduce(-start)?\(", line):
            comp = re.search(r"to_apply=([%\w.\-]+)", line)
            if comp and " add(" in bodies.get(comp.group(1), ""):
                op = re.search(r'op_name="([^"]+)"', line)
                found.append(op.group(1) if op else "")
    return found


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


def test_reduce_mode_checks():
    assert sharding.reduce_mode(GKParams()) == "psum"
    with pytest.raises(ValueError, match="must be one of"):
        sharding.reduce_mode(replace(GKParams(), parallel_reduce="tree"))
    with pytest.raises(NotImplementedError):
        sharding.reduce_mode(replace(GKParams(), parallel_reduce="ordered", disp_par_conserve=1))


def test_single_process_helpers():
    x = jnp.arange(6.0)
    np.testing.assert_array_equal(sharding.to_host(x), np.arange(6.0))
    assert sharding.is_writer()
    assert sharding.agree(True) is True


@pytest.mark.skipif(len(jax.devices()) < 4, reason="requires ≥4 devices")
def test_mesh_sum_ordered_adds_in_mesh_order():
    """The ordered sum is the left-to-right sum of the blocks in mesh order."""
    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("vp", "mu"))
    x = np.random.default_rng(0).standard_normal((4, 8)) * 10.0 ** np.arange(4)[:, None]

    def local(b):
        return sharding.mesh_sum(b[0], ("vp", "mu"), "ordered")[None]

    spec = PartitionSpec(("vp", "mu"))
    xs = jax.device_put(x, NamedSharding(mesh, spec))
    out = jax.jit(
        jax.shard_map(local, mesh=mesh, in_specs=spec, out_specs=PartitionSpec(), check_vma=False)
    )(xs)
    ref = ((x[0] + x[1]) + x[2]) + x[3]
    np.testing.assert_array_equal(np.asarray(out)[0], ref)


def _em_case():
    return noisy_case(
        "em/nl_em_waltz_b01.yaml",
        dict(nvpar=16, nmu=4, ns=16, nkx=21, nky=5),
        dict(nlbpar=True, adaptive_dt=False),
        seed=7,
        backend="jax",
        mixed_precision=False,
    )


@pytest.mark.skipif(len(jax.devices()) < 4, reason="requires ≥4 devices")
@pytest.mark.parametrize("backend", ["jax", "cuda"])
@pytest.mark.parametrize("shape", [(2, 2, 1), (1, 2, 2)])
def test_ordered_matches_single_device_without_summing_all_reduce(backend, shape):
    """Ordered sums match one device at round-off and leave no summing all-reduce.

    The one addition left is GSPMD taking one species out of the species-sharded
    df for the flux diagnostic: every term but one is zero, so it is exact.
    """
    from gyaradax.solver.rk4 import gksolve

    if backend == "cuda" and not HAS_CUDA:
        pytest.skip("CUDA not available")
    df, geometry, params, state = _em_case()
    params = replace(params, backend=backend)
    ref = gksolve(df, geometry, params, state, n_steps=3, pre=linear_precompute(geometry, params))
    sp = replace(
        params,
        parallel_reduce="ordered",
        mesh_shape=shape,
    )
    mesh = sharding.build_mesh(sp)
    grid = sharding.grid_shape_from(sp, geometry)
    pre = sharding.precompute_sharded(geometry, sp, mesh, grid)
    d = sharding.shard_df(df, mesh, grid)
    run = jax.jit(lambda d, s, p: gksolve(d, geometry, sp, s, n_steps=3, pre=p))
    out = run(d, state, pre)
    assert rel_l2(out[0], ref[0]) < 1e-12
    assert rel_l2(out[1][0], ref[1][0]) < 1e-12
    adds = _summing_all_reduces(run.lower(d, state, pre).compile().as_text())
    assert all(op.endswith("/squeeze") for op in adds), adds


@pytest.mark.skipif(len(jax.devices()) < 6, reason="requires ≥6 devices")
def test_ordered_three_species_with_mu_split():
    """Three species on a (3, 1, 2) mesh: the ordered sums match one device."""
    from gyaradax.solver.rk4 import gksolve

    df, geometry, params, state = noisy_case(
        "em/nl_em_waltz_b01.yaml",
        dict(nvpar=8, nmu=4, ns=8, nkx=11, nky=3),
        dict(nlbpar=True, adaptive_dt=False),
        seed=5,
        physics=dict(
            rlt=[9.0, 9.0, 3.0], rln=[3.0, 3.0, 1.0], mas=[1.0, 2.72e-4, 6.0],
            tmp=[1.0, 1.0, 1.0], de=[0.88, 1.0, 0.02], signz=[1.0, -1.0, 6.0],
        ),
        backend="jax",
        mixed_precision=False,
    )
    assert df.shape[0] == 3
    ref = gksolve(df, geometry, params, state, n_steps=3, pre=linear_precompute(geometry, params))
    sp = replace(params, parallel_reduce="ordered", mesh_shape=(3, 1, 2))
    mesh = sharding.build_mesh(sp)
    grid = sharding.grid_shape_from(sp, geometry)
    pre = sharding.precompute_sharded(geometry, sp, mesh, grid)
    out = jax.jit(lambda d, s, p: gksolve(d, geometry, sp, s, n_steps=3, pre=p))(
        sharding.shard_df(df, mesh, grid), state, pre
    )
    assert rel_l2(out[0], ref[0]) < 1e-12
    assert rel_l2(out[1][0], ref[1][0]) < 1e-12


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


def _run_workers(tmp_path, shape, nodes, mode, devices):
    n = int(np.prod(nodes))
    out = tmp_path / f"{mode}_{''.join(map(str, shape))}_{''.join(map(str, nodes))}.npz"
    port = str(_free_port())
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    procs = [
        subprocess.Popen(
            [sys.executable, WORKER, port, str(n), str(p), str(devices // n),
             ",".join(map(str, shape)), ",".join(map(str, nodes)), mode, str(out)],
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
def test_ordered_is_bitwise_across_node_splits(tmp_path, shape, nodes):
    """Two processes of two CPU devices give the bits of one process with four."""
    one = _run_workers(tmp_path, shape, (1, 1, 1), "ordered", 4)
    two = _run_workers(tmp_path, shape, nodes, "ordered", 4)
    for key in ("df", "phi", "fluxes"):
        np.testing.assert_array_equal(two[key].view(np.uint8), one[key].view(np.uint8))
