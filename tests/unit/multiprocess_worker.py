"""One process of a multi-process CPU run, for ``test_multinode``.

Usage: ``multiprocess_worker.py PORT NPROC PID LOCAL_DEVICES SHAPE NODES OUT``,
with SHAPE and NODES as ``sp,vp,mu``. Process 0 saves df, phi and the fluxes after a few
steps to OUT.
"""

import os
import sys

port, nproc, pid, ndev = (int(a) for a in sys.argv[1:5])
shape = tuple(int(n) for n in sys.argv[5].split(","))
nodes = tuple(int(n) for n in sys.argv[6].split(","))
out = sys.argv[7]
os.environ["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={ndev}"
os.environ["JAX_PLATFORMS"] = "cpu"

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
if nproc > 1:
    jax.config.update("jax_cpu_collectives_implementation", "gloo")
    os.environ.update(
        JAX_COORDINATOR_ADDRESS=f"localhost:{port}", JAX_NUM_PROCESSES=str(nproc), JAX_PROCESS_ID=str(pid)
    )

from dataclasses import replace  # noqa: E402

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(_here, ".."), os.path.join(_here, "..", "..")]
from gyaradax import sharding  # noqa: E402

sharding.initialize()

from conftest import noisy_case  # noqa: E402

from gyaradax.solver.rk4 import gksolve  # noqa: E402

df, geometry, params, state = noisy_case(
    "em/nl_em_waltz_b01.yaml",
    dict(nvpar=8, nmu=4, ns=8, nkx=11, nky=3),
    dict(nlbpar=True, adaptive_dt=False),
    seed=11,
    backend="jax",
    mixed_precision=False,
)
params = replace(params, mesh_shape=shape, mesh_nodes=nodes)
mesh = sharding.build_mesh(params)
assert mesh is not None and mesh.devices.size == np.prod(shape), "the run is not sharded"
local = tuple(n // k for n, k in zip(shape, nodes))
corner = np.unravel_index(jax.process_index(), nodes)
block = mesh.devices[tuple(slice(c * n, (c + 1) * n) for c, n in zip(corner, local))]
assert {d.process_index for d in block.flat} == {jax.process_index()}, "a node is not one block"
grid = sharding.grid_shape_from(params, geometry)
pre = sharding.precompute_sharded(geometry, params, mesh, grid)
d = sharding.shard_df(np.asarray(df), mesh, grid)
run = jax.jit(lambda d, s, p: gksolve(d, geometry, params, s, n_steps=4, pre=p))
d, (phi, fluxes), *_ = run(d, state, pre)
host = {k: sharding.to_host(v) for k, v in (("df", d), ("phi", phi), ("fluxes", fluxes))}
if sharding.is_writer():
    np.savez(out, **host)
