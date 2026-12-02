"""Multi-GPU grid parallelism via JAX GSPMD.

All sharding-specific logic lives here. Most of the codebase is unaware of
the mesh: operations on `jax.Array`s with `NamedSharding` are partitioned
automatically by XLA's GSPMD under `jit`. The exceptions are the opaque CUDA
FFI kernels, the per-plane Poisson bracket and the stencils that couple velocity
points (vpar derivatives, collisions): the backends get the mesh from
``create_ops(mesh=...)`` and run those on the local blocks with ``velocity_map``,
exchanging neighbour planes with ``halo_planes`` / ``halo``.

Public API
----------
- ``initialize()``: start the multi-process runtime (one process per node).
- ``parse_parallel`` / ``plan`` / ``candidates``: the device layout of a run.
- ``build_mesh(params)``: mesh from GKParams, or None on single-device.
- ``shard_df(df, mesh, grid_shape)``: place the distribution function.
- ``shard_pre(pre, mesh, grid_shape)``: place the precompute pytree.
- ``is_active(mesh)``: helper for single-device early return.
- ``velocity_reduce`` / ``mesh_sum``: sums over sharded velocity axes, ``psum`` or ``ordered``.
- ``to_host(x)`` / ``is_writer()``: gather to numpy, and the process that writes files.

Single-device path: all helpers are idempotent no-ops when
``params.mesh_shape`` is (1, 1, 1).

Layout: the ``parallel`` config section asks for a number of GPUs;
``plan`` splits them over (species, vpar, mu) and over the nodes of the
allocation (``topology``) with a cost model, and ``shard-bench`` times the
candidates.

Partition convention (velocity-space sharding on the adiabatic path):

    (nvpar,  nmu,  ns,  nkx,  nky)            5D: ("vp", "mu", None, None, None)
    (nsp,   nvpar, nmu, ns,  nkx,  nky)      6D: ("sp", "vp", "mu", None, None, None)
    (ns,    nkx,   nky)                       field: replicated
    (9,     nvpar, nmu, ns)                   coll 5D: (None, "vp", "mu", None)
    (nsp,   9,     nvpar, nmu, ns)            coll 6D: (None, None, "vp", "mu", None)

Arrays whose shape doesn't match any of the above stay replicated.
"""

import math
from typing import Any, NamedTuple, Optional, TypeVar, cast

import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from gyaradax.core.runtime_config import RENAMED_KEYS, multi_process_launch, renamed_key_error
from gyaradax.core.state import Precompute


class GridShape(NamedTuple):
    """Grid dimensions used to classify arrays by shape match."""

    nsp: int
    nvpar: int
    nmu: int
    ns: int
    nkx: int
    nky: int


_AXIS_SP = "sp"
_AXIS_VP = "vp"
_AXIS_MU = "mu"
_AXES = (_AXIS_SP, _AXIS_VP, _AXIS_MU)

_P = TypeVar("_P", bound=Precompute)


REDUCE_MODES = ("psum", "ordered")
AXIS_NAMES = ("species", "vpar", "mu")
_NODE_AXES = ("species", "mu")

# cost model of plan() per rk4 step, refit with `gyaradax shard-bench` (docs/performance)
COST_POINT_S = 8.5e-10
COST_NODE_BW = 150e9
COST_NODE_LAT_S = 2e-5
COST_NET_BW = 20e9
COST_NET_LAT_S = 5e-5
MEMORY_BYTES_PER_POINT = 570.0


def initialize() -> None:
    """Start JAX's multi-process runtime when the job runs one process per node.

    Does nothing for a single process. A multi-process launch is a Slurm step
    with several tasks (``srun``) or a set ``JAX_COORDINATOR_ADDRESS`` (with
    ``JAX_NUM_PROCESSES`` and ``JAX_PROCESS_ID``). Each process takes every GPU
    in ``CUDA_VISIBLE_DEVICES`` (or the ids in ``JAX_LOCAL_DEVICE_IDS``), not
    the one GPU per task that Slurm detection assumes. At exit the processes
    meet at a barrier before the runtime shuts down. Call it before anything
    touches JAX's devices; a second call does nothing.
    """
    import os

    if jax.distributed.is_initialized() or not multi_process_launch():
        return
    local = None
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not os.environ.get("JAX_LOCAL_DEVICE_IDS") and visible.strip():
        local = list(range(len(visible.split(","))))
    count, index = os.environ.get("JAX_NUM_PROCESSES"), os.environ.get("JAX_PROCESS_ID")
    jax.distributed.initialize(
        num_processes=int(count) if count else None,
        process_id=int(index) if index else None,
        local_device_ids=local,
    )
    import atexit

    atexit.register(_shutdown)


def _shutdown() -> None:
    # barrier so that process 0 stops the coordination service last
    if not jax.distributed.is_initialized():
        return
    from jax.experimental import multihost_utils

    try:
        multihost_utils.sync_global_devices("gyaradax_exit")
    finally:
        jax.distributed.shutdown()


class Topology(NamedTuple):
    """GPUs of the allocation: nodes (one JAX process each) times GPUs per node."""

    nodes: int
    gpus_per_node: int
    memory_bytes: Optional[int] = None


def topology() -> Topology:
    """The allocation JAX sees, after :func:`initialize`."""
    counts: dict[int, int] = {}
    for d in jax.devices():
        counts[d.process_index] = counts.get(d.process_index, 0) + 1
    if len(set(counts.values())) != 1:
        raise RuntimeError(f"nodes hold different GPU counts {sorted(counts.values())}")
    memory = None
    stats = jax.local_devices()[0].memory_stats() or {}
    if "bytes_limit" in stats:
        memory = int(stats["bytes_limit"])
    return Topology(len(counts), next(iter(counts.values())), memory)


class ParallelRequest(NamedTuple):
    """The ``parallel`` config section: GPU count (None for all), optional splits, reduction."""

    gpus: Optional[int] = 1
    gpu_split: Optional[tuple[int, int, int]] = None
    node_split: Optional[tuple[str, ...]] = None
    reduce: str = "psum"


def check_old_keys(section: Any, where: str) -> None:
    """Fail on mesh keys that were renamed, naming the new key."""
    for key in section or {}:
        if key in RENAMED_KEYS:
            raise ValueError(renamed_key_error(where, key))


def parse_parallel(section: Any) -> ParallelRequest:
    """Read a ``parallel`` config section (a mapping, or None for no section).

    ``gpus`` defaults to 1; ``gpus: all`` (None here) takes every GPU in the
    allocation. ``gpu_split`` and ``node_split`` default to ``auto`` (None) and
    ``reduce`` to ``psum``.
    """
    if section is None:
        return ParallelRequest()
    section = dict(section)
    check_old_keys(section, "parallel")
    unknown = set(section) - {"gpus", "gpu_split", "node_split", "reduce"}
    if unknown:
        raise ValueError(f"unknown parallel key(s) {sorted(unknown)}")
    gpus = section.get("gpus", 1)
    if gpus == "all":
        gpus = None
    elif isinstance(gpus, str) and not gpus.isdigit():
        raise ValueError(f"parallel.gpus is a count or all, not {gpus!r}")
    else:
        gpus = int(gpus)
    if gpus is not None and gpus < 1:
        raise ValueError(f"parallel.gpus must be >= 1, not {gpus}")
    split = section.get("gpu_split", "auto")
    if split in (None, "auto"):
        gpu_split = None
    else:
        split = dict(split)
        bad = set(split) - set(AXIS_NAMES)
        if bad:
            raise ValueError(f"parallel.gpu_split axes are {AXIS_NAMES}, not {sorted(bad)}")
        gpu_split = cast(tuple[int, int, int], tuple(int(split.get(a, 1)) for a in AXIS_NAMES))
    node = section.get("node_split", "auto")
    if node in (None, "auto"):
        node_split = None
    else:
        node_split = tuple(str(a) for a in node)
        bad = [a for a in node_split if a not in AXIS_NAMES]
        if bad:
            raise ValueError(f"parallel.node_split axes are {AXIS_NAMES}, not {bad}")
    reduce = str(section.get("reduce", "psum"))
    if reduce not in REDUCE_MODES:
        raise ValueError(f"parallel.reduce must be one of {REDUCE_MODES}, not {reduce!r}")
    return ParallelRequest(gpus, gpu_split, node_split, reduce)


class GridFacts(NamedTuple):
    """Grid sizes and switches the planner needs."""

    nsp: int
    nvpar: int
    nmu: int
    ns: int = 1
    nkx: int = 1
    nky: int = 1
    collisions: bool = False
    n_fields: int = 1


class Layout(NamedTuple):
    """A device layout: GPUs and nodes per axis (species, vpar, mu), with its model cost."""

    shape: tuple[int, int, int]
    nodes: tuple[int, int, int]
    step_s: float
    memory_bytes: float

    def describe(self, reduce: str = "psum") -> str:
        n = math.prod(self.shape)
        n_nodes = math.prod(self.nodes)
        split = ", ".join(f"{a} {k}" for a, k in zip(AXIS_NAMES, self.shape))
        across = ", ".join(f"{a} {k}" for a, k in zip(AXIS_NAMES, self.nodes) if k > 1) or "none"
        return (
            f"{n} GPU(s) on {n_nodes} node(s) x {n // n_nodes}; split {split}; "
            f"across nodes: {across}; reduce {reduce}; model {self.step_s * 1e3:.1f} ms/step, "
            f"{self.memory_bytes / 2**30:.1f} GiB/GPU"
        )


def _valid_split(shape, grid: GridFacts) -> Optional[str]:
    s, v, m = shape
    if grid.nsp % s:
        return f"species {s} does not divide the {grid.nsp} species"
    if grid.nmu % m:
        return f"mu {m} does not divide nmu={grid.nmu}"
    if v > 1 and (grid.nvpar % v or grid.nvpar // v < 2):
        return f"vpar {v} must divide nvpar={grid.nvpar} and leave >= 2 vpar points per GPU"
    return None


def _node_layout(shape, n_nodes: int, order) -> Optional[tuple[int, int, int]]:
    nodes = [1, 1, 1]
    left = n_nodes
    for axis in order:
        i = AXIS_NAMES.index(axis)
        nodes[i] = math.gcd(left, shape[i])
        left //= nodes[i]
    return cast(tuple[int, int, int], tuple(nodes)) if left == 1 else None


def _cost(shape, nodes, grid: GridFacts, reduce: str) -> tuple[float, float]:
    s, v, m = shape
    plane = grid.ns * grid.nkx * grid.nky * 16
    points = grid.nsp * grid.nvpar * grid.nmu * grid.ns * grid.nkx * grid.nky / math.prod(shape)
    t = points * COST_POINT_S
    stages = 4
    if v > 1:
        width = 3 if grid.collisions else 2
        t += stages * 2 * (width * plane * grid.nsp / s * grid.nmu / m / COST_NODE_BW + COST_NODE_LAT_S)
    if m > 1 and grid.collisions:
        bw, lat = (COST_NET_BW, COST_NET_LAT_S) if nodes[2] > 1 else (COST_NODE_BW, COST_NODE_LAT_S)
        t += stages * 2 * (plane * grid.nsp / s * grid.nvpar / v / bw + lat)
    n = math.prod(shape)
    if n > 1:
        bw, lat = (COST_NET_BW, COST_NET_LAT_S) if math.prod(nodes) > 1 else (COST_NODE_BW, COST_NODE_LAT_S)
        moment = grid.n_fields * plane
        volume = n * moment if reduce == "ordered" else 2 * moment
        t += stages * (volume / bw + lat)
    return t, points * MEMORY_BYTES_PER_POINT


def candidates(gpus: int, grid: GridFacts, topo: Topology, request: ParallelRequest = ParallelRequest()):
    """Every valid layout of ``gpus`` GPUs, cheapest first by the cost model.

    Across nodes only the species and mu axes are split (species first unless
    ``request.node_split`` gives another order); vpar halos stay inside a node.
    Ties go to the larger species split, then the larger mu split.

    Returns:
        A list of :class:`Layout`, empty when none is valid.
    """
    n_nodes = gpus // topo.gpus_per_node if gpus > topo.gpus_per_node else 1
    order = request.node_split if request.node_split is not None else _NODE_AXES
    shapes = [request.gpu_split] if request.gpu_split is not None else [
        (s, gpus // (s * m), m)
        for s in range(1, gpus + 1) if gpus % s == 0
        for m in range(1, gpus // s + 1) if (gpus // s) % m == 0
    ]
    out = []
    for shape in shapes:
        if math.prod(shape) != gpus or _valid_split(shape, grid):
            continue
        nodes = _node_layout(shape, n_nodes, order)
        if nodes is None:
            continue
        out.append(Layout(shape, nodes, *_cost(shape, nodes, grid, request.reduce)))
    return sorted(out, key=lambda c: (c.step_s, -c.shape[0], -c.shape[2]))


def plan(request: ParallelRequest, grid: GridFacts, topo: Topology) -> Layout:
    """The device layout of a run: the requested GPUs, split by the cost model.

    Args:
        request: The ``parallel`` config section.
        grid: Grid sizes.
        topo: The allocation (:func:`topology`).

    Returns:
        The cheapest valid :class:`Layout`, or the forced ``gpu_split``. Raises
        ``ValueError`` with the reason when the GPUs or a forced split do not fit.
    """
    total = topo.nodes * topo.gpus_per_node
    gpus = total if request.gpus is None else request.gpus
    if gpus > total:
        raise ValueError(
            f"parallel.gpus={gpus} but the allocation has {total} GPU(s) "
            f"({topo.nodes} node(s) x {topo.gpus_per_node})"
        )
    if gpus > topo.gpus_per_node and gpus % topo.gpus_per_node:
        raise ValueError(
            f"parallel.gpus={gpus} is not a whole number of nodes of {topo.gpus_per_node} GPUs"
        )
    used = max(1, gpus // topo.gpus_per_node)
    if topo.nodes > 1 and used != topo.nodes:
        raise ValueError(
            f"parallel.gpus={gpus} uses {used} of the {topo.nodes} nodes the job runs on; "
            f"start it on {used} node(s)"
        )
    if request.node_split is not None and "vpar" in request.node_split:
        raise ValueError("parallel.node_split cannot hold vpar: vpar halos stay inside a node")
    if request.gpu_split is not None:
        problem = _valid_split(request.gpu_split, grid)
        if math.prod(request.gpu_split) != gpus:
            problem = f"it holds {math.prod(request.gpu_split)} GPUs, not parallel.gpus={gpus}"
        if problem:
            raise ValueError(f"parallel.gpu_split {dict(zip(AXIS_NAMES, request.gpu_split))}: {problem}")
    found = candidates(gpus, grid, topo, request)
    if not found:
        if request.gpu_split is not None:
            raise ValueError(
                f"parallel.gpu_split {dict(zip(AXIS_NAMES, request.gpu_split))} cannot span "
                f"{used} nodes on the node_split axes {request.node_split or _NODE_AXES}"
            )
        raise ValueError(
            f"cannot split {gpus} GPUs over species ({grid.nsp}), vpar ({grid.nvpar}) and "
            f"mu ({grid.nmu}) on {used} node(s); choose a GPU count that divides "
            "nsp * nmu * nvpar / 2, with the node count dividing nsp * nmu"
        )
    return found[0]


def layout(params) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """GPUs and nodes per mesh axis (species, vpar, mu) of the run parameters."""
    shape = tuple(int(n) for n in getattr(params, "mesh_shape", (1, 1, 1)))
    nodes = tuple(int(n) for n in getattr(params, "mesh_nodes", (1, 1, 1)))
    return cast(tuple[int, int, int], shape), cast(tuple[int, int, int], nodes)


def reduce_mode(params) -> str:
    """How sums over sharded velocity axes are formed: ``psum`` or ``ordered``."""
    mode = str(getattr(params, "parallel_reduce", "psum"))
    if mode not in REDUCE_MODES:
        raise ValueError(f"parallel.reduce must be one of {REDUCE_MODES}, not {mode!r}")
    if mode == "ordered" and int(getattr(params, "disp_par_conserve", 0)):
        raise NotImplementedError("parallel.reduce: ordered does not cover disp_par_conserve yet")
    return mode


def build_mesh(params) -> Optional[Mesh]:
    """Device mesh with axes (sp, vp, mu) from ``params.mesh_shape`` and ``params.mesh_nodes``.

    Args:
        params: Run parameters.

    Returns:
        The mesh (:func:`mesh_from_layout`), or None for one device.
    """
    shape, nodes = layout(params)
    if math.prod(shape) == 1:
        return None
    return mesh_from_layout(shape, nodes)


def mesh_from_layout(shape, nodes=(1, 1, 1)) -> Mesh:
    """Mesh with axes (sp, vp, mu) of ``shape`` devices, spread over ``nodes`` nodes per axis.

    One JAX process runs per node (:func:`initialize`). Each node holds a
    contiguous block of the mesh, ``shape / nodes`` devices per axis, so only the
    axes with more than one node cross the network. Node ``p`` (the process
    index) sits at the row-major position ``p`` of the ``nodes`` grid, and its
    devices fill the block in id order. On one process with one node the mesh
    takes the first devices in JAX's order, as before.

    Args:
        shape: Devices per axis (sp, vp, mu).
        nodes: Nodes per axis; each divides the matching ``shape``.

    Returns:
        The mesh. Raises when the layout does not match the devices or processes
        JAX sees.
    """
    import numpy as np

    shape = tuple(int(n) for n in shape)
    nodes = tuple(int(n) for n in nodes)
    for a, d, n in zip(_AXES, shape, nodes):
        if n < 1 or d % n:
            raise ValueError(f"{n} node(s) on axis {a} do not divide its {d} device(s)")
    total = math.prod(shape)
    n_nodes = math.prod(nodes)
    if n_nodes == 1 and jax.process_count() == 1:
        devices = jax.devices()
        if total > len(devices):
            raise RuntimeError(
                f"requested {total} devices ({shape[0]}×{shape[1]}×{shape[2]}) but "
                f"only {len(devices)} are visible to JAX"
            )
        return Mesh(np.asarray(devices[:total], dtype=object).reshape(shape), _AXES)
    if jax.process_count() != n_nodes:
        raise RuntimeError(
            f"the layout spans {n_nodes} node(s) ({nodes[0]}×{nodes[1]}×{nodes[2]}) but "
            f"{jax.process_count()} JAX process(es) run; start one process per node"
        )
    local = tuple(d // n for d, n in zip(shape, nodes))
    per_node = math.prod(local)
    by_process: dict[int, list] = {}
    for d in jax.devices():
        by_process.setdefault(d.process_index, []).append(d)
    dev_np = np.empty(shape, dtype=object)
    for proc in range(n_nodes):
        own = sorted(by_process.get(proc, []), key=lambda d: d.id)
        if len(own) < per_node:
            raise RuntimeError(
                f"node {proc} has {len(own)} device(s) but the layout needs {per_node} "
                f"per node ({local[0]}×{local[1]}×{local[2]})"
            )
        corner = np.unravel_index(proc, nodes)
        block = tuple(slice(c * n, (c + 1) * n) for c, n in zip(corner, local))
        dev_np[block] = np.asarray(own[:per_node], dtype=object).reshape(local)
    return Mesh(dev_np, _AXES)


def is_writer() -> bool:
    """True on the process that writes files (process 0)."""
    return jax.process_index() == 0


def agree(value: bool) -> bool:
    """Process 0's ``value`` on every process, so all take the same branch."""
    if jax.process_count() == 1:
        return value
    from jax.experimental import multihost_utils

    return bool(multihost_utils.broadcast_one_to_all(value))


def to_host(x, chunk_bytes: int = 1 << 30):
    """A numpy copy of ``x``, gathered from every process when it spans several.

    Every process must call it for a multi-process array (it is a collective).
    The gather replicates what it moves on every device, so a large array is
    gathered in slices of at most ``chunk_bytes`` along an axis that is not
    sharded.

    Args:
        x: Array.
        chunk_bytes: Largest slice gathered at once.

    Returns:
        The whole array as numpy.
    """
    import numpy as np

    if not (isinstance(x, jax.Array) and not x.is_fully_addressable and not x.is_fully_replicated):
        return np.asarray(x)
    from jax.experimental import multihost_utils

    spec = tuple(getattr(x.sharding, "spec", ())) + (None,) * x.ndim
    free = [a for a in range(x.ndim) if spec[a] is None and x.shape[a] > 1]
    if x.nbytes <= chunk_bytes or not free:
        return np.asarray(multihost_utils.process_allgather(x, tiled=True))
    axis = free[-1]
    step = max(1, x.shape[axis] * chunk_bytes // x.nbytes)
    out = np.empty(x.shape, x.dtype)
    for a in range(0, x.shape[axis], step):
        idx = (slice(None),) * axis + (slice(a, min(a + step, x.shape[axis])),)
        out[idx] = np.asarray(multihost_utils.process_allgather(x[idx], tiled=True))
    return out


def mesh_sum(x, axes, mode: str = "psum"):
    """Inside ``shard_map``: the sum of ``x`` over the mesh axes ``axes``.

    ``psum`` leaves the order of the additions to the collective library, which
    can change with the placement of the devices. ``ordered`` gathers the
    partial sums and adds them in mesh order on every device, so the result
    only depends on the mesh shape.

    Args:
        x: Local partial sum.
        axes: Mesh axis names.
        mode: ``psum`` or ``ordered``.

    Returns:
        The sum, the same on every device of the group.
    """
    if mode == "psum":
        return jax.lax.psum(x, axes)
    parts = jax.lax.all_gather(x, axes)
    total = parts[0]
    for i in range(1, parts.shape[0]):
        total = total + parts[i]
    return total


def _moment_spec(x) -> tuple:
    # (..., [sp], vp, mu, s, kx, ky): trailing alignment, broadcast dims stay whole
    names = (_AXIS_SP, _AXIS_VP, _AXIS_MU, None, None, None)
    lead = (None,) * max(x.ndim - len(names), 0)
    dims = lead + names[max(len(names) - x.ndim, 0) :]
    return tuple(None if x.shape[d] == 1 else a for d, a in enumerate(dims))


def velocity_reduce(fn, args, params, keep_species: bool = False):
    """``fn(*args)``, where ``fn`` sums its arguments over the velocity axes.

    With ``sharding.reduce: ordered`` on a mesh, ``fn`` runs on each device's
    block and the partial results are added with :func:`mesh_sum` in mesh
    order. Otherwise ``fn`` runs on the whole arrays, as before.

    Args:
        fn: Reduction over vpar and mu (and the species unless ``keep_species``);
            it may also sum over s, kx and ky.
        args: Arrays laid out as (..., [species], vpar, mu, s, kx, ky).
        params: Run parameters, or None.
        keep_species: The output keeps a leading species axis.

    Returns:
        The reduced array.
    """
    mesh = build_mesh(params) if params is not None else None
    if mesh is None or reduce_mode(params) != "ordered":
        return fn(*args)
    specs = [_moment_spec(x) for x in args]
    used = {a for s in specs for a in s if a is not None}
    kept = (_AXIS_SP,) if keep_species and _AXIS_SP in used else ()
    summed = tuple(a for a in _AXES if a in used and a not in kept)

    def local(*xs):
        part = fn(*xs)
        return mesh_sum(part, summed, "ordered") if summed else part

    return velocity_map(local, mesh, args, specs, PartitionSpec(*kept))


def is_active(mesh: Optional[Mesh]) -> bool:
    """True when a non-trivial (multi-device) mesh is configured."""
    return mesh is not None


def velocity_map(fn, mesh: Mesh, args, axes, out_specs):
    """Run ``fn`` on the local blocks of ``args`` with ``shard_map``.

    Size-1 (broadcast) dimensions and the trailing dimensions stay whole;
    replicated inputs are sliced locally, without communication.

    Args:
        fn: Function of the local blocks.
        mesh: Device mesh.
        args: Arguments of ``fn``.
        axes: Per argument, the mesh axis (``"sp"``, ``"vp"``, ``"mu"`` or None) of each
            leading dimension; ``()`` replicates the argument.
        out_specs: ``PartitionSpec`` of the outputs.

    Returns:
        The output of ``fn``, assembled over the mesh.
    """
    in_specs = []
    for x, ax in zip(args, axes):
        dims = []
        for d, a in enumerate(ax[: x.ndim]):
            if a is None or x.shape[d] == 1:
                dims.append(None)
                continue
            if x.shape[d] % mesh.shape[a] != 0:
                raise ValueError(
                    f"dimension {d} of size {x.shape[d]} is not divisible by mesh axis "
                    f"'{a}' of size {mesh.shape[a]}"
                )
            dims.append(a)
        in_specs.append(PartitionSpec(*dims))
    return jax.shard_map(
        fn, mesh=mesh, in_specs=tuple(in_specs), out_specs=out_specs, check_vma=False
    )(*args)


def splits_velocity(mesh: Mesh | None) -> bool:
    return mesh is not None and max(mesh.shape[_AXIS_VP], mesh.shape[_AXIS_MU]) > 1


def halo_planes(x, axis: int, mesh_axis: str, n_shards: int, width: int = 2):
    """Inside ``shard_map``: the ``width`` planes before and after this shard along ``axis``.

    Args:
        x: Local block.
        axis: Array axis sharded over ``mesh_axis``.
        mesh_axis: Mesh axis name.
        n_shards: Devices along ``mesh_axis``.
        width: Planes per side.

    Returns:
        The planes before, then after, stacked along ``axis``; planes past the
        global grid are zero.
    """
    if x.shape[axis] < width:
        raise ValueError(f"a halo of {width} needs >= {width} local points along '{mesh_axis}'")
    lo = jax.lax.slice_in_dim(x, 0, width, axis=axis)
    hi = jax.lax.slice_in_dim(x, x.shape[axis] - width, x.shape[axis], axis=axis)
    from_right = jax.lax.ppermute(lo, mesh_axis, [(i + 1, i) for i in range(n_shards - 1)])
    from_left = jax.lax.ppermute(hi, mesh_axis, [(i, i + 1) for i in range(n_shards - 1)])
    return jax.numpy.concatenate([from_left, from_right], axis=axis)


def halo(x, axis: int, mesh_axis: str, n_shards: int, width: int = 2):
    """Inside ``shard_map``: ``x`` extended by ``width`` planes of each neighbour along ``axis``.

    Args:
        x: Local block.
        axis: Array axis sharded over ``mesh_axis``.
        mesh_axis: Mesh axis name.
        n_shards: Devices along ``mesh_axis``.
        width: Planes per side.

    Returns:
        The extended block.
    """
    h = halo_planes(x, axis, mesh_axis, n_shards, width)
    lo = jax.lax.slice_in_dim(h, 0, width, axis=axis)
    hi = jax.lax.slice_in_dim(h, width, 2 * width, axis=axis)
    return jax.numpy.concatenate([lo, x, hi], axis=axis)


def _spec_for_shape(shape, grid: GridShape) -> PartitionSpec:
    """Classify an array by shape and return its partition spec.

    Unmatched shapes fall back to replicated. The check is strictly
    prefix-based: an array's leading dims must match one of the known
    grid axis signatures.
    """
    s = tuple(shape)
    if s == (grid.nvpar, grid.nmu, grid.ns, grid.nkx, grid.nky):
        return PartitionSpec(_AXIS_VP, _AXIS_MU, None, None, None)
    if s == (grid.nsp, grid.nvpar, grid.nmu, grid.ns, grid.nkx, grid.nky):
        return PartitionSpec(_AXIS_SP, _AXIS_VP, _AXIS_MU, None, None, None)
    if len(s) >= 3 and s[:3] == (grid.ns, grid.nkx, grid.nky):
        return PartitionSpec()
    if len(s) == 4 and s == (9, grid.nvpar, grid.nmu, grid.ns):
        return PartitionSpec(None, _AXIS_VP, _AXIS_MU, None)
    if len(s) == 5 and s == (grid.nsp, 9, grid.nvpar, grid.nmu, grid.ns):
        return PartitionSpec(None, None, _AXIS_VP, _AXIS_MU, None)
    # stencil-leading arrays (9, [sp,] vp, mu, s, kx, ky), singleton mu/kx/ky allowed
    if len(s) == 6 and s[0] == 9 and s[1] == grid.nvpar:
        return PartitionSpec(
            None, _AXIS_VP, _AXIS_MU if s[2] == grid.nmu else None, None, None, None
        )
    if len(s) == 7 and s[0] == 9 and s[1] == grid.nsp and s[2] == grid.nvpar:
        return PartitionSpec(
            None,
            _AXIS_SP,
            _AXIS_VP,
            _AXIS_MU if s[3] == grid.nmu else None,
            None,
            None,
            None,
        )
    # velocity-broadcast pre arrays produced by _compute_species_coeffs often
    # have the full 5D shape; handled above. Handle collapsed velocity shapes
    # that retain nvpar/nmu as leading dims with broadcast singletons for s,
    # kx, ky (shape (nvpar, nmu, 1, 1, 1), etc.): these are reshapes of the
    # per-species arrays, same vp/mu sharding.
    if len(s) == 5 and s[0] == grid.nvpar and s[1] == grid.nmu:
        return PartitionSpec(_AXIS_VP, _AXIS_MU, None, None, None)
    if len(s) == 6 and s[0] == grid.nsp and s[1] == grid.nvpar and s[2] == grid.nmu:
        return PartitionSpec(_AXIS_SP, _AXIS_VP, _AXIS_MU, None, None, None)
    return PartitionSpec()


def _place(array, spec: PartitionSpec, mesh: Mesh):
    """Put an array onto devices with the given spec. Source buffer is
    released by Python GC once the caller stops referencing it; explicit
    ``.delete()`` is unsafe because some ``pre`` leaves alias geometry
    arrays still in use downstream. A numpy array goes to each device as its
    own block, so it never lands whole on one device."""
    import numpy as np

    sharding = NamedSharding(mesh, spec)
    if isinstance(array, np.ndarray):
        return jax.make_array_from_callback(array.shape, sharding, lambda idx: array[idx])
    return jax.device_put(array, sharding)


def shard_df(df, mesh: Optional[Mesh], grid: Optional[GridShape]):
    """Place a 5D or 6D distribution on the device mesh.

    Args:
        df: Distribution.
        mesh: Device mesh, or None (returned unchanged).
        grid: Grid shape.

    Returns:
        The sharded distribution.
    """
    if mesh is None:
        return df
    assert grid is not None
    spec = _spec_for_shape(df.shape, grid)
    return _place(df, spec, mesh)


def shard_pre(pre: _P, mesh: Optional[Mesh], grid: Optional[GridShape]) -> _P:
    """Place each leaf of ``pre`` on the mesh according to its shape.

    Builds on one device first; :func:`precompute_sharded` avoids that for large grids.

    Args:
        pre: Precomputed coefficients.
        mesh: Device mesh, or None (returned unchanged).
        grid: Grid shape.

    Returns:
        The sharded coefficients.
    """
    if mesh is None:
        return pre
    assert grid is not None

    def _maybe_shard(leaf):
        if not hasattr(leaf, "shape") or len(leaf.shape) == 0:
            return leaf
        spec = _spec_for_shape(leaf.shape, grid)
        return _place(leaf, spec, mesh)

    return jax.tree_util.tree_map(_maybe_shard, pre)


def precompute_sharded(geometry, params, mesh: Optional[Mesh], grid: GridShape):
    """Build the precomputed coefficients already sharded across the mesh.

    ``GKPre`` keeps the static metadata out of its leaves, so ``jax.eval_shape``
    gives the output structure and GSPMD partitions the whole construction; no
    full-size array is formed on one device.

    Args:
        geometry: Geometry dict.
        params: Run parameters.
        mesh: Device mesh; None runs :func:`~gyaradax.operators.precompute.linear_precompute`.
        grid: Grid shape.

    Returns:
        The sharded GKPre.
    """
    from gyaradax.operators.precompute import linear_precompute
    import jax.numpy as jnp

    if mesh is None:
        return linear_precompute(geometry, params)

    replicated = NamedSharding(mesh, PartitionSpec())

    def _replicate(x):
        if isinstance(x, jnp.ndarray) and x.ndim > 0:
            return jax.device_put(x, replicated)
        return x

    # Extract 0-D int scalars from geometry (e.g. ixzero, iyzero). These get
    # closed over so ``linear_precompute`` sees them as literal Python ints
    # at trace time (it calls .item() on them). Passing them as jit args
    # would turn them into tracers and break the .item() call.
    int_scalars = {}
    geom_rep = {}
    for k, v in geometry.items():
        if isinstance(v, jax.Array) and v.ndim == 0 and jnp.issubdtype(v.dtype, jnp.integer):
            int_scalars[k] = int(v)
        elif not hasattr(v, "shape") or v.ndim == 0:
            # scalars (dvp, sgr_dist) stay concrete, as in linear_precompute
            int_scalars[k] = v
        else:
            geom_rep[k] = _replicate(v)
    params_rep = jax.tree_util.tree_map(_replicate, params)

    # Return pre._items (plain dict) so the jit output pytree is a clean
    # dict/array structure: GKPre's custom flatten routes non-array leaves
    # into aux, which trips up tree_map(_leaf_sharding, ...).
    # Use _linear_precompute_core to avoid auto-sharding recursion.
    # non-array items stay static: collected while tracing, re-attached after the jit
    statics: dict[str, Any] = {}

    def _wrapped(geom, p):
        from gyaradax.operators.precompute import _linear_precompute_core

        geom_with_scalars: dict[str, Any] = {**geom, **int_scalars}
        pre = _linear_precompute_core(geom_with_scalars, p)
        for k, v in pre._items.items():
            if not hasattr(v, "shape") and not isinstance(v, dict):
                statics[k] = v
        return {k: v for k, v in pre._items.items() if k not in statics}

    shapes = jax.eval_shape(_wrapped, geom_rep, params_rep)

    def _leaf_sharding(leaf):
        if hasattr(leaf, "shape") and hasattr(leaf, "dtype") and len(leaf.shape) > 0:
            return NamedSharding(mesh, _spec_for_shape(leaf.shape, grid))
        return None

    out_shardings = jax.tree_util.tree_map(_leaf_sharding, shapes)
    result_dict = jax.jit(_wrapped, out_shardings=out_shardings)(geom_rep, params_rep)

    from gyaradax.core.state import GKPre

    return GKPre({**result_dict, **statics})


def grid_shape_from(params, geometry) -> GridShape:
    """Grid dimensions of a run, used to classify arrays by shape.

    Args:
        params: Run parameters.
        geometry: Geometry dict.

    Returns:
        GridShape.
    """
    import jax.numpy as jnp

    nvpar = int(jnp.asarray(geometry["vpgr"]).shape[0])
    nmu = int(jnp.asarray(geometry["mugr"]).shape[0])
    ns = int(jnp.asarray(geometry["ints"]).shape[0])
    nkx = int(jnp.asarray(geometry["kxrh"]).shape[0])
    nky = int(jnp.asarray(geometry["krho"]).shape[0])
    if getattr(params, "adiabatic_electrons", True):
        nsp = 1
    else:
        mas = getattr(params, "mas", 1.0)
        nsp = int(jnp.atleast_1d(jnp.asarray(mas)).shape[0])
    return GridShape(nsp=nsp, nvpar=nvpar, nmu=nmu, ns=ns, nkx=nkx, nky=nky)


def init_f_sharded(
    geometry,
    params=None,
    mesh: Optional[Mesh] = None,
    grid: Optional[GridShape] = None,
    finit: str = "cosine2",
    amp_init_real: float = 1.0e-4,
    amp_init_imag: float = 0.0,
    n_species: int = 1,
    seed: int = 42,
):
    """Deprecated: :func:`~gyaradax.solver.rk4.init_f` with ``params`` shards by itself.

    Args:
        geometry: Geometry dict.
        params: Unused.
        mesh: Device mesh (required).
        grid: Unused.
        finit: Initial condition.
        amp_init_real: Real part of the amplitude.
        amp_init_imag: Imaginary part of the amplitude.
        n_species: Number of species.
        seed: Seed of the noise initial conditions.

    Returns:
        The sharded initial distribution.
    """
    from jax.sharding import NamedSharding, PartitionSpec
    from gyaradax.solver.rk4 import init_f

    # Build output sharding from mesh and grid
    if n_species > 1:
        spec = PartitionSpec(_AXIS_SP, _AXIS_VP, _AXIS_MU, None, None, None)
    else:
        spec = PartitionSpec(_AXIS_VP, _AXIS_MU, None, None, None)
    out_sharding = NamedSharding(cast(Mesh, mesh), spec)

    # Delegate to unified init_f
    return init_f(
        geometry,
        finit=finit,
        amp_init_real=amp_init_real,
        amp_init_imag=amp_init_imag,
        n_species=n_species,
        seed=seed,
        out_sharding=out_sharding,
    )
