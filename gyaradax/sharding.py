"""Velocity-space parallelism for distributions, typed coefficients and local stencils.

The distribution is partitioned only over species, parallel velocity and magnetic
moment. The upwind solve can redistribute the projected traces over Fourier modes
while the distribution and its FFTs stay on the velocity mesh.
The SBP closure's Fourier origin plane is gathered and solved whole on every
device with ``replicated``.

On several nodes one JAX process runs per node (``initialize``) and process 0
(``is_writer``) writes the output. Every process must call ``to_host``, which gathers an
array, and ``agree``, which returns process 0's value.
"""

import atexit
import math
import os
from dataclasses import replace
from typing import NamedTuple

import jax
import numpy as np
from jax.experimental import multihost_utils
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from gyaradax.core.config import Execution
from gyaradax.core.runtime_config import launched_processes, split_nodes
from gyaradax.core.state import GKPre


class GridShape(NamedTuple):
    """Grid dimensions in distribution order."""

    nsp: int
    nvpar: int
    nmu: int
    ns: int
    nkx: int
    nky: int

    def distribution_shape(self, *, kinetic: bool) -> tuple[int, ...]:
        """Retain the species axis for kinetic runs even with a single species."""
        return tuple(self) if kinetic else self[1:]


_AXIS_SP = "sp"
_AXIS_VP = "vp"
_AXIS_MU = "mu"


def initialize() -> None:
    """Start JAX's multi-process runtime for a launch of one process per node.

    Call it before anything uses JAX's devices. Each process takes every GPU in
    ``CUDA_VISIBLE_DEVICES``. The processes find each other through Slurm, or through
    ``JAX_COORDINATOR_ADDRESS``, ``JAX_NUM_PROCESSES`` and ``JAX_PROCESS_ID``.
    """
    if launched_processes() == 1 or jax.distributed.is_initialized():
        return
    count, index = os.environ.get("JAX_NUM_PROCESSES"), os.environ.get("JAX_PROCESS_ID")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    jax.distributed.initialize(
        num_processes=int(count) if count else None,
        process_id=int(index) if index else None,
        # slurm detection would keep only the gpu of the local task id
        local_device_ids=range(len(visible.split(","))) if visible else None,
    )
    atexit.register(jax.distributed.shutdown)


def build_mesh(execution: Execution) -> Mesh | None:
    """Device mesh with axes (sp, vp, mu) from ``execution.n_gpus_{sp,vp,mu}``.

    Each process holds a contiguous block of the mesh, laid out by
    :func:`~gyaradax.core.runtime_config.split_nodes`.

    Args:
        execution: Device partition settings.

    Returns:
        The mesh, or None when all three are 1. Raises when more devices are
        requested than JAX sees.
    """
    shape = (int(execution.n_gpus_sp), int(execution.n_gpus_vp), int(execution.n_gpus_mu))
    total = math.prod(shape)
    if total == 1:
        return None
    nodes = split_nodes(shape, jax.process_count())
    local = tuple(n // k for n, k in zip(shape, nodes))
    devices = [
        d for p in range(jax.process_count()) for d in jax.local_devices(p)[: math.prod(local)]
    ]
    if total > len(devices):
        raise RuntimeError(
            f"requested {total} devices ({shape[0]}×{shape[1]}×{shape[2]}) but "
            f"only {len(devices)} are visible to JAX"
        )
    blocks = np.asarray(devices, dtype=object).reshape(nodes + local)
    dev_np = blocks.transpose(0, 3, 1, 4, 2, 5).reshape(shape)
    return Mesh(dev_np, (_AXIS_SP, _AXIS_VP, _AXIS_MU))


def is_writer() -> bool:
    return jax.process_index() == 0


def agree(value: bool) -> bool:
    return bool(multihost_utils.broadcast_one_to_all(value))


def to_host(x, chunk_bytes: int = 1 << 30) -> np.ndarray:
    """A numpy copy of ``x`` on every process, gathered when it spans several.

    The gather replicates its slice on every device, so a large array goes in
    slices along the last axis.

    Args:
        x: Array.
        chunk_bytes: Target size of a slice.

    Returns:
        The whole array.
    """
    if not isinstance(x, jax.Array) or x.is_fully_addressable or x.is_fully_replicated:
        return np.asarray(x)
    out = np.empty(x.shape, x.dtype)
    step = max(1, x.shape[-1] * chunk_bytes // x.nbytes)
    for start in range(0, x.shape[-1], step):
        part = (..., slice(start, start + step))
        out[part] = multihost_utils.process_allgather(x[part], tiled=True)
    return out


def _place(x, sharding: NamedSharding):
    """Put ``x`` on the mesh, each process the blocks of its own devices."""
    if sharding.is_fully_addressable or (isinstance(x, jax.Array) and not x.is_fully_addressable):
        return jax.device_put(x, sharding)
    host = np.asarray(x)
    return jax.make_array_from_callback(host.shape, sharding, lambda index: host[index])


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


def replicated(fn, x, params, *args):
    """Run ``fn(x, params, *args)`` whole on every device of the run's mesh.

    For small arrays coupled over all velocities, such as the Fourier origin
    plane: the inputs are gathered once and ``fn`` runs unchanged on each device.

    Args:
        fn: Function of the full arrays.
        x: First argument, e.g. one Fourier plane of the distribution.
        params: Run parameters; their mesh, if any, is used.
        *args: Further array arguments (pytrees).

    Returns:
        The output of ``fn``, replicated.
    """
    mesh = build_mesh(params.execution)
    if mesh is None:
        return fn(x, params, *args)
    whole = PartitionSpec()
    return jax.shard_map(
        lambda y, *a: fn(y, params, *a), mesh=mesh, in_specs=whole, out_specs=whole, check_vma=False
    )(x, *args)


def distributed(x) -> bool:
    concrete = isinstance(x, jax.Array) and not isinstance(x, jax.core.Tracer)
    return jax.process_count() > 1 or (concrete and len(x.sharding.device_set) > 1)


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


_VELOCITY = ("vp", "mu")
_KINETIC = ("sp", *_VELOCITY)


def shard_df(df, mesh: Mesh | None, grid: GridShape | None):
    """Place a distribution with exactly the specified 5D or 6D grid."""
    if mesh is None:
        return df
    if grid is None:
        raise ValueError("shard_df requires a grid on a device mesh")
    return _place(df, distribution_sharding(mesh, grid, df.shape))


def distribution_sharding(mesh: Mesh, grid: GridShape, shape: tuple[int, ...]) -> NamedSharding:
    """Use the same phase-space axes for generated and restored distributions."""
    if shape == tuple(grid):
        axes = _KINETIC
    elif grid.nsp == 1 and shape == grid[1:]:
        axes = _VELOCITY
    else:
        raise ValueError(f"distribution shape {shape} does not match {grid}")
    spec = PartitionSpec(*(axis if size > 1 else None for axis, size in zip(axes, shape)))
    return NamedSharding(mesh, spec)


def _coefficient_shardings(pre: GKPre, mesh: Mesh, grid: GridShape):
    """Build a matching pytree of NamedShardings from each group's logical axes."""
    sizes = {"sp": grid.nsp, "vp": grid.nvpar, "mu": grid.nmu}
    replicated = NamedSharding(mesh, PartitionSpec())

    def layout(x, axes):
        if x is None:
            return None
        dims = []
        for i, axis in enumerate(axes):
            if axis is None or x.shape[i] == 1:
                dims.append(None)
            elif x.shape[i] == sizes[axis]:
                dims.append(axis)
            else:
                raise ValueError(f"unexpected {axis} dimension in {x.shape} for {grid}")
        return NamedSharding(mesh, PartitionSpec(*dims))

    # kinetic coefficients retain the axis for a single species
    sp = ("sp",) if pre.species.fmaxwl.ndim == 6 else ()
    phase = (*sp, *_VELOCITY)
    values = pre.species
    species = replace(
        values,
        bessel=layout(values.bessel, phase),
        fmaxwl=layout(values.fmaxwl, phase),
        drift_x=layout(values.drift_x, phase),
        drift_y=layout(values.drift_y, phase),
        upar=layout(values.upar, phase),
        utrap=layout(values.utrap, phase),
        abs_dum2_par=layout(values.abs_dum2_par, phase),
        abs_dum2_vp=layout(values.abs_dum2_vp, phase),
        tmp0=layout(values.tmp0, sp),
        signz0=layout(values.signz0, sp),
        drive_per_ky=layout(values.drive_per_ky, phase),
    )
    result = jax.tree.map(lambda _: replicated, pre)
    fields = pre.fields
    field_specs = replace(
        result.fields,
        field_vp=layout(fields.field_vp, ("vp",)),
        phi_mu_weight=layout(fields.phi_mu_weight, phase),
        bpar_mu_weight=layout(fields.bpar_mu_weight, _KINETIC),
        bpar_chi_factor=layout(fields.bpar_chi_factor, _KINETIC),
        apar_v_weight=layout(fields.apar_v_weight, _KINETIC),
        apar_gyro_weight=layout(fields.apar_gyro_weight, _KINETIC),
        apar_chi_vfac=layout(fields.apar_chi_vfac, phase),
        g2f_factor=layout(fields.g2f_factor, phase),
    )
    native = result.native
    if pre.native is not None:
        streaming = jax.tree.map(lambda x: layout(x, phase), pre.native.streaming)
        skin = pre.native.skin
        if skin is not None:
            *cells, conserved = skin
            skin = (*(layout(x, phase) for x in cells), layout(conserved, (None, *sp)))
        native = replace(native, streaming=streaming, skin=skin)

    collisions = pre.collisions
    if collisions is not None:
        stencil = (*sp, None, *_VELOCITY)
        collisions = replace(
            result.collisions,
            stencil=layout(collisions.stencil, stencil),
            mom_factor=layout(collisions.mom_factor, _VELOCITY),
            ene_factor=layout(collisions.ene_factor, _VELOCITY),
            mom_weight=layout(collisions.mom_weight, (*sp, *_VELOCITY)),
            ene_weight=layout(collisions.ene_weight, (*sp, *_VELOCITY)),
        )

    # packed CUDA tables retain the species axis and trailing hi/lo pair
    ds = pre.ds
    if ds is not None:
        ds = replace(
            result.ds,
            bessel=layout(ds.bessel, ("sp", "mu")),
            s_upar_tab=layout(ds.s_upar_tab, ("sp", "vp")),
            s_t7_tab=layout(ds.s_t7_tab, _KINETIC),
            wvp=layout(ds.wvp, ("sp", "mu")),
            drift_x=layout(ds.drift_x, _KINETIC),
            drift_y=layout(ds.drift_y, _KINETIC),
            drive_a=layout(ds.drive_a, _KINETIC),
            drive_b=layout(ds.drive_b, _KINETIC),
            coll_stencil=layout(ds.coll_stencil, ("sp", None, *_VELOCITY)),
        )

    # face solves and origin factors couple all velocities
    sbp = result.sbp
    if pre.sbp is not None:
        table = pre.sbp
        paired = (*sp, None, "mu") if table.paired_vp is not None else phase
        projected = sbp.projected
        if table.projected is not None:
            projected = replace(
                projected,
                profile=layout(table.projected.profile, ("vp",)),
                basis=layout(table.projected.basis, ("sp", None, "mu")),
            )
        sbp = replace(
            sbp,
            projected=projected,
            mass=layout(table.mass, phase),
            maxwell=layout(table.maxwell, phase),
            velocity=layout(table.velocity, phase),
            amplitude=layout(table.amplitude, phase),
            inverse_rows=layout(table.inverse_rows, (None, *phase)),
            skew_lift=layout(table.skew_lift, phase),
            skew_taps=layout(table.skew_taps, (None, *phase)),
            stream_gradient=layout(table.stream_gradient, phase),
            stream_v=layout(table.stream_v, phase),
            z_response=layout(table.z_response, phase),
            t_open=layout(table.t_open, paired),
            t_link=layout(table.t_link, paired),
            inv_metric=layout(table.inv_metric, phase),
            face_scale=layout(table.face_scale, phase),
            inv_mu=layout(table.inv_mu, phase),
            velocity_envelope=layout(table.velocity_envelope, phase),
            sat_source=layout(table.sat_source, phase),
            sat_lift=layout(table.sat_lift, phase),
            field_taps=layout(table.field_taps, (None, *phase)),
            stream_sum=layout(table.stream_sum, phase),
            stream_taps=layout(table.stream_taps, (None, *phase)),
            curvature_rows=layout(table.curvature_rows, phase),
            skin_q=layout(table.skin_q, phase),
            skin_t=layout(table.skin_t, phase),
            skin_speed_q=layout(table.skin_speed_q, phase),
            skin_conserved=layout(table.skin_conserved, (None, *sp)),
            mu_basis=layout(table.mu_basis, (None, "sp", "mu")),
            volume_basis=layout(table.volume_basis, ("sp", "mu")),
        )

    tensors = result.geom_tensors
    if pre.geom_tensors is not None:
        tensors = replace(
            tensors,
            intmu=layout(pre.geom_tensors.intmu, _KINETIC),
            intvp=layout(pre.geom_tensors.intvp, _KINETIC),
            vpgr=layout(pre.geom_tensors.vpgr, _KINETIC),
            mugr=layout(pre.geom_tensors.mugr, _KINETIC),
            bessel=layout(pre.geom_tensors.bessel, _KINETIC),
        )
    return replace(
        result,
        species=species,
        fields=field_specs,
        native=native,
        collisions=collisions,
        ds=ds,
        sbp=sbp,
        geom_tensors=tensors,
    )


def shard_coefficients(pre: GKPre, mesh: Mesh, grid: GridShape) -> GKPre:
    """Place coefficients built on one device onto the mesh."""
    for axis, size in zip(_KINETIC, grid[:3], strict=True):
        if size % mesh.shape[axis]:
            raise ValueError(f"{axis} length {size} must be divisible by {mesh.shape[axis]}")
    return jax.tree.map(_place, pre, _coefficient_shardings(pre, mesh, grid))


def sharded_coefficients(geometry, params, mesh: Mesh) -> GKPre:
    """Compile coefficient construction directly onto the mesh, including optional tables."""
    from gyaradax.operators.precompute import _linear_coefficients

    # concrete topology and spacing for static grid metadata
    static = {k: v for k, v in geometry.items() if not getattr(v, "ndim", 0)}
    arrays = {k: v for k, v in geometry.items() if k not in static}
    replicated = NamedSharding(mesh, PartitionSpec())
    arrays = jax.device_put(arrays, replicated)
    params = jax.device_put(params, replicated)

    def prepare(dynamic, p):
        return _linear_coefficients({**dynamic, **static}, p)

    shapes = jax.eval_shape(prepare, arrays, params)
    out = _coefficient_shardings(shapes, mesh, grid_shape_from(params, geometry))
    return jax.jit(prepare, out_shardings=out)(arrays, params)


def grid_shape_from(params, geometry) -> GridShape:
    """Grid dimensions of a run, in distribution order.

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
    if params.physics.adiabatic_electrons:
        nsp = 1
    else:
        mas = params.physics.mas
        nsp = int(jnp.atleast_1d(jnp.asarray(mas)).shape[0])
    return GridShape(nsp=nsp, nvpar=nvpar, nmu=nmu, ns=ns, nkx=nkx, nky=nky)
