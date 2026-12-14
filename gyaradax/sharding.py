"""Velocity-space parallelism for distributions, typed coefficients and local stencils.

Only species, parallel velocity and magnetic moment are partitioned. Spatial,
spectral and stencil axes stay local, even when their lengths equal a mesh dimension.
"""

from dataclasses import replace
from typing import NamedTuple

import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from gyaradax.core.state import GKPre


class GridShape(NamedTuple):
    """Grid dimensions in distribution order."""

    nsp: int
    nvpar: int
    nmu: int
    ns: int
    nkx: int
    nky: int


_AXIS_SP = "sp"
_AXIS_VP = "vp"
_AXIS_MU = "mu"


def build_mesh(params) -> Mesh | None:
    """Device mesh with axes (sp, vp, mu) from ``params.n_gpus_{sp,vp,mu}``.

    Args:
        params: Run parameters.

    Returns:
        The mesh, or None when all three are 1. Raises when more devices are
        requested than JAX sees.
    """
    p_sp = int(getattr(params, "n_gpus_sp", 1))
    p_vp = int(getattr(params, "n_gpus_vp", 1))
    p_mu = int(getattr(params, "n_gpus_mu", 1))
    total = p_sp * p_vp * p_mu
    if total == 1:
        return None
    devices = jax.devices()
    if total > len(devices):
        raise RuntimeError(
            f"requested {total} devices ({p_sp}×{p_vp}×{p_mu}) but "
            f"only {len(devices)} are visible to JAX"
        )
    import numpy as np

    dev_np = np.asarray(devices[:total], dtype=object).reshape((p_sp, p_vp, p_mu))
    return Mesh(dev_np, (_AXIS_SP, _AXIS_VP, _AXIS_MU))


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


_VELOCITY = ("vp", "mu")
_KINETIC = ("sp", *_VELOCITY)


def shard_df(df, mesh: Mesh | None, grid: GridShape | None):
    """Place a distribution with exactly the specified 5D or 6D grid."""
    if mesh is None:
        return df
    if grid is None:
        raise ValueError("shard_df requires a grid on a device mesh")
    return jax.device_put(df, distribution_sharding(mesh, grid, df.shape))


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

    # Kinetic coefficients retain the species axis even for one species.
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
        dmaxwel_fm_ek=layout(values.dmaxwel_fm_ek, phase),
        drive_per_ky=layout(values.drive_per_ky, phase),
    )
    result = jax.tree.map(lambda _: replicated, pre)
    fields = pre.fields
    field_specs = replace(
        result.fields,
        field_vp=layout(fields.field_vp, ("vp",)),
        phi_weight=layout(fields.phi_weight, phase),
        phi_mu_weight=layout(fields.phi_mu_weight, phase),
        bpar_weight=layout(fields.bpar_weight, _KINETIC),
        bpar_mu_weight=layout(fields.bpar_mu_weight, _KINETIC),
        bpar_chi_factor=layout(fields.bpar_chi_factor, _KINETIC),
        apar_weight=layout(fields.apar_weight, _KINETIC),
        apar_chi_factor=layout(fields.apar_chi_factor, phase),
        apar_chi_vfac=layout(fields.apar_chi_vfac, phase),
        g2f_factor=layout(fields.g2f_factor, phase),
        g2f_vfac=layout(fields.g2f_vfac, phase),
    )
    native = result.native
    if pre.native is not None:
        streaming = jax.tree.map(lambda x: layout(x, phase), pre.native.streaming)
        native = replace(native, streaming=streaming)

    collisions = pre.collisions
    if collisions is not None:
        stencil = (*sp, None, *_VELOCITY)
        collisions = replace(
            collisions,
            stencil=layout(collisions.stencil, stencil),
            self_stencil=layout(collisions.self_stencil, stencil),
            mom_factor=layout(collisions.mom_factor, phase),
            ene_factor=layout(collisions.ene_factor, phase),
            vpar_weight=layout(collisions.vpar_weight, phase),
            vsq_weight=layout(collisions.vsq_weight, phase),
        )

    # Packed CUDA tables always include species, drop broadcast dimensions,
    # and keep the trailing hi/lo pair together.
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
        geom_tensors=tensors,
    )


def shard_pre(pre: GKPre, mesh: Mesh | None, grid: GridShape | None) -> GKPre:
    """Place existing coefficients using the same layouts as distributed preparation."""
    if mesh is None:
        return pre
    if grid is None:
        raise ValueError("shard_pre requires a grid on a device mesh")
    return jax.device_put(pre, _coefficient_shardings(pre, mesh, grid))


def sharded_coefficients(geometry, params, mesh: Mesh) -> GKPre:
    """Compile coefficient construction directly onto the mesh, including optional tables."""
    from gyaradax.operators.precompute import _linear_coefficients

    # Keep topology and spacing concrete for the static dataclass metadata.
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
    if getattr(params, "adiabatic_electrons", True):
        nsp = 1
    else:
        mas = getattr(params, "mas", 1.0)
        nsp = int(jnp.atleast_1d(jnp.asarray(mas)).shape[0])
    return GridShape(nsp=nsp, nvpar=nvpar, nmu=nmu, ns=ns, nkx=nkx, nky=nky)
