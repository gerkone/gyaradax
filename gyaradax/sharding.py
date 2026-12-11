"""Multi-GPU grid parallelism via JAX GSPMD.

All sharding-specific logic lives here. Most of the codebase is unaware of
the mesh: operations on `jax.Array`s with `NamedSharding` are partitioned
automatically by XLA's GSPMD under `jit`. The exceptions are the opaque CUDA
FFI kernels, the per-plane Poisson bracket and the stencils that couple velocity
points (vpar derivatives, collisions): the backends get the mesh from
``create_ops(mesh=...)`` and run those on the local blocks with ``velocity_map``,
exchanging neighbour planes with ``halo_planes`` / ``halo``. The SBP closure's
vpar derivative uses ``vpar_stencil``; its Fourier origin plane is gathered and
solved whole on every device with ``replicated``.

Public API
----------
- ``build_mesh(params)``: mesh from GKParams, or None on single-device.
- ``shard_df(df, mesh, grid_shape)``: place the distribution function.
- ``shard_pre(pre, mesh, grid_shape)``: place the precompute pytree.
- ``is_active(mesh)``: helper for single-device early return.

Single-device path: all helpers are idempotent no-ops when
``n_gpus_sp * n_gpus_vp * n_gpus_mu == 1``.

Partition convention (velocity-space sharding on the adiabatic path):

    (nvpar,  nmu,  ns,  nkx,  nky)            5D: ("vp", "mu", None, None, None)
    (nsp,   nvpar, nmu, ns,  nkx,  nky)      6D: ("sp", "vp", "mu", None, None, None)
    (ns,    nkx,   nky)                       field: replicated
    (9,     nvpar, nmu, ns)                   coll 5D: (None, "vp", "mu", None)
    (nsp,   9,     nvpar, nmu, ns)            coll 6D: (None, None, "vp", "mu", None)

Arrays whose shape doesn't match any of the above stay replicated.
"""

from typing import Any, NamedTuple, Optional, TypeVar, cast

import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec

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

_P = TypeVar("_P", bound=Precompute)


def build_mesh(params) -> Optional[Mesh]:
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


def vpar_stencil(fn, x, mesh: Mesh | None, width: int = 2):
    """Apply a vpar stencil ``fn`` to a 5D or 6D array, vpar moved to the front.

    ``fn`` gets the array extended by ``width`` planes per side and returns the
    unextended result. Planes past the grid are zero; across a vpar split they
    are the neighbours' planes.

    Args:
        fn: Stencil on the extended array, vpar first.
        x: Array with vpar on axis -5.
        mesh: Device mesh, or None.
        width: Planes per side.

    Returns:
        The stencil result, shaped like ``x``.
    """
    split = mesh is not None and mesh.shape[_AXIS_VP] > 1

    def local(block):
        v = jax.numpy.moveaxis(block, -5, 0)
        if split:
            ext = halo(v, 0, _AXIS_VP, mesh.shape[_AXIS_VP], width)
        else:
            ext = jax.numpy.pad(v, [(width, width)] + [(0, 0)] * (v.ndim - 1))
        return jax.numpy.moveaxis(fn(ext), 0, -5)

    if not split:
        return local(x)
    vel = _velocity_axes(x.ndim)
    return velocity_map(local, mesh, (x,), (vel,), PartitionSpec(*vel))


def replicated(fn, x, params, *args):
    """Run ``fn(x, params, *args)`` whole on every device of the run's mesh.

    For small arrays coupled over all velocities, such as the Fourier origin
    plane: the inputs are gathered once, ``fn`` runs unchanged on each device.

    Args:
        fn: Function of the full arrays.
        x: First argument, e.g. one Fourier plane of the distribution.
        params: Run parameters; their mesh, if any, is used.
        *args: Further array arguments (pytrees).

    Returns:
        The output of ``fn``, replicated.
    """
    mesh = build_mesh(params)
    if mesh is None:
        return fn(x, params, *args)
    whole = PartitionSpec()
    return jax.shard_map(
        lambda y, *a: fn(y, params, *a), mesh=mesh, in_specs=whole, out_specs=whole, check_vma=False
    )(x, *args)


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


def _velocity_axes(ndim: int) -> tuple:
    return (_AXIS_SP, _AXIS_VP, _AXIS_MU)[6 - ndim :]


def _sbp_spec(key: str, shape) -> PartitionSpec:
    """Partition spec of an SBP coefficient; size-1 dimensions stay whole."""
    if key in ("mass", "maxwell", "amplitude", "velocity", "field_gradient"):
        axes = _velocity_axes(len(shape))
    elif key == "field_rows":
        axes = (None,) + _velocity_axes(len(shape) - 1)
    elif key == "mu_basis":
        axes = (None, _AXIS_SP, _AXIS_MU)
    else:
        axes = ()
    return PartitionSpec(*(a if n > 1 else None for a, n in zip(axes, shape)))


def _place(array, spec: PartitionSpec, mesh: Mesh):
    """Put an array onto devices with the given spec. Source buffer is
    released by Python GC once the caller stops referencing it; explicit
    ``.delete()`` is unsafe because some ``pre`` leaves alias geometry
    arrays still in use downstream."""
    return jax.device_put(array, NamedSharding(mesh, spec))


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

    Builds on one device first; :func:`sharded_coefficients` avoids that for large grids.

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

    if "sbp" not in pre:
        return jax.tree_util.tree_map(_maybe_shard, pre)
    sbp = {
        k: jax.tree_util.tree_map(lambda x, k=k: _place(x, _sbp_spec(k, x.shape), mesh), v)
        for k, v in pre["sbp"].items()
    }
    items = {k: v for k, v in pre.items() if k != "sbp"}
    return cast(_P, type(pre)({**jax.tree_util.tree_map(_maybe_shard, items), "sbp": sbp}))


def sharded_coefficients(geometry, params, mesh: Mesh, grid: GridShape):
    """Build the precomputed coefficients already sharded across the mesh.

    ``GKPre`` keeps the static metadata out of its leaves, so ``jax.eval_shape``
    gives the output structure and GSPMD partitions the whole construction; no
    full-size array is formed on one device.

    Args:
        geometry: Geometry dict.
        params: Run parameters.
        mesh: Device mesh.
        grid: Grid shape.

    Returns:
        The sharded GKPre.
    """
    from gyaradax.operators.precompute import _linear_coefficients
    import jax.numpy as jnp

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
    # non-array items stay static: collected while tracing, re-attached after the jit
    statics: dict[str, Any] = {}

    def _wrapped(geom, p):
        geom_with_scalars: dict[str, Any] = {**geom, **int_scalars}
        pre = _linear_coefficients(geom_with_scalars, p)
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
