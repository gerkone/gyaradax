"""Velocity sweep shared by the native and summation-by-parts closures.

One FFI kernel applies every linear term, the local collisions and the RK4 update of a stage,
and returns the velocity moments of the next stage. The closure supplies the coefficient
tables and the reduced fields that depend on the parallel discretization.
"""

from enum import IntEnum

import jax
import jax.numpy as jnp
import numpy as np
from jax import ffi
from jax.sharding import PartitionSpec

from gyaradax import sharding
from gyaradax.backends import _sbp
from gyaradax.backends.cuda import library, native
from gyaradax.backends.cuda.closure import cplx, gyro_field, index, map_blocks, real, result
from gyaradax.backends.cuda.dispatch import rk_aliases, velocity_axes
from gyaradax.backends.cuda.tables import conservation_table, neighbour_table
from gyaradax.backends.planning import CollisionStrategy
from gyaradax.operators.collisions import collision_term, conserved_moments, group_moments
from gyaradax.operators.fields import g_to_f


class VolumeLayout(IntEnum):
    """Strip layout of the volume sweep, matching ``stencil::TileLayout`` in the kernels."""

    AUTOMATIC = 0
    COMPACT = 1
    WIDE = 2


def _collisions(g, apar, params, pre, maxwell, strategy, conserved, mixed, mesh, shape):
    """Fused weights of the magnetic moment neighbours, or a separate full-size rate."""
    match strategy:
        case CollisionStrategy.OFF:
            return cplx(None)
        case CollisionStrategy.FUSED:
            return neighbour_table(
                pre.collisions.stencil, maxwell if apar is not None else None, shape
            )
        case CollisionStrategy.CUDA | CollisionStrategy.JAX:
            f = g_to_f(g, apar, params, pre) if mixed else g
            if strategy is CollisionStrategy.CUDA:
                return native.collision_rhs(mesh, f, pre, conserved)
            return collision_term(f, pre.collisions, mesh, conserved)
        case _:
            raise ValueError(f"Unsupported collision strategy {strategy}")


def _outside(f, apar, bessel, vfac, coeff, n_vp):
    """Physical f on the two planes below and above a block of a split velocity grid."""

    def edges(x):
        return jnp.concatenate((x[:, :2], x[:, -2:]), axis=1)

    nsp, nv, nmu, ns = f.shape[:4]
    if nv < 2:
        raise ValueError("the velocity sweep needs >= 2 local points along 'vp' on a split grid")
    planes = edges(f)
    if apar.size:
        maxwell = coeff[..., 0].reshape(nsp, nv, nmu, ns, 1, 1)
        skin = edges(vfac.reshape(nsp, nv, 1, 1, 1, 1)) * edges(maxwell)
        planes = planes + skin * bessel.reshape(nsp, 1, *f.shape[2:]) * apar
    return sharding.halo_planes(planes, 1, "vp", n_vp)


def volume(
    g,
    fields,
    moments,
    params,
    pre,
    *,
    mixed,
    collision: CollisionStrategy,
    mesh=None,
    rk=None,
    measure=None,
    layout: VolumeLayout = VolumeLayout.AUTOMATIC,
):
    """Apply the linear operator or advance one RK stage with outgoing moments.

    The stencil reads physical f. For mixed inputs the sweep converts g on load.

    Args:
        g: Mixed variable g, or physical f with ``mixed`` off, 5D or 6D.
        fields: ``(phi, apar, bpar)`` of ``g``.
        moments: Velocity moments of physical f, from ``stage_moments``.
        params: Run parameters.
        pre: Precomputed coefficients.
        mixed: Whether ``g`` is the mixed variable.
        collision: How the collisions are evaluated.
        mesh: Device mesh, or None.
        rk: ``(prev, acc, bracket, c_acc, c_stage)`` of an RK stage, or None.
        measure: Quadrature of the mode rates, or None.
        layout: Strip layout; the default lets the dispatcher choose.

    Returns:
        The linear rate without ``rk``, else ``(accumulator, stage, carry, measurement)``.
    """
    phi, apar, bpar = fields
    conserved = moments[-1]
    build = native.closure if pre.sbp is None else _sbp.closure
    closure = build(g, fields, moments, params, pre, mixed=mixed, collision=collision, mesh=mesh)
    boundary, projection = closure.boundary, closure.projection
    nv, nmu, ns, nx, ny = g.shape[-5:]
    nsp = g.shape[0] if g.ndim == 6 else 1
    g6 = cplx(g).reshape(nsp, nv, nmu, ns, nx, ny)
    n_vp = mesh.shape["vp"] if mesh is not None else 1
    has_apar = apar is not None
    bessel = pre.species.bessel if has_apar else None
    vfac = pre.fields.apar_chi_vfac if has_apar else None
    fused = collision is CollisionStrategy.FUSED
    coll = _collisions(
        g, apar, params, pre, closure.maxwell, collision, conserved, mixed, mesh, g6.shape
    )

    prev = acc = bracket = None
    c_acc = c_stage = 0.0
    if rk is not None:
        prev, acc, bracket, c_acc, c_stage = rk
    defer = c_acc is None
    if defer:
        c_acc = 0.0

    cell = velocity_axes(g)
    full = velocity_axes(g6)
    reduced = tuple(None if a == "vp" else a for a in cell)
    conserve = fused and conserved is not None
    inputs = (
        (g6, full),
        (cplx(gyro_field(phi, bpar, pre)), cell),
        (cplx(closure.streaming.field), (None, *cell)),
        (cplx(boundary and boundary.adjoint), cell),
        (cplx(boundary and boundary.projected), cell),
        (cplx(apar), ()),
        (cplx(boundary and boundary.face), ("sp",)),
        (coll, full if fused else cell),
        (cplx(prev), cell),
    )
    skin = len(inputs) + 2
    aliases = rk_aliases(len(inputs), g, prev, acc, bracket)
    weights = parseval = dpsi = dapar = None
    partial_shape = ()
    if measure is not None:
        metric = measure.metric
        partial_shape = library.sbp_partials(nx * ny)
        weights = jnp.stack((metric.cell_mass, metric.cell_level), axis=-1)
        parseval = jnp.broadcast_to(metric.parseval.reshape(1, ny), (nx, ny))
        dphi, dapar, dbpar = jax.tree.map(
            lambda b, c: (c - b) / 3, tuple(measure.second_fields), tuple(fields)
        )
        dpsi = gyro_field(dphi, dbpar, pre)
    upwind = (boundary and boundary.upwind) or (None, None, None)
    ampere = has_apar and rk is not None
    projected = closure.curvature is not None
    taps, lift, profiles = closure.curvature or (None, None, None)
    operands = inputs + (
        (cplx(acc), cell),
        (cplx(bracket), cell),
        (real(bessel), cell),
        (real(vfac), cell),
        (real(pre.fields.apar_v_weight if ampere else None), full),
        (real(pre.fields.apar_gyro_weight if ampere and not projected else None), full),
        (closure.coeff, cell),
        (closure.taps, cell),
        (closure.stream, (None, *cell)),
        (closure.streaming.envelope, cell),
        (real(closure.speed), ("vp",)),
        (real(boundary and boundary.trace), ()),
        (real(pre.fields.field_vp if rk is not None else None), ("vp",)),
        (jnp.broadcast_to(pre.grid.kx_b.reshape(nx, 1), (nx, ny)), ()),
        (jnp.broadcast_to(pre.grid.ky_b.reshape(1, ny), (nx, ny)), ()),
        (pre.grid.hyper, ()),
        (jnp.asarray([closure.damping, c_acc, c_stage], jnp.float64), ()),
        (closure.links, ()),
        (index(boundary and boundary.active), ()),
        (index(boundary and boundary.correction_row), ()),
        (real(boundary and boundary.peer), cell),
        (real(boundary and boundary.basis), (None, "sp", "mu")),
        (cplx(boundary and boundary.origin), cell),
        (index(boundary and boundary.slots), ()),
        (real(upwind[0]), ("sp", "mu")),
        (cplx(upwind[1]), ("sp",)),
        (cplx(upwind[2]), ("sp",)),
        (real(weights), cell),
        (real(parseval), ()),
        (cplx(dpsi), cell),
        (cplx(dapar), ()),
        (real(conservation_table(pre.collisions, g.shape) if conserve else None), full),
        (cplx(conserved.reshape(2, nsp, ns, nx, ny) if conserve else None), (None, "sp")),
        (cplx(projection and projection.fields), (None, None, *cell)),
        (real(projection and projection.factor), cell),
        (real(taps), (None, *cell)),
        (cplx(lift), (None, "sp", "mu")),
        (real(profiles), (None, "vp")),
    )
    states = (not defer, prev is not None)
    sums = (
        rk is not None,
        rk is not None and boundary is not None,
        rk is not None and closure.speed is not None,
        ampere,
        measure is not None,
        measure is not None and has_apar,
        rk is not None and conserve,
        rk is not None and conserve,
    )

    def sweep(*args):
        shape = args[0].shape[-g.ndim :]
        moment = (*shape[:-5], 1, *shape[-4:])
        out = [result(shape, on) for on in states] + [result(moment, on) for on in sums]
        partials = (*shape[:-5], shape[-4], ns, *partial_shape) if partial_shape else (0,)
        halo = cplx(None)
        if n_vp > 1:
            magnetic = args[5] if mixed else cplx(None)
            j0, factor, coeff = (args[operand] for operand in (skin, skin + 1, skin + 4))
            halo = _outside(args[0], magnetic, j0, factor, coeff, n_vp)
        call = ffi.ffi_call(
            "gyaradax.stencil.sbp_volume",
            (*out, jax.ShapeDtypeStruct(partials, jnp.float64)),
            vmap_method="sequential",
            input_output_aliases=aliases,
        )
        outputs = call(
            *args,
            halo,
            mixed=np.int32(mixed and has_apar),
            has_coll=np.int32(fused),
            layout=np.int32(VolumeLayout(layout)),
            native=np.int32(boundary is None),
        )
        if n_vp == 1:
            return tuple(outputs)
        return (*outputs[:2], *jax.lax.psum(tuple(outputs[2:]), "vp"))

    specs = tuple(PartitionSpec(*cell) if on else PartitionSpec() for on in states)
    specs += tuple(PartitionSpec(*reduced) if on else PartitionSpec() for on in sums)
    specs += (PartitionSpec(*(a for a in cell if a != "vp")) if partial_shape else PartitionSpec(),)
    total, stage, charge, dual, speed, current, density, flow, momentum, energy, partials = (
        map_blocks(sweep, mesh, operands, specs)
    )
    if rk is None:
        return total
    if conserved is not None:
        if conserve:
            totals = jnp.stack((momentum, energy)).sum(axis=-4, keepdims=True)
            conserved = group_moments(totals, pre.collisions.self_groups)
        else:
            conserved = conserved_moments(total if prev is None else stage, pre.collisions)
    damping_moment = speed if closure.speed is not None else None
    if projected and has_apar:
        damping_moment = current
        current = current * pre.fields.apar_gyro_weight.reshape(current.shape)
    carried = charge, dual if boundary is not None else None, damping_moment, conserved
    flux = jnp.sum(current.reshape(nsp, nmu, ns, nx, ny), axis=(0, 1)) if has_apar else None
    measurement = None
    if partial_shape:
        rates = jnp.moveaxis(partials.sum(axis=(-3, -2)), -1, 0)
        axes = tuple(range(g.ndim - 3))
        conjugates = [jnp.sum(pre.species.bessel * density, axis=axes)]
        if has_apar:
            conjugates.append(jnp.sum(bessel * flow, axis=axes))
        if bpar is not None:
            conjugates.append(jnp.sum(pre.fields.bpar_chi_factor * density, axis=axes))
        measurement = rates, tuple(conjugates)
    return (
        None if defer else total,
        stage if prev is not None else None,
        (carried, flux),
        measurement,
    )
