"""Native closure of the velocity sweep, double-single stencil and collision kernels."""

import jax
import jax.numpy as jnp
import numpy as np
from jax import ffi
from jax.sharding import PartitionSpec

from gyaradax import sharding
from gyaradax.backends.cuda.closure import Closure, ProjectedDamping, SignedBasis, gyro_field
from gyaradax.backends.cuda.dispatch import rk_aliases, velocity_axes
from gyaradax.backends.cuda.tables import collision_centre, collision_table
from gyaradax.backends.jax.stencils import StencilTable, apply_parallel
from gyaradax.backends.planning import CollisionStrategy
from gyaradax.operators.collisions import conservation_correction, conserved_moments
from gyaradax.operators.stencils import VPAR_D1, VPAR_D4


# the 9-point tables hold taps -4 to 4, with nonzero weights on -2 to 2
_CENTRE = 4
_NEAR = slice(_CENTRE - 2, _CENTRE + 3)


def _links(native):
    """Fourier point across the first and last row of every field line, -1 when open."""
    ky = jnp.arange(native.kx_shift.shape[-1], dtype=jnp.int32)
    ends = ((_CENTRE - 1, 0), (_CENTRE + 1, -1))
    return jnp.stack(
        [
            jnp.where(native.valid_shift[end], native.kx_shift[end] * ky.size + ky, -1)
            for end in ends
        ]
    ).astype(jnp.int32)


def _stream_rows(table, shape):
    """Weights of the open and linked rows as a sum and four differences, padded to six."""
    ns = table.shape[-3]
    row = jnp.arange(ns)
    boundary = jnp.where(row < 2, row, jnp.where(row >= ns - 2, row - ns + 5, 2))
    taps = table[..., _NEAR]

    def rows(classes):
        w = taps[..., row, classes, :]
        order = (w.sum(axis=-1), *(w[..., i] for i in (0, 1, 3, 4)), jnp.zeros_like(w[..., 0]))
        return jnp.broadcast_to(jnp.stack(order, axis=-1), (*shape[:-2], len(order)))

    return jnp.stack((rows(boundary), rows(jnp.full(ns, 2))))


class _VelocitySigns:
    """Tables with a common velocity factor, reduced to one velocity of each sign.

    The upwinded stencils depend on vpar through its sign and a factor that does not vary
    along the field line, so the reduced fields need one evaluation per sign.
    """

    def __init__(self, envelope):
        self.index = tuple(f(envelope, axis=-5, keepdims=True) for f in (jnp.argmax, jnp.argmin))

    def sample(self, x):
        return [jnp.take_along_axis(x, i, axis=-5) for i in self.index]

    def apply(self, native, table, factor, sources):
        """Parallel stencil of one source per sign, divided by the velocity factor."""
        tables = zip(self.sample(table), self.sample(factor), sources, strict=True)
        return jnp.stack(
            [
                apply_parallel(native, x, StencilTable(w / scale, native.par_stencil_class))
                for w, scale, x in tables
            ]
        )


def _projected_damping(moments, signs, species, native):
    """Parallel damping of the projected charge and of its moment with the speed."""
    projection = native.streaming.projection
    maxwell = species.fmaxwl[..., :1, :1, :, :]
    factor = species.abs_dum2_par[..., :1, :, :] * jnp.ones_like(projection.speed)
    charge, _, speed_charge, _ = moments

    def damped(gram, moment):
        source = gram * jnp.sum(projection.gyro_weight * moment, axis=-4, keepdims=True)
        shape = signs.sample(species.fmaxwl / maxwell)
        sources = [-species.bessel * f * source for f in shape]
        return signs.apply(native, projection.s_disp_par_tab, factor, sources)

    odd = damped(projection.current, speed_charge)
    even = jnp.zeros_like(odd)
    if projection.density is not None:
        even = damped(projection.density, charge)
    return ProjectedDamping(fields=jnp.stack((even, odd)), factor=factor * maxwell)


def closure(g, fields, moments, params, pre, *, mixed, collision, mesh=None) -> Closure:
    """Form the tables and streaming fields of the upwinded finite differences."""
    phi, _, bpar = fields
    species, native = pre.species, pre.native
    cells = (*g.shape[:-2], 1, 1)

    def scalar(x):
        return x.reshape(x.shape + (1,) * (g.ndim - x.ndim))

    signz = scalar(species.signz0)
    maxwell = signz * species.fmaxwl / jnp.maximum(scalar(species.tmp0), 1e-15)
    scale = params.physics.drive_scale
    drive = scale * species.drive_per_ky
    entries = (maxwell, scale * maxwell, 0.0, drive, species.drift_x, species.drift_y)
    coeff = jnp.stack([jnp.broadcast_to(x, cells) for x in entries], axis=-1)

    trap = species.utrap / pre.grid.dvp
    diss = params.numerics.disp_vp * species.abs_dum2_vp / pre.grid.dvp
    taps = [d1 * trap + d4 * diss for d1, d4 in zip(VPAR_D1, VPAR_D4, strict=True)]
    if collision is CollisionStrategy.FUSED:
        own = collision_centre(pre.collisions.stencil)
        taps[1:4] = [x + y for x, y in zip(taps[1:4], own, strict=True)]
    # the sweep reconstructs samples two planes ahead, so the taps carry that maxwellian
    taps.append(jnp.roll(maxwell, -2, axis=-5))
    taps = jnp.stack([jnp.broadcast_to(x, cells) for x in taps], axis=-1)

    # the charge stays in the table, so a neutral species keeps both velocity signs
    envelope = species.upar[..., :1, :, :] * species.fmaxwl[..., :1, :1, :, :]
    signs = _VelocitySigns(envelope)
    psi = gyro_field(phi, bpar, pre)
    streaming = signs.apply(native, native.streaming.s_t7_tab, envelope, (psi, psi))
    # the stencils treat a resting particle like a falling one
    speed = damping = None
    projection = native.streaming.projection
    if projection is not None:
        speed = projection.speed[0] if g.ndim == 6 else projection.speed
        damping = _projected_damping(moments, signs, species, native)
    return Closure(
        maxwell=maxwell,
        coeff=coeff,
        taps=taps,
        stream=_stream_rows(native.streaming.s_upar_tab, g.shape),
        streaming=SignedBasis(
            field=streaming, envelope=jnp.where(envelope == 0, -1e-300, envelope)
        ),
        links=_links(native),
        speed=speed,
        projection=damping,
    )


def pack_shift_maps(pre):
    """Pack precomputed shift maps into (9, ns, nkx, nky, 2) int32 array."""
    valid_jax = jnp.array(pre.native.valid_shift)
    s_map_jax = jnp.where(valid_jax, pre.native.s_shift, -1).astype(jnp.int32)
    kx_map_jax = jnp.array(pre.native.kx_shift).astype(jnp.int32)
    return jnp.stack([s_map_jax, kx_map_jax], axis=-1).copy()


def double_single(mesh, df, phi, pre, collision: CollisionStrategy, *, rk=None):
    """Bind the electrostatic double-single stencil and its optional RK suffix in ABI order.

    Args:
        mesh: Device mesh, or None.
        df: Distribution, 5D or 6D.
        phi: Electrostatic potential.
        pre: Precomputed coefficients with ``ds``.
        collision: Whether the sweep applies the collision stencil.
        rk: ``(prev, acc, bracket, collision_rhs, c_acc, c_stage)`` of an RK stage, or None.

    Returns:
        The linear rate, or ``(accumulator, stage)`` with ``rk``.
    """
    fuse = collision is CollisionStrategy.FUSED
    tables = pre.ds
    name = "gyaradax.stencil.linear_rhs_ds"
    ns, nkx, nky = df.shape[-3:]
    coll = tables.coll_stencil if fuse else None
    if coll is None:
        coll = jnp.zeros((1, 2), jnp.float32)
    attrs = dict(
        ns=np.int32(ns),
        nkx=np.int32(nkx),
        nky=np.int32(nky),
        n_class=np.int32(tables.s_t7_tab.shape[4]),
        has_coll=np.int32(fuse),
    )
    vel = velocity_axes(df)
    sp_mu, sp_v, sp_v_mu = ("sp", "mu"), ("sp", "vp"), ("sp", "vp", "mu")
    classes = jnp.broadcast_to(pre.native.par_stencil_class, (ns, nkx, nky)).astype(jnp.int32)
    operands = (
        (df.astype(jnp.complex128), vel),
        (phi.astype(jnp.complex128), ()),
        (tables.bessel, sp_mu),
        (tables.s_upar_tab, sp_v),
        (tables.s_t7_tab, sp_v_mu),
        (classes, ()),
        (pack_shift_maps(pre).reshape(9, ns, nkx, nky, 2), ()),
        (tables.wvp, sp_mu),
        (tables.drift_x, sp_v_mu),
        (tables.drift_y, sp_v_mu),
        (tables.drive_a, sp_v_mu),
        (tables.drive_b, sp_v_mu),
        (tables.hyper, ()),
        (tables.kx_vals, ()),
        (tables.ky_vals, ()),
        (coll, ("sp", None, "vp", "mu")),
    )
    prev = None
    results = (True,)
    aliases = {}
    if rk is not None:
        name += "_rk"
        prev, acc, bracket, collision_rhs, c_acc, c_stage = rk
        aliases = rk_aliases(len(operands) + 1, df, prev, acc, bracket, collision_rhs)
        want_stage = prev is not None
        coef = jnp.stack([jnp.asarray(c_acc, jnp.float64), jnp.asarray(c_stage, jnp.float64)])
        operands += (
            ((prev if want_stage else df).astype(jnp.complex128), vel),
            (acc.astype(jnp.complex128), vel),
            (
                (jnp.zeros((1,), jnp.complex128), ())
                if bracket is None
                else (bracket.astype(jnp.complex128), vel)
            ),
            (jnp.zeros((1,), jnp.complex128), ())
            if collision_rhs is None
            else (collision_rhs, vel),
            (coef, ()),
        )
        attrs.update(
            has_bracket=np.int32(bracket is not None),
            has_collision_rhs=np.int32(collision_rhs is not None),
            has_stage=np.int32(want_stage),
        )
        results = (True, want_stage)
    args, axes = zip(*operands)
    out = _velocity_call(mesh, name, args, axes, attrs, results, fuse, aliases=aliases)
    if rk is None:
        return out[0]
    return out[0], out[1] if prev is not None else None


def _shard_halos(mesh, f, with_mu):
    """Inside ``velocity_map``: (vpar halo, mu halo) of a 6D block, None for an unsharded axis.

    See include/gyaradax/execution/native/shard_halo.cuh for the layouts. Each vpar
    edge has two halo planes. Each mu edge has one, extended by one vpar plane on
    either side for stencil corners.
    """
    n_vp, n_mu = mesh.shape["vp"], mesh.shape["mu"]
    vp_halo = sharding.halo_planes(f, 1, "vp", n_vp) if n_vp > 1 else None
    if not with_mu or n_mu == 1:
        return vp_halo, None

    def mu_edges(x):
        return jnp.concatenate([x[:, :, :1], x[:, :, -1:]], axis=2)

    if vp_halo is None:
        lo = hi = jnp.zeros_like(mu_edges(f[:, :1]))
    else:
        lo, hi = mu_edges(vp_halo[:, 1:2]), mu_edges(vp_halo[:, 2:3])
    edges = jnp.concatenate([lo, mu_edges(f), hi], axis=1)
    return vp_halo, sharding.halo_planes(edges, 2, "mu", n_mu, width=1)


def _velocity_call(mesh, name, args, axes, attrs, results, with_mu, *, aliases=None):
    """Call the velocity-stencil kernel ``name`` on df = args[0], per (sp, vp, mu) block when sharded.

    ``axes`` gives the mesh axes of each argument's leading dims. The kernel also takes the vpar
    and (with ``with_mu``) mu halos of df and the local nsp, nv, nmu. ``results`` flags each
    output as df-shaped (True) or a (1,) placeholder.
    """
    kinetic = args[0].ndim == 6
    none = jnp.zeros((1,), jnp.complex128)

    def kernel(*xs):
        d = xs[0] if kinetic else xs[0][None]
        vp_halo, mu_halo = (None, None) if mesh is None else _shard_halos(mesh, d, with_mu)
        outs = tuple(
            jax.ShapeDtypeStruct(xs[0].shape if r else (1,), jnp.complex128) for r in results
        )
        return tuple(
            ffi.ffi_call(name, outs, vmap_method="expand_dims", input_output_aliases=aliases)(
                *xs,
                none if vp_halo is None else vp_halo,
                none if mu_halo is None else mu_halo,
                nsp=np.int32(d.shape[0]),
                nv=np.int32(d.shape[1]),
                nmu=np.int32(d.shape[2]),
                has_vp_halo=np.int32(vp_halo is not None),
                has_mu_halo=np.int32(mu_halo is not None),
                **attrs,
            )
        )

    if mesh is None:
        return kernel(*args)
    vel = PartitionSpec(*velocity_axes(args[0]))
    specs = tuple(vel if r else PartitionSpec() for r in results)
    return sharding.velocity_map(kernel, mesh, args, axes, specs)


def collision_rhs(mesh, df, pre, moments=None):
    """Collision RHS from the collision_rhs kernel, conservation correction in JAX."""
    ns, nkx, nky = df.shape[-3:]
    tables = pre.collisions
    (term,) = _velocity_call(
        mesh,
        "gyaradax.stencil.collision_rhs",
        (df.astype(jnp.complex128), collision_table(tables.stencil, df.shape)),
        (velocity_axes(df), ("sp", None, "vp", "mu")),
        dict(ns=np.int32(ns), nxy=np.int32(nkx * nky)),
        (True,),
        True,
    )
    if moments is None:
        moments = conserved_moments(df, tables)
    return term if moments is None else term + conservation_correction(moments, tables)
