"""Native electrostatic, collision and moment kernel bindings."""

from typing import overload

import jax
import jax.numpy as jnp
import numpy as np
from jax import ffi
from jax.sharding import PartitionSpec

from gyaradax import sharding
from gyaradax.backends.cuda import library
from gyaradax.backends.cuda.dispatch import rk_aliases, velocity_axes
from gyaradax.backends.cuda.tables import collision_table, electrostatic_tables
from gyaradax.backends.planning import CollisionStrategy, ExecutionPlan, LinearStrategy
from gyaradax.operators.collisions import conservation_correction


def pack_shift_maps(pre):
    """Pack precomputed shift maps into (9, ns, nkx, nky, 2) int32 array."""
    valid_jax = jnp.array(pre.native.valid_shift)
    s_map_jax = jnp.where(valid_jax, pre.native.s_shift, -1).astype(jnp.int32)
    kx_map_jax = jnp.array(pre.native.kx_shift).astype(jnp.int32)
    return jnp.stack([s_map_jax, kx_map_jax], axis=-1).copy()


@overload
def electrostatic(
    mesh, df, phi, pre, params, plan: ExecutionPlan, *, rk: None = None
) -> jax.Array: ...


@overload
def electrostatic(
    mesh, df, phi, pre, params, plan: ExecutionPlan, *, rk: tuple
) -> tuple[jax.Array, jax.Array | None, None]: ...


def electrostatic(mesh, df, phi, pre, params, plan: ExecutionPlan, *, rk=None):
    """Bind the common ES/DS prefix and the optional RK suffix in native ABI order."""
    fuse = plan.collisions is CollisionStrategy.FUSED
    match plan.linear:
        case LinearStrategy.DS:
            tables = pre.ds
            assert tables is not None
            name = "gyaradax.stencil.linear_rhs_ds"
        case LinearStrategy.ES:
            tables = electrostatic_tables(
                pre,
                df.shape,
                float(params.numerics.disp_vp),
                float(params.physics.drive_scale),
                fuse,
            )
            name = "gyaradax.stencil.linear_rhs_es"
        case _:
            raise ValueError(f"Expected an electrostatic stencil, got {plan.linear}")
    ns, nkx, nky = df.shape[-3:]
    coll = tables.coll_stencil if fuse else None
    if coll is None:
        coll = (
            jnp.zeros((1, 2), jnp.float32)
            if plan.linear is LinearStrategy.DS
            else jnp.zeros((1,), jnp.float64)
        )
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
    return out[0], out[1] if prev is not None else None, None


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


def collision_rhs(mesh, df, params, pre):
    """Collision RHS from the collision_rhs kernel, conservation correction in JAX."""
    kinetic = df.ndim == 6
    ns, nkx, nky = df.shape[-3:]

    def apply(stencil):
        (out,) = _velocity_call(
            mesh,
            "gyaradax.stencil.collision_rhs",
            (df.astype(jnp.complex128), collision_table(stencil, df.shape)),
            (velocity_axes(df), ("sp", None, "vp", "mu")),
            dict(ns=np.int32(ns), nxy=np.int32(nkx * nky)),
            (True,),
            True,
        )
        return out if kinetic else out[None]

    term = apply(pre.collisions.stencil)
    if (params.physics.coll_mom_conservation or params.physics.coll_ene_conservation) and (
        pre.collisions.mom_factor is not None
    ):
        # the correction is taken from the self-collision part, as in collision_term
        base = (
            apply(pre.collisions.self_stencil) if pre.collisions.self_stencil is not None else term
        )
        weights = pre.collisions.weights
        if kinetic:
            term = term + jax.vmap(conservation_correction)(base, *weights)
        else:
            term = term + conservation_correction(base[0], *weights)[None]
    return term if kinetic else term[0]


def field_moments(mesh, g, weights, g2f=None, apar=None, *, per_species=False):
    """Sum w*f over velocity, optionally retaining the species dimension."""
    ns, nkx, nky = g.shape[3:]
    n_w = len(weights)
    use_g2f = g2f is not None
    if use_g2f and apar is None:
        raise ValueError("Mixed-variable field moments require A_parallel")
    if per_species and (mesh is not None or n_w != 2):
        raise ValueError("Parallel projection requires two local moments per species")
    w = [jnp.broadcast_to(x, g.shape).astype(jnp.float64) for x in weights]
    args = (
        g.astype(jnp.complex128),
        w[0],
        w[1] if n_w > 1 else jnp.zeros((1,), dtype=jnp.float64),
        jnp.broadcast_to(g2f, g.shape).astype(jnp.float64)
        if use_g2f
        else jnp.zeros((1,), dtype=jnp.float64),
        apar.astype(jnp.complex128)
        if use_g2f and apar is not None
        else jnp.zeros((1,), dtype=jnp.complex128),
    )

    def moments(g_l, w0, w1, g2f_l, apar_l):
        batch = g_l.shape[:1] if per_species else ()
        n_rows = int(np.prod(g_l.shape[1:3] if per_species else g_l.shape[:3]))
        n_spatial = ns * nkx * nky
        n_chunks = library.moment_chunks(n_rows, n_spatial)
        outputs = (jax.ShapeDtypeStruct((*batch, n_chunks, n_w, n_spatial), jnp.complex128),)
        (partial,) = ffi.ffi_call(
            "gyaradax.stencil.field_moments",
            outputs,
            vmap_method="sequential" if per_species else "expand_dims",
        )(
            g_l,
            w0,
            w1,
            g2f_l,
            apar_l[None] if per_species else apar_l,
            n_rows=np.int32(n_rows),
            n_spatial=np.int32(n_spatial),
            n_chunks=np.int32(n_chunks),
            n_w=np.int32(n_w),
            use_g2f=np.int32(use_g2f),
        )
        m = jnp.sum(partial, axis=-3)
        if mesh is not None:
            m = jax.lax.psum(m, axis_name=tuple(mesh.axis_names))
        if per_species:
            m = m.reshape(*batch, n_w, ns, nkx, nky)
            return m[:, 0], m[:, 1]
        return m

    if mesh is None:
        m = moments(*args)
        if per_species:
            return m
    else:
        vel = ("sp", "vp", "mu")
        m = sharding.velocity_map(moments, mesh, args, (vel, vel, vel, vel, ()), PartitionSpec())
    m = m.reshape(n_w, ns, nkx, nky)
    return [m[k] for k in range(n_w)]
