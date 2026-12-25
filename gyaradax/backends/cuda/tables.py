"""Real coefficient tables shared by CUDA kernels."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from gyaradax.operators import stencils
from gyaradax.operators.collisions import _SHIFTS, COLLISION_WIDTH


def collision_table(stencil, shape):
    nsp = shape[0] if len(shape) == 6 else 1
    nv, nmu, ns = shape[-5:-2]
    return jnp.broadcast_to(jnp.asarray(stencil, jnp.float64), (nsp, COLLISION_WIDTH, nv, nmu, ns))


def collision_centre(stencil):
    """Collision weights of the previous, own and next velocity at the same magnetic moment."""
    taps = jnp.moveaxis(jnp.asarray(stencil, jnp.float64), -4, 0)
    return [taps[_SHIFTS.index((dv, 0))][..., None, None] for dv in (-1, 0, 1)]


def neighbour_table(stencil, maxwell, shape):
    """Collision weights of both neighbouring magnetic moments, one velocity plane ahead.

    Entry v holds the weights of plane v + 1 in the rates at v, v + 1 and v + 2, each for the
    neighbour below and above. The table is cyclic, so the last entry holds the first plane.

    Args:
        stencil: Collision stencil, (9, nv, nmu, ns) with an optional species axis in front.
        maxwell: Maxwellian that reconstructs mixed samples, (..., nv, nmu, ns, 1, 1), or None.
        shape: Shape of the distribution with its species axis.

    Returns:
        Weights, then the maxwellian of both neighbours, along the last axis.
    """
    cells = shape[:-2]
    taps = jnp.moveaxis(jnp.asarray(stencil, jnp.float64), -4, 0)
    entries = [
        jnp.roll(taps[_SHIFTS.index((1 - ahead, dmu))], -ahead, axis=-3)
        for ahead in range(3)
        for dmu in (-1, 1)
    ]
    if maxwell is not None:
        plane = jnp.roll(maxwell[..., 0, 0], -1, axis=-3)
        entries += [jnp.roll(plane, -dmu, axis=-2) for dmu in (-1, 1)]
    return jnp.stack([jnp.broadcast_to(x, cells) for x in entries], axis=-1)


def conservation_table(tables, shape):
    """Moment weights and correction factors of momentum and energy at each velocity cell."""
    nsp = shape[0] if len(shape) == 6 else 1
    entries = (tables.mom_weight, tables.ene_weight, tables.mom_factor, tables.ene_factor)
    cells = (nsp, *shape[-5:-2])
    return jnp.stack([jnp.broadcast_to(x, cells) for x in entries], axis=-1)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class ElectrostaticTables:
    bessel: jax.Array
    s_upar_tab: jax.Array
    s_t7_tab: jax.Array
    wvp: jax.Array
    drift_x: jax.Array
    drift_y: jax.Array
    drive_a: jax.Array
    drive_b: jax.Array
    hyper: jax.Array
    kx_vals: jax.Array
    ky_vals: jax.Array
    coll_stencil: jax.Array | None


@dataclass(frozen=True, slots=True)
class SpeciesLayout:
    """Broadcast coefficient tables to the explicit species axis required by CUDA."""

    kinetic: bool
    nsp: int
    dtype: object = None

    def expand(self, value):
        x = jnp.asarray(value, dtype=self.dtype)
        return x if self.kinetic else x[None]

    def table(self, value, shape, out_shape):
        return jnp.broadcast_to(self.expand(value), shape).reshape(out_shape)

    def per_species(self, value):
        return jnp.broadcast_to(jnp.asarray(value, dtype=jnp.float64).reshape(-1), (self.nsp,))

    def parallel(self, c, nv, ns, n_class):
        if c.shape[2] != 1:
            raise ValueError(f"CUDA linear_rhs expects mu-independent stencil, got {c.shape}")
        return jnp.broadcast_to(c, (self.nsp, nv, 1, ns, n_class, 9)).reshape(
            self.nsp, nv, ns, n_class, 9
        )


def electrostatic_tables(pre, shape, disp_vp, drive_scale, with_collisions) -> ElectrostaticTables:
    """Fold the vpar stencil and drive in FP64 before any double-single conversion."""
    kinetic = len(shape) == 6
    nsp = shape[0] if kinetic else 1
    nv, nmu, ns, nkx, nky = shape[-5:]

    layout = SpeciesLayout(kinetic, nsp, jnp.float64)
    table = layout.table
    inv_dvp = 1.0 / float(pre.grid.dvp)
    d1 = jnp.asarray(stencils.VPAR_D1, dtype=jnp.float64)
    d4 = jnp.asarray(stencils.VPAR_D4, dtype=jnp.float64)
    mu_s = (nsp, 1, nmu, ns, 1, 1)
    v_mu_s = (nsp, nv, nmu, ns, 1, 1)
    utrap = table(pre.species.utrap, mu_s, (nsp, nmu, ns, 1))
    abs_vp = table(pre.species.abs_dum2_vp, mu_s, (nsp, nmu, ns, 1))
    wvp = utrap * inv_dvp * d1 + disp_vp * abs_vp * inv_dvp * d4

    fmaxwl = table(pre.species.fmaxwl, v_mu_s, (nsp, nv, nmu, ns))
    signz0 = layout.per_species(pre.species.signz0)[:, None, None, None]
    tmp0 = layout.per_species(pre.species.tmp0)[:, None, None, None]
    dmaxwel = table(pre.species.dmaxwel_fm_ek, (nsp, nv, nmu, ns, 1, nky), (nsp, nv, nmu, ns, nky))

    s_upar = layout.expand(pre.native.streaming.s_upar_tab)
    n_class = s_upar.shape[-2]
    return ElectrostaticTables(
        bessel=table(pre.species.bessel, (nsp, 1, nmu, ns, nkx, nky), (nsp, nmu, ns, nkx, nky)),
        s_upar_tab=layout.parallel(s_upar, nv, ns, n_class),
        s_t7_tab=jnp.broadcast_to(
            layout.expand(pre.native.streaming.s_t7_tab), (nsp, nv, nmu, ns, n_class, 9)
        ),
        wvp=wvp,
        drift_x=table(pre.species.drift_x, v_mu_s, (nsp, nv, nmu, ns)),
        drift_y=table(pre.species.drift_y, v_mu_s, (nsp, nv, nmu, ns)),
        drive_a=drive_scale * dmaxwel,
        drive_b=drive_scale * signz0 * fmaxwl * (1.0 / jnp.maximum(tmp0, 1e-15)),
        hyper=jnp.broadcast_to(pre.grid.hyper, (1, 1, 1, nkx, nky)).reshape(nkx, nky),
        kx_vals=jnp.asarray(pre.grid.kx_b).reshape(-1)[:nkx],
        ky_vals=jnp.asarray(pre.grid.ky_b).reshape(-1)[:nky],
        coll_stencil=collision_table(pre.collisions.stencil, shape) if with_collisions else None,
    )
