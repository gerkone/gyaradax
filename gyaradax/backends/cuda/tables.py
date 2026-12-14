"""Real coefficient tables shared by native electrostatic CUDA kernels."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from gyaradax.operators import stencils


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


def electrostatic_tables(pre, shape, disp_vp, drive_scale, with_collisions) -> ElectrostaticTables:
    """Fold the vpar stencil and drive in FP64 before any double-single conversion."""
    kinetic = len(shape) == 6
    nsp = shape[0] if kinetic else 1
    nv, nmu, ns, nkx, nky = shape[-5:]

    def sp6(x):
        x = jnp.asarray(x, dtype=jnp.float64)
        return x if kinetic else x[None]

    def table(value, shape, out_shape):
        return jnp.broadcast_to(sp6(value), shape).reshape(out_shape)

    def per_species(value):
        return jnp.broadcast_to(jnp.asarray(value, dtype=jnp.float64).reshape(-1), (nsp,))

    inv_dvp = 1.0 / float(pre.grid.dvp)
    d1 = jnp.asarray(stencils.VPAR_D1, dtype=jnp.float64)
    d4 = jnp.asarray(stencils.VPAR_D4, dtype=jnp.float64)
    mu_s = (nsp, 1, nmu, ns, 1, 1)
    v_mu_s = (nsp, nv, nmu, ns, 1, 1)
    utrap = table(pre.species.utrap, mu_s, (nsp, nmu, ns, 1))
    abs_vp = table(pre.species.abs_dum2_vp, mu_s, (nsp, nmu, ns, 1))
    wvp = utrap * inv_dvp * d1 + disp_vp * abs_vp * inv_dvp * d4

    fmaxwl = table(pre.species.fmaxwl, v_mu_s, (nsp, nv, nmu, ns))
    signz0 = per_species(pre.species.signz0)[:, None, None, None]
    tmp0 = per_species(pre.species.tmp0)[:, None, None, None]
    dmaxwel = table(pre.species.dmaxwel_fm_ek, (nsp, nv, nmu, ns, 1, nky), (nsp, nv, nmu, ns, nky))

    s_upar = sp6(pre.native.streaming.s_upar_tab)
    if s_upar.shape[2] != 1:
        raise ValueError(f"CUDA linear_rhs expects mu-independent s_upar_tab, got {s_upar.shape}")
    n_class = s_upar.shape[-2]
    coll = None
    if with_collisions:
        coll = jnp.broadcast_to(sp6(pre.collisions.stencil), (nsp, 9, nv, nmu, ns))
    return ElectrostaticTables(
        bessel=table(pre.species.bessel, (nsp, 1, nmu, ns, nkx, nky), (nsp, nmu, ns, nkx, nky)),
        s_upar_tab=jnp.broadcast_to(s_upar, (nsp, nv, 1, ns, n_class, 9)).reshape(
            nsp, nv, ns, n_class, 9
        ),
        s_t7_tab=jnp.broadcast_to(
            sp6(pre.native.streaming.s_t7_tab), (nsp, nv, nmu, ns, n_class, 9)
        ),
        wvp=wvp,
        drift_x=table(pre.species.drift_x, v_mu_s, (nsp, nv, nmu, ns)),
        drift_y=table(pre.species.drift_y, v_mu_s, (nsp, nv, nmu, ns)),
        drive_a=drive_scale * dmaxwel,
        drive_b=drive_scale * signz0 * fmaxwl * (1.0 / jnp.maximum(tmp0, 1e-15)),
        hyper=jnp.broadcast_to(pre.grid.hyper, (1, 1, 1, nkx, nky)).reshape(nkx, nky),
        kx_vals=jnp.asarray(pre.grid.kx_b).reshape(-1)[:nkx],
        ky_vals=jnp.asarray(pre.grid.ky_b).reshape(-1)[:nky],
        coll_stencil=coll,
    )
