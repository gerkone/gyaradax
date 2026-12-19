"""General native stencil, including electromagnetic and conservative projections."""

from typing import Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import ffi
from jax.sharding import PartitionSpec

from gyaradax import sharding
from gyaradax.backends.cuda.native import field_moments, pack_shift_maps
from gyaradax.backends.cuda.tables import SpeciesLayout, collision_table
from gyaradax.core.state import GKPre
from gyaradax.operators import stencils
from gyaradax.operators.fields import g_to_f


def stage_inputs(g, apar, params, pre):
    """Reduce both projection weights per species and reuse physical f for the stage."""
    proj = pre.native.streaming.projection
    if proj is None:
        return g_to_f(g, apar, params, pre), None

    def species(x):
        return x if g.ndim == 6 else x[None]

    skin = species(pre.fields.g2f_factor) if apar is not None else None
    weights = (species(proj.dproj_w0), species(proj.dproj_w1))
    f, values = field_moments(None, species(g), weights, skin, apar, per_species=True)
    return f.reshape(g.shape), values


def linear_rhs(
    mesh,
    df: jnp.ndarray,
    phi: jnp.ndarray,
    pre: GKPre,
    params,
    apar: Optional[jnp.ndarray] = None,
    bpar: Optional[jnp.ndarray] = None,
    df_is_g: bool = False,
    dproj: Optional[Tuple[jnp.ndarray, jnp.ndarray]] = None,
    *,
    rk=None,
    collisions=False,
):
    """Fused linear RHS kernel, all species in one launch.

    df is 5D (adiabatic) or 6D (kinetic). With apar, df_is_g selects whether
    df holds the mixed variable g (the kernel forms f = g + g2f*apar) or f.
    dproj = (m0, m1) enables the conservative parallel dissipation projection.
    """
    kinetic = df.ndim == 6
    if kinetic:
        nsp, nv, nmu, ns, nkx, nky = df.shape
    else:
        nsp = 1
        nv, nmu, ns, nkx, nky = df.shape

    if pre.native is None:
        raise ValueError("CUDA linear_rhs needs the stencil class tables of linear_precompute")
    n_class = int(pre.native.streaming.s_upar_tab.shape[-2])

    layout = SpeciesLayout(kinetic, nsp)
    table = layout.table
    v_mu_s = (nsp, nv, nmu, ns, 1, 1)
    mu_s = (nsp, 1, nmu, ns, 1, 1)
    bessel = table(pre.species.bessel, (nsp, 1, nmu, ns, nkx, nky), (nsp, nmu, ns, nkx, nky))
    s_upar_tab = layout.parallel(layout.expand(pre.native.streaming.s_upar_tab), nv, ns, n_class)
    s_t7_tab = table(
        pre.native.streaming.s_t7_tab,
        (nsp, nv, nmu, ns, n_class, 9),
        (nsp, nv, nmu, ns, n_class, 9),
    )
    par_class = jnp.broadcast_to(pre.native.par_stencil_class, (ns, nkx, nky)).astype(jnp.int32)
    utrap = table(pre.species.utrap, mu_s, (nsp, nmu, ns))
    abs_vp = table(pre.species.abs_dum2_vp, mu_s, (nsp, nmu, ns))
    drift_x = table(pre.species.drift_x, v_mu_s, (nsp, nv, nmu, ns))
    drift_y = table(pre.species.drift_y, v_mu_s, (nsp, nv, nmu, ns))
    fmaxwl = table(pre.species.fmaxwl, v_mu_s, (nsp, nv, nmu, ns))
    dmaxwel = table(pre.species.dmaxwel_fm_ek, (nsp, nv, nmu, ns, 1, nky), (nsp, nv, nmu, ns, nky))
    # keeps the ky axis when nky == 1
    hyper = jnp.broadcast_to(pre.grid.hyper, (1, 1, 1, nkx, nky)).reshape(nkx, nky)
    kx_vals = pre.grid.kx_b.reshape(-1)[:nkx]
    ky_vals = pre.grid.ky_b.reshape(-1)[:nky]
    packed_maps = pack_shift_maps(pre).reshape(9, ns, nkx, nky, 2)

    # signz0/tmp0 are per-species buffer args (F64) in the kernel, not scalar attrs
    signz0 = layout.per_species(pre.species.signz0)
    tmp0 = layout.per_species(pre.species.tmp0)

    dummy_c = jnp.zeros((1,), dtype=jnp.complex128)
    dummy_r = jnp.zeros((1,), dtype=jnp.float64)

    has_apar = apar is not None and pre.fields.apar_chi_factor is not None
    if has_apar:
        assert apar is not None
        if pre.fields.apar_chi_vfac is None:
            raise ValueError(
                "CUDA EM linear_rhs needs pre.fields.apar_chi_vfac (linear_precompute)"
            )
        vel = (nsp, nv, 1, 1, 1, 1)
        chi_vfac = table(pre.fields.apar_chi_vfac, vel, (nsp, nv))
        # g2f = 0 makes the in-kernel g -> f conversion the identity
        if rk is not None:
            g2f_vfac = dummy_r
        elif df_is_g:
            g2f_vfac = table(pre.fields.g2f_vfac, vel, (nsp, nv))
        else:
            g2f_vfac = jnp.zeros((nsp, nv), dtype=jnp.float64)
        apar_buf = apar.astype(jnp.complex128)
    else:
        if df_is_g:
            raise ValueError("df_is_g requires apar")
        chi_vfac = g2f_vfac = dummy_r
        apar_buf = dummy_c

    has_bpar = bpar is not None and pre.fields.bpar_chi_factor is not None
    if has_bpar:
        assert bpar is not None
        bpar_chi = table(
            pre.fields.bpar_chi_factor, (nsp, 1, nmu, ns, nkx, nky), (nsp, nmu, ns, nkx, nky)
        )
        bpar_buf = bpar.astype(jnp.complex128)
    else:
        bpar_chi, bpar_buf = dummy_r, dummy_c

    has_dpc = dproj is not None
    if dproj is not None:
        assert pre.native.streaming.projection is not None
        full = (nsp, nv, nmu, ns, nkx, nky)
        s_disp_tab = layout.parallel(
            layout.expand(pre.native.streaming.projection.s_disp_par_tab), nv, ns, n_class
        )
        dproj_m0, dproj_m1 = dproj
        dproj_e0 = table(pre.native.streaming.projection.dproj_e0, full, full)
        dproj_e1 = table(pre.native.streaming.projection.dproj_e1, full, full)
    else:
        s_disp_tab = dproj_e0 = dproj_e1 = dummy_r
        dproj_m0 = dproj_m1 = dummy_c

    d1 = stencils.VPAR_D1
    d4 = stencils.VPAR_D4
    attrs = dict(
        ns=np.int32(ns),
        nkx=np.int32(nkx),
        nky=np.int32(nky),
        n_class=np.int32(n_class),
        has_apar=np.int32(has_apar),
        has_bpar=np.int32(has_bpar),
        has_dpc=np.int32(has_dpc),
        c_d1_0=float(d1[0]),
        c_d1_1=float(d1[1]),
        c_d1_3=float(d1[3]),
        c_d1_4=float(d1[4]),
        c_d4_0=float(d4[0]),
        c_d4_1=float(d4[1]),
        c_d4_2=float(d4[2]),
        c_d4_3=float(d4[3]),
        c_d4_4=float(d4[4]),
        dvp=float(pre.grid.dvp),
        disp_vp=float(params.numerics.disp_vp),
        drive_scale=float(params.physics.drive_scale),
    )
    vel = ("sp", "vp", "mu") if kinetic else ("vp", "mu")
    sp_v, sp_mu, sp_v_mu = ("sp", "vp"), ("sp", "mu"), ("sp", "vp", "mu")
    # kernel arguments in FFI order, with the mesh axes of their leading dims
    inputs = {
        "df": (df.astype(jnp.complex128), vel),
        "phi": (phi.astype(jnp.complex128), ()),
        "bessel": (bessel, sp_mu),
        "s_upar_tab": (s_upar_tab, sp_v),
        "s_t7_tab": (s_t7_tab, sp_v_mu),
        "par_class": (par_class, ()),
        "packed_maps": (packed_maps, ()),
        "utrap": (utrap, sp_mu),
        "abs_vp": (abs_vp, sp_mu),
        "drift_x": (drift_x, sp_v_mu),
        "drift_y": (drift_y, sp_v_mu),
        "dmaxwel": (dmaxwel, sp_v_mu),
        "fmaxwl": (fmaxwl, sp_v_mu),
        "hyper": (hyper, ()),
        "kx_vals": (kx_vals, ()),
        "ky_vals": (ky_vals, ()),
        "signz0": (signz0, ("sp",)),
        "tmp0": (tmp0, ("sp",)),
        "apar": (apar_buf, ()),
        "chi_vfac": (chi_vfac, sp_v),
        "g2f_vfac": (g2f_vfac, sp_v),
        "bpar": (bpar_buf, ()),
        "bpar_chi": (bpar_chi, sp_mu),
        "s_disp_tab": (s_disp_tab, sp_v),
        "dproj_m0": (dproj_m0, ("sp",)),
        "dproj_m1": (dproj_m1, ("sp",)),
        "dproj_e0": (dproj_e0, sp_v_mu),
        "dproj_e1": (dproj_e1, sp_v_mu),
    }
    args = tuple(x for x, _ in inputs.values())
    if rk is not None:
        if df_is_g:
            raise ValueError("Native RK requires physical inputs")
        prev, acc, extra, spectrum, spectrum_scale, c_acc, c_stage = rk
        outputs = (
            jax.ShapeDtypeStruct(df.shape, jnp.complex128),
            jax.ShapeDtypeStruct(df.shape if prev is not None else (1,), jnp.complex128),
        )
        total, stage = ffi.ffi_call(
            "gyaradax.stencil.linear_rhs_fused", outputs, vmap_method="expand_dims"
        )(
            *args,
            collision_table(pre.collisions.stencil, df.shape) if collisions else dummy_r,
            jnp.asarray([c_acc, c_stage], jnp.float64),
            prev.astype(jnp.complex128) if prev is not None else dummy_c,
            acc.astype(jnp.complex128),
            extra.astype(jnp.complex128) if extra is not None else dummy_c,
            spectrum if spectrum is not None else jnp.zeros((1,), jnp.complex64),
            nsp=np.int32(nsp),
            nv=np.int32(nv),
            nmu=np.int32(nmu),
            has_halo=np.int32(0),
            has_stage=np.int32(prev is not None),
            has_extra=np.int32(extra is not None),
            has_coll=np.int32(collisions),
            spectrum_scale=spectrum_scale,
            **attrs,
        )
        return total, stage if prev is not None else None, None

    names = tuple(inputs)
    axes = tuple(ax for _, ax in inputs.values())
    n_vp = mesh.shape["vp"] if mesh is not None else 1
    v_axis = 1 if kinetic else 0

    def kernel(*xs):
        halo = (dummy_c, dummy_r, dummy_r)
        if n_vp > 1:
            # vpar neighbours beyond the shard edges, for the in-kernel g -> f and vpar stencil
            halo = (sharding.halo_planes(xs[0], v_axis, "vp", n_vp), dummy_r, dummy_r)
            if has_apar:
                fm, g2f = xs[names.index("fmaxwl")], xs[names.index("g2f_vfac")]
                halo = (
                    halo[0],
                    sharding.halo_planes(fm, 1, "vp", n_vp),
                    sharding.halo_planes(g2f, 1, "vp", n_vp),
                )
        d = xs[0]
        nsp_l, nv_l, nmu_l = d.shape[:3] if kinetic else (1,) + d.shape[:2]
        return ffi.ffi_call(
            "gyaradax.stencil.linear_rhs_fused",
            [jax.ShapeDtypeStruct(d.shape, jnp.complex128)],
            vmap_method="expand_dims",
        )(
            *xs,
            *halo,
            nsp=np.int32(nsp_l),
            nv=np.int32(nv_l),
            nmu=np.int32(nmu_l),
            has_halo=np.int32(n_vp > 1),
            **attrs,
        )[0]

    if mesh is None:
        return kernel(*args)
    return sharding.velocity_map(kernel, mesh, args, axes, PartitionSpec(*vel))
