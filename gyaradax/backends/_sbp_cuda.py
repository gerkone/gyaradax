"""Single-device FP64 SBP 4-2 linear stage on the physical distribution."""

import jax
import jax.numpy as jnp
import numpy as np
from jax import ffi

from gyaradax.operators.sbp_origin import origin_plane_rate


def sbp_linear_rhs(f, phi, apar, bpar, coll, params, pre):
    """Apply the SBP orbit, damping and remaining linear terms in one launch."""
    sbp = pre["sbp"]
    nv, nm, ns, nx, ny = f.shape[-5:]
    nsp = f.shape[0] if f.ndim == 6 else 1
    nvel = nsp * nv * nm
    zero = jnp.zeros(1, jnp.float64)
    absent = jnp.zeros(1, jnp.complex128)

    # put a cell's complete velocity vector in adjacent lanes
    def cells(x):
        return jnp.moveaxis(x.reshape(nvel, ns, nx, ny), 0, -1)

    def by_s(x):
        return x.reshape(-1, ns).T

    def gyro(x):
        return jnp.moveaxis(x.reshape(nsp * nm, ns, nx, ny), 0, -1)

    origin = sbp.get("origin")
    origin_rhs = absent
    if origin is not None:
        origin_rhs = origin_plane_rate(f, params, origin)
    result = ffi.ffi_call(
        "sbp_linear_rhs_ffi",
        jax.ShapeDtypeStruct((ns, nx, ny, nvel), jnp.complex128),
        vmap_method="sequential",
    )(
        cells(f.astype(jnp.complex128)),
        phi.astype(jnp.complex128),
        absent if apar is None else apar.astype(jnp.complex128),
        absent if bpar is None else bpar.astype(jnp.complex128),
        absent if coll is None else cells(coll),
        origin_rhs,
        gyro(pre["bessel"]),
        zero if apar is None else cells(pre["apar_chi_factor"]),
        gyro(pre["bpar_chi_factor"]) if "bpar_chi_factor" in pre else zero,
        by_s(sbp["mass"]),
        by_s(sbp["amplitude"]),
        by_s(sbp["maxwell"]),
        sbp["norm"],
        sbp["velocity"],
        sbp["boundary_rows"],
        sbp["trace"],
        sbp["minus"].astype(jnp.int32),
        sbp["plus"].astype(jnp.int32),
        sbp["active"],
        sbp["face_slot"],
        sbp["mu_basis"],
        sbp["face_correction"],
        jnp.moveaxis(sbp["field_rows"], 1, -1),
        cells(sbp["field_gradient"]),
        sbp.get("average", zero),
        sbp.get("zonal_lift", zero),
        by_s(pre["utrap"]),
        by_s(pre["abs_dum2_par"]),
        by_s(pre["abs_dum2_vp"]),
        by_s(pre["drift_x"]),
        by_s(pre["drift_y"]),
        pre["kx_b"],
        pre["ky_b"],
        jnp.moveaxis(pre["dmaxwel_fm_ek"].reshape(nvel, ns, ny), 0, -1),
        pre["hyper"],
        nv=np.int32(nv),
        nm=np.int32(nm),
        dv=np.float64(pre["dvp"]),
        disp_par=np.float64(params.disp_par),
        disp_vp=np.float64(params.disp_vp),
        drive=np.float64(params.drive_scale),
    )
    return jnp.moveaxis(result, -1, 0).reshape(f.shape)
