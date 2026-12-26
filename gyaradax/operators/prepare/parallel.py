"""Native parallel stencils and conservative damping projections."""

import jax.numpy as jnp

import gyaradax.operators.stencils as stencils
from gyaradax.core.config import DissipationProjection
from gyaradax.core.constants import EPS
from gyaradax.core.params import GKParams
from gyaradax.core.state import Projection, StreamingTables
from gyaradax.operators.prepare.species import SpeciesLayout


def native_tables(geometry, params, layout, sp, term7_fac, sgr_dist, ky):
    """Fused parallel stencils per stencil class and shift.

    Streaming + parallel dissipation (s_upar_tab), Landau (s_t7_tab) and dissipation-only
    (s_disp_par_tab) coefficients; the stencil of point (s, kx, ky) at shift i is
    tab[..., s, par_stencil_class[s, kx, ky], i]. The trailing singleton (kx, ky) axes of
    the coefficients become (class, shift).
    """
    upar, abs_par = sp.upar, sp.abs_dum2_par
    disp_par = jnp.asarray(params.numerics.parallel_disp, dtype=jnp.float64)
    spacing = jnp.asarray(sgr_dist, dtype=jnp.float64)
    d1p = jnp.asarray(stencils.D1_IPW_POS) / 12.0
    d1n = jnp.asarray(stencils.D1_IPW_NEG) / 12.0
    d4p = jnp.asarray(stencils.D4_IPW_POS) / 12.0
    d4n = jnp.asarray(stencils.D4_IPW_NEG) / 12.0
    if upar.shape[-2:] != (1, 1) or term7_fac.shape[-2:] != (1, 1):
        raise ValueError("stencil class tables need (kx, ky)-independent coefficients")

    upar_sign = jnp.sign(upar)
    s_d1_upar = jnp.where(upar_sign > 0, d1p, d1n)
    s_d4_upar = jnp.where(upar_sign > 0, d4p, d4n)
    s_d1_t7 = jnp.where(jnp.sign(term7_fac) < 0, d1p, d1n)

    dissipation = disp_par * abs_par * s_d4_upar
    projection = None
    if params.numerics.disp_par_conserve is not DissipationProjection.NONE:
        projection = Projection(
            s_disp_par_tab=dissipation / spacing,
            **_projection(geometry, params, layout, sp, ky),
        )
    return StreamingTables(
        s_upar_tab=(upar * s_d1_upar + dissipation) / spacing,
        s_t7_tab=(term7_fac * s_d1_t7) / spacing,
        projection=projection,
    )


def _projection(geometry, params: GKParams, layout: SpeciesLayout, sp, ky):
    """Factors of the projection onto field sources.

    Parity in vpar diagonalizes the Gram matrix, so the charge and its moment with ``speed``
    project separately. The removed part is ``J0 F_M (density m0 + speed current m1)``.
    """
    intmu = layout.mu(jnp.asarray(geometry["intmu"], dtype=jnp.float64))
    intvp = layout.vpar(jnp.asarray(geometry["intvp"], dtype=jnp.float64))
    bn = layout.along_s(jnp.asarray(geometry["bn"], dtype=jnp.float64))
    vp = layout.vpar(jnp.asarray(geometry["vpgr"], dtype=jnp.float64))
    bessel, fmax = sp.bessel, sp.fmaxwl
    gyro_weight = 2.0 * bn * intmu * bessel
    norm = gyro_weight * intvp * bessel * fmax
    axes = layout.velocity_axes
    mode: DissipationProjection = params.numerics.disp_par_conserve
    match mode:
        case DissipationProjection.ABS_VELOCITY:
            # even |vpar|-weighted density moment from CGYRO cgyro_upwind.F90
            speed = jnp.abs(vp)
            density = None
        case DissipationProjection.CURRENT | DissipationProjection.DENSITY_CURRENT:
            speed = vp
            density = None
            if mode is DissipationProjection.DENSITY_CURRENT:
                density = 1.0 / jnp.maximum(jnp.sum(norm, axis=axes, keepdims=True), EPS)
        case DissipationProjection.NONE:
            raise ValueError("Projection factors require a conservative dissipation mode")

    current = 1.0 / jnp.maximum(jnp.sum(norm * speed**2, axis=axes, keepdims=True), EPS)
    kycut = float(params.numerics.disp_par_conserve_kycut)
    if kycut > 0.0:
        # unprojected dissipation for zonal modes
        kth = jnp.asarray(geometry.get("kthnorm", 1.0), dtype=jnp.float64)
        mask = ((ky * kth <= kycut) & (ky > 0.0)).astype(jnp.float64)
        density = None if density is None else density * mask
        current = current * mask
    nsp = fmax.shape[: len(layout.value)]
    return {
        "speed": jnp.broadcast_to(speed, nsp + speed.shape[-5:]),
        "gyro_weight": gyro_weight,
        "density": density,
        "current": current,
    }
