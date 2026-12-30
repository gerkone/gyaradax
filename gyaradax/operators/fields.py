"""Field solves from velocity moments and the electromagnetic variable transform."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp

from gyaradax.operators.collisions import conserved_moments
from gyaradax.operators.poisson import even_moment, parallel_moment, phi_from_moment
from gyaradax.operators.sbp_origin import origin_bpar
from gyaradax.operators.sbp_parallel import sbp_moments


def g_to_f(dg, apar, params, pre):
    """Physical distribution f from the mixed variable g (GKW ``g2f_correct``).

    ``f = g - (2Z/T) v_R vpar J0 A_par F_M``, stored as ``g + g2f_factor A_par``.
    Without ``nlapar`` the input is returned unchanged.

    Args:
        dg: Mixed variable g, 5D or 6D.
        apar: A_par, (ns, nkx, nky).
        params: Run parameters.
        pre: Precomputed coefficients with ``g2f_factor``.

    Returns:
        f, same shape as ``dg``.
    """
    if not params.physics.nlapar:
        return dg
    return dg + pre.fields.g2f_factor * apar


def stage_moments(df, pre):
    """Contract the distribution over vpar with every weight a stage needs.

    Args:
        df: Distribution, 5D or 6D.
        pre: Precomputed coefficients.

    Returns:
        ``(charge, adjoint, damping, conserved)``: the charge, the SBP adjoint moment, the
        speed-weighted charge or unaveraged projected current, and the rates of conserving
        collisions. Moments that the closure does not use are None.
    """
    if pre.sbp is not None:
        return sbp_moments(df, pre)
    projection = pre.native.streaming.projection
    speed_q = None
    if projection is not None:
        speed_q = parallel_moment(df, pre.fields.field_vp * projection.speed)
    return even_moment(df, pre), None, speed_q, conserved_moments(df, pre.collisions)


def skin_moments(moments, apar, pre):
    """Moments of physical f = g + K A_parallel from those of the evolved g."""
    if pre.sbp is not None:
        sbp = pre.sbp
        skin = (sbp.skin_q, sbp.skin_t, sbp.skin_damping, sbp.skin_conserved)
    else:
        skin = pre.native.skin
    return tuple(None if m is None else m + k * apar for m, k in zip(moments, skin, strict=True))


def stage_carry(dg, params, pre):
    """Contract the evolved g once: its moments and, with A_parallel, the Ampère current."""
    moments = stage_moments(dg, pre)
    current = None
    if params.physics.nlapar and pre.sbp is not None and pre.sbp.projected is not None:
        current = jnp.sum(moments[2] * pre.fields.apar_gyro_weight, axis=(0, 1, 2))
    elif params.physics.nlapar:
        g = dg[None] if dg.ndim == 5 else dg
        weight = pre.fields.apar_v_weight * pre.fields.apar_gyro_weight
        current = parallel_moment(g, weight, axis=(0, 1, 2))[0, 0, 0]
    return moments, current


def projected_carry(dg, params, pre, carry):
    """Refresh only the Fourier plane changed by the kinetic projection at the SBP origin."""
    sbp = pre.sbp
    origin = sbp.origin
    ix, iy = origin.ix, origin.iy

    def plane(x):
        return x[..., ix, iy, None, None]

    local = replace(sbp, minus=plane(sbp.minus), plus=plane(sbp.plus))
    fields = pre.fields
    if params.physics.nlapar:
        fields = replace(fields, apar_gyro_weight=plane(fields.apar_gyro_weight))
    coeff = replace(pre, sbp=local, fields=fields)
    updated = stage_carry(plane(dg), params, coeff)

    def update_plane(x, value):
        value = jnp.where(origin.present, value[..., 0, 0], x[..., ix, iy])
        return x.at[..., ix, iy].set(value)

    return jax.tree.map(update_plane, carry, updated)


def stage_fields(dg, params, pre, carry=None):
    """Solve the stage fields from contractions of the evolved g.

    Ampère divides the current of g by the existing diagonal. With
    f = g + K A_parallel and A_parallel constant in velocity, every
    contraction of f is M(g) + M(K) A_parallel, with M(K) precomputed.

    Args:
        dg: Evolved distribution g, 5D or 6D.
        params: Run parameters.
        pre: Precomputed coefficients.
        carry: ``stage_carry(dg, params, pre)`` when already formed.

    Returns:
        ``(moments, (phi, apar, bpar))`` with the moments of physical f. The
        electromagnetic fields are None when they are off.
    """
    moments, current = stage_carry(dg, params, pre) if carry is None else carry
    apar = None
    if params.physics.nlapar:
        apar = current / pre.fields.apar_diag
        moments = skin_moments(moments, apar, pre)
    q = moments[0]
    # The constrained origin has zero A_parallel, so g equals f there.
    phi = phi_from_moment(q, dg, params, pre)
    bpar = None
    if params.physics.nlbpar:
        bpar = -jnp.sum(pre.fields.bpar_mu_weight * q, axis=(0, 1, 2)) / pre.fields.phi_diag
        origin = pre.origin
        if origin is not None:
            # The cut-cell weights vary along v_parallel and cannot contract with q.
            ix, iy = origin.ix, origin.iy
            value = origin_bpar(dg[..., ix, iy] / origin.fm, origin)
            bpar = bpar.at[:, ix, iy].set(jnp.where(origin.present, value, bpar[:, ix, iy]))
    return moments, (phi, apar, bpar)


def _compute_fields(dg, geometry, params, pre):
    """Compute all field variables (phi, apar, bpar) from evolved mixed ``dg``."""
    return stage_fields(dg, params, pre)[1]
