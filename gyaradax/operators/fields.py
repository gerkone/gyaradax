"""Field wrapper solves and electromagnetic variable transforms."""

from __future__ import annotations

from dataclasses import replace
import jax
import jax.numpy as jnp

from gyaradax.core.jax_config import enable_x64

from gyaradax.operators.poisson import (
    calculate_phi,
    calculate_phi_adiabatic,
    phi_from_moment,
)
from gyaradax.operators.sbp_origin import origin_bpar
from gyaradax.operators.sbp_parallel import sbp_moments, skin_moments


enable_x64()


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
    g2f = pre.fields.g2f_factor
    if dg.ndim == 5:
        apar_b = apar[jnp.newaxis, jnp.newaxis, :, :, :]
    else:
        apar_b = apar[jnp.newaxis, jnp.newaxis, jnp.newaxis, :, :, :]
    return dg + g2f * apar_b


def f_to_g(df, apar, params, pre):
    """Mixed variable g from the physical distribution f, the inverse of :func:`g_to_f`.

    Args:
        df: Distribution f, 5D or 6D.
        apar: A_par, (ns, nkx, nky).
        params: Run parameters.
        pre: Precomputed coefficients with ``g2f_factor``.

    Returns:
        g, same shape as ``df``.
    """
    if not params.physics.nlapar:
        return df
    g2f = pre.fields.g2f_factor
    if df.ndim == 5:
        apar_b = apar[jnp.newaxis, jnp.newaxis, :, :, :]
    else:
        apar_b = apar[jnp.newaxis, jnp.newaxis, jnp.newaxis, :, :, :]
    return df - g2f * apar_b


def _compute_phi(df, geometry, params, pre):
    """Compute phi via the appropriate solver.

    The argument is the distribution supplied to the quasineutrality solve.  In
    the current A_parallel-only Maxwellian cases, using mixed ``g`` or physical
    ``f = g_to_f(g, A_parallel)`` gives the same phi to roundoff: the g2f
    correction is odd in v_parallel while the phi weights are even.  B_parallel
    uses a separate coupled solve and is not covered by that A-only cancellation.
    """
    if params.physics.adiabatic_electrons and pre.fields.phi_weight is not None and pre.fields.phi_corr_weight is not None:
        return calculate_phi_adiabatic(
            df,
            phi_weight=pre.fields.phi_weight,
            phi_corr_weight=pre.fields.phi_corr_weight,
            tmp=pre.fields.phi_tmp,
            de=pre.fields.phi_de,
            tmp_e=pre.fields.phi_tmp_e,
            de_e=pre.fields.phi_de_e,
            signz=pre.fields.phi_signz,
            gamma=pre.fields.phi_gamma,
            ints=pre.fields.phi_ints,
            has_zonal=pre.fields.phi_has_zonal,
            ixzero=pre.fields.phi_ixzero,
            iyzero=pre.fields.phi_iyzero,
        )
    else:
        return calculate_phi(geometry, df, params=params, pre=pre)


def sbp_carry(dg, params, pre):
    """Contract the evolved g once: SBP moments and, with A_parallel, the Ampère current."""
    current = None
    if params.physics.nlapar:
        g = dg[None] if dg.ndim == 5 else dg
        current = jnp.einsum("avmjkl,avmjkl->jkl", pre.fields.apar_weight, g)
    return sbp_moments(dg, pre), current


def sbp_projected_carry(dg, params, pre, carry):
    """Refresh only the Fourier plane changed by the kinetic projection."""
    sbp = pre.sbp
    origin = sbp.origin
    ix, iy = origin.ix, origin.iy

    def plane(x):
        return x[..., ix, iy, None, None]

    local = replace(sbp, minus=plane(sbp.minus), plus=plane(sbp.plus))
    fields = pre.fields
    if params.physics.nlapar:
        fields = replace(fields, apar_weight=plane(fields.apar_weight))
    coeff = replace(pre, sbp=local, fields=fields)
    updated = sbp_carry(plane(dg), params, coeff)

    def update_plane(x, value):
        value = jnp.where(origin.present, value[..., 0, 0], x[..., ix, iy])
        return x.at[..., ix, iy].set(value)

    return jax.tree.map(update_plane, carry, updated)


def sbp_stage_fields(dg, params, pre, carry=None):
    """Solve the stage fields from contractions of the evolved g.

    Ampère divides the current of g by the existing diagonal. With
    f = g + K A_parallel and A_parallel constant in velocity, every SBP
    contraction of f is M(g) + M(K) A_parallel, with M(K) precomputed.

    Args:
        dg: Evolved distribution g, 5D or 6D.
        params: Run parameters.
        pre: Precomputed coefficients with ``sbp``.
        carry: ``sbp_carry(dg, params, pre)`` when already formed.

    Returns:
        ``(moments, (phi, apar, bpar))`` with the moments of physical f.
    """
    moments, current = sbp_carry(dg, params, pre) if carry is None else carry
    apar = None
    if params.physics.nlapar:
        apar = current / pre.fields.apar_diag
        moments = skin_moments(moments, apar, pre.sbp)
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
    """Compute all field variables (phi, apar, bpar) from evolved mixed ``dg``.

    When nlapar=True, Ampere's law is solved directly from mixed ``g``/``dg``;
    the g2f contribution belongs in the Ampere diagonal, not in the source.
    The code then forms physical ``f`` for the phi/RHS path.  GKW's field
    routine solves the coupled phi/B_parallel system from mixed ``g``.  For the
    currently supported kinetic Maxwellian cases on symmetric v_parallel grids,
    this ``f`` path is equivalent to the GKW ordering for phi/B_parallel: the
    g2f correction is odd in v_parallel while the phi and B_parallel weights
    are even, so its contribution cancels to roundoff.  This parity argument is
    not guaranteed for asymmetric grids or future non-Maxwellian/species models.
    """
    if pre.fields.field_vp is not None:
        return sbp_stage_fields(dg, params, pre)[1]
    if not params.physics.nlapar and not params.physics.nlbpar:
        phi = _compute_phi(dg, geometry, params, pre)
        return phi, None, None

    # adiabatic + nlapar (GKW em_adiabat_apar): promote 5D dg to 6D so the
    # (nsp-indexed) apar/bpar einsums work uniformly, restore to 5D for phi.
    # Kinetic Bpar-only enters here with apar=None and df_6d == dg_6d: there is
    # no mixed-variable A_parallel correction when nlapar=False.
    adiabatic_5d = dg.ndim == 5
    dg_6d = dg[jnp.newaxis] if adiabatic_5d else dg

    apar = None
    if params.physics.nlapar:
        apar_weight = pre.fields.apar_weight
        apar_diag = pre.fields.apar_diag
        apar_num = jnp.einsum("avmjkl,avmjkl->jkl", apar_weight, dg_6d)
        apar = apar_num / apar_diag
        df_6d = g_to_f(dg_6d, apar, params, pre)
    else:
        df_6d = dg_6d

    df = df_6d[0] if adiabatic_5d else df_6d
    phi = _compute_phi(df, geometry, params, pre)

    bpar = None
    if params.physics.nlbpar and pre.fields.bpar_weight is not None:
        bpar_num = jnp.einsum("avmjkl,avmjkl->jkl", pre.fields.bpar_weight, df_6d)
        bpar = -bpar_num / pre.fields.phi_diag
    return phi, apar, bpar
