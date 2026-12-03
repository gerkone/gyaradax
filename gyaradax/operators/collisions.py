"""Linearized Fokker-Planck collision operator.

Full multi-species port of GKW's collision_differential_numu
(collisionop.f90:1547-2228). Uniform-in-v_perp mu grid.

Operator pieces (each independently toggleable):
- pitch-angle scattering (D_theta_theta)
- energy diffusion (D_vv)
- friction / slowing-down (F_v)

For each target species a, the operator is C_a(f) = sum_b C^{a/b}(f),
with coefficients evaluated using `vtb = v * vthrat_a / vthrat_b` and
species-pair prefactor `Γ^{a/b}`. Sum runs over all background species
(kinetic + adiabatic).

Prefactor paths:

- `freq_override=True`: Γ = Z_a²·Z_b²·coll_freq·de_b·(L_ab/L_ref)/T_a²,
  where L_ref is the i-i Coulomb log of the first species pair and
  L_ab the species-pair Coulomb log.
- `freq_override=False`: Γ = 6.5141e-5·(R_ref·n_ref/T_ref²)·de_b·Z_a²·Z_b²·L_ab/T_a²
  (full Coulomb log per species pair).

Optional Xu-style momentum / energy conservation corrections
(`cons_momentum` in collisionop.f90:2234) on top of the base operator.
"""

from typing import Dict

import jax
import jax.numpy as jnp
from jax.scipy.special import erf

from gyaradax.core.constants import EPS
from gyaradax.core.params import GKParams


def _erfp(x):
    """Derivative of erf: 2/sqrt(pi) * exp(-x^2)."""
    return 2.0 / jnp.sqrt(jnp.pi) * jnp.exp(-(x**2))


def _D_thth(v, gamma_pref, vtb_scale=1.0):
    """Pitch-angle diffusion coefficient (freq_override single-species prefactor)."""
    v_safe = jnp.maximum(v, EPS)
    vtb = jnp.maximum(v_safe * vtb_scale, EPS)
    return gamma_pref * ((2.0 - 1.0 / vtb**2) * erf(vtb) + _erfp(vtb) / vtb) / (4.0 * v_safe)


def _D_vv(v, gamma_pref, vtb_scale=1.0):
    """Energy diffusion coefficient."""
    v_safe = jnp.maximum(v, EPS)
    vtb = jnp.maximum(v_safe * vtb_scale, EPS)
    return gamma_pref * (erf(vtb) / vtb**2 - _erfp(vtb) / vtb) / (2.0 * v_safe)


def _F_v(v, gamma_pref, vtb_scale=1.0, mrat=1.0):
    """Friction coefficient. mrat = m_a / m_b (target over background)."""
    v_safe = jnp.maximum(v, EPS)
    vtb = jnp.maximum(v_safe * vtb_scale, EPS)
    return gamma_pref * mrat * (erf(vtb) - _erfp(vtb) * vtb) / v_safe**2


def _coulomb_log_pair(signz_a, signz_b, tmp_a, tmp_b, mas_a, mas_b, de_a, de_b, ne19, nref, tref):
    """Species-pair Coulomb log per GKW collision_init (lines 460-526).

    All inputs are normalized GKW quantities except `ne19` which is the
    electron density in 10^19 m^-3 (ne19 = sum_e de_e * nref).
    """
    tae = tmp_a * tref  # dim-ful temperature
    tbe = tmp_b * tref
    # e-e
    Lee = 14.9 - 0.5 * jnp.log(jnp.maximum(0.1 * ne19, EPS)) + jnp.log(jnp.maximum(tae, EPS))
    # e-i (scattered is electron, background is ion with charge Z_b)
    Lei_low = (
        17.2
        - 0.5 * jnp.log(jnp.maximum(0.1 * signz_b**2 * ne19, EPS))
        + 1.5 * jnp.log(jnp.maximum(tae, EPS))
    )
    Lei_high = 14.8 - 0.5 * jnp.log(jnp.maximum(0.1 * ne19, EPS)) + jnp.log(jnp.maximum(tae, EPS))
    Lei = jnp.where(tae < 0.01 * signz_b**2, Lei_low, Lei_high)
    # i-e (scattered is ion with charge Z_a, background is electron); NRL p.34
    Lie_low = (
        17.2
        - 0.5 * jnp.log(jnp.maximum(0.1 * signz_a**2 * ne19, EPS))
        + 1.5 * jnp.log(jnp.maximum(tbe, EPS))
    )
    Lie_high = 14.8 - 0.5 * jnp.log(jnp.maximum(0.1 * ne19, EPS)) + jnp.log(jnp.maximum(tbe, EPS))
    Lie = jnp.where(tbe < 0.01 * signz_a**2, Lie_low, Lie_high)
    # i-i (full NRL formula, collisionop.f90:514-517)
    Lii = (
        17.3
        - jnp.log(jnp.maximum(jnp.abs(signz_a * signz_b) * (mas_a + mas_b), EPS))
        + jnp.log(jnp.maximum((mas_a * tmp_b + mas_b * tmp_a) * tref, EPS))
        - 0.5 * jnp.log(jnp.maximum(0.1 * nref / tref, EPS))
        - 0.5
        * jnp.log(
            jnp.maximum(
                de_a * signz_a**2 / jnp.maximum(tmp_a, EPS)
                + de_b * signz_b**2 / jnp.maximum(tmp_b, EPS),
                EPS,
            )
        )
    )

    a_is_e = signz_a < 0
    b_is_e = signz_b < 0
    a_is_i = jnp.logical_not(a_is_e)
    b_is_i = jnp.logical_not(b_is_e)
    return jnp.where(
        a_is_e & b_is_e, Lee, jnp.where(a_is_e & b_is_i, Lei, jnp.where(a_is_i & b_is_e, Lie, Lii))
    )


def _gamma_pair(params, signz_a, mas_a, tmp_a, de_a, signz_b, mas_b, tmp_b, de_b, ne19, L_ref):
    """Γ^(a/b) species-pair prefactor.

    freq_override=True: Γ = Z_a² Z_b² coll_freq de_b (L_ab/L_ref) / T_a²
    freq_override=False: Γ = 6.5141e-5 (R_ref n_ref / T_ref²) de_b Z_a² Z_b² L_ab / T_a²
    """
    L_ab = _coulomb_log_pair(
        signz_a,
        signz_b,
        tmp_a,
        tmp_b,
        mas_a,
        mas_b,
        de_a,
        de_b,
        ne19,
        params.coll_nref,
        params.coll_tref,
    )
    z2 = signz_a**2 * signz_b**2
    tmp_a_safe = jnp.maximum(tmp_a, EPS)
    if params.coll_freq_override:
        return z2 * params.coll_freq * de_b * (L_ab / jnp.maximum(L_ref, EPS)) / tmp_a_safe**2
    c = 6.5141e-5 * params.coll_rref * params.coll_nref / params.coll_tref**2
    return c * de_b * z2 * L_ab / tmp_a_safe**2


def _gamma_pref_self(params, de, tmp, signz):
    """Scalar self-collision prefactor for single-species tests/back-compat."""
    if params.coll_freq_override:
        return params.coll_freq * de / jnp.maximum(tmp, EPS) ** 2
    L = _coulomb_log_pair(
        signz,
        signz,
        tmp,
        tmp,
        jnp.asarray(1.0),
        jnp.asarray(1.0),
        de,
        de,
        jnp.asarray(params.coll_nref, dtype=jnp.float64),
        params.coll_nref,
        params.coll_tref,
    )
    c = 6.5141e-5 * params.coll_rref * params.coll_nref / params.coll_tref**2
    return c * de * signz**4 * L / jnp.maximum(tmp, EPS) ** 2


def _coulomb_log_ii(signz, tmp, de, nref, tref):
    """Back-compat wrapper for the old ion-ion self Coulomb log.

    Unchanged interface used by tests; delegates to `_coulomb_log_pair` for
    the (a=b) ion-ion case.
    """
    return _coulomb_log_pair(
        signz,
        signz,
        tmp,
        tmp,
        jnp.asarray(1.0),
        jnp.asarray(1.0),
        de,
        de,
        jnp.asarray(nref, dtype=jnp.float64),
        nref,
        tref,
    )


def _build_stencil(
    vpgr,
    mugr,
    bn,
    dvp,
    dvperp,
    gamma_pref,
    vthrat_target,
    vtb_scale,
    mrat,
    pitch_angle,
    en_scatter,
    friction,
    mass_conserve,
):
    """Assemble the 9-point (v_par, mu) stencil for one (target, background) pair.

    Returns an array of shape (9, nv, nmu, ns).
    """
    nv = int(vpgr.shape[0])
    nmu = int(mugr.shape[0])
    ns = int(bn.shape[0])

    vp = vpgr.reshape(nv, 1, 1)
    vperp = jnp.sqrt(jnp.maximum(2.0 * mugr, 0.0)).reshape(1, nmu, 1)
    bn_b = bn.reshape(1, 1, ns)
    sqrtB = jnp.sqrt(jnp.maximum(bn_b, EPS))
    dvrp = sqrtB * dvperp
    vperp_phys = vperp * sqrtB

    def Dth(v):
        return _D_thth(v, gamma_pref, vtb_scale)

    def Dvv(v):
        return _D_vv(v, gamma_pref, vtb_scale)

    def Fv(v):
        return _F_v(v, gamma_pref, vtb_scale, mrat)

    # block A: vpar + 1/2
    vpar_A = vp + 0.5 * dvp
    v_A = jnp.sqrt(jnp.maximum(vpar_A**2 + vperp_phys**2, EPS))
    denom_A = jnp.maximum(vpar_A**2 + vperp_phys**2, EPS)
    fac_A = jnp.where(pitch_angle, vperp_phys**2 * Dth(v_A) / (denom_A * dvp**2), 0.0)
    fad_A = jnp.where(en_scatter, vpar_A**2 * Dvv(v_A) / (denom_A * dvp**2), 0.0)
    faf_A = jnp.where(friction, vpar_A * Fv(v_A) / (jnp.sqrt(denom_A) * dvp), 0.0)
    mask_top = (jnp.arange(nv).reshape(nv, 1, 1) < nv - 1) | (not mass_conserve)
    fac_A = jnp.where(mask_top, fac_A, 0.0)
    fad_A = jnp.where(mask_top, fad_A, 0.0)
    faf_A = jnp.where(mask_top, faf_A, 0.0)

    # block B: vpar - 1/2
    vpar_B = vp - 0.5 * dvp
    v_B = jnp.sqrt(jnp.maximum(vpar_B**2 + vperp_phys**2, EPS))
    denom_B = jnp.maximum(vpar_B**2 + vperp_phys**2, EPS)
    fac_B = jnp.where(pitch_angle, vperp_phys**2 * Dth(v_B) / (denom_B * dvp**2), 0.0)
    fad_B = jnp.where(en_scatter, vpar_B**2 * Dvv(v_B) / (denom_B * dvp**2), 0.0)
    faf_B = jnp.where(friction, vpar_B * Fv(v_B) / (jnp.sqrt(denom_B) * dvp), 0.0)
    mask_bot = (jnp.arange(nv).reshape(nv, 1, 1) > 0) | (not mass_conserve)
    fac_B = jnp.where(mask_bot, fac_B, 0.0)
    fad_B = jnp.where(mask_bot, fad_B, 0.0)
    faf_B = jnp.where(mask_bot, faf_B, 0.0)

    # block C: v_perp + 1/2
    vperp_C = vperp_phys + 0.5 * dvrp
    v_C = jnp.sqrt(jnp.maximum(vp**2 + vperp_C**2, EPS))
    denom_C = jnp.maximum(vp**2 + vperp_C**2, EPS)
    vzero = jnp.maximum(vperp_phys, EPS)
    fac_C = jnp.where(pitch_angle, vperp_C * vp**2 * Dth(v_C) / (denom_C * vzero * dvrp**2), 0.0)
    fad_C = jnp.where(en_scatter, vperp_C**3 * Dvv(v_C) / (denom_C * vzero * dvrp**2), 0.0)
    faf_C = jnp.where(friction, vperp_C**2 * Fv(v_C) / (jnp.sqrt(denom_C) * vzero * dvrp), 0.0)
    mask_muhi = (jnp.arange(nmu).reshape(1, nmu, 1) < nmu - 1) | (not mass_conserve)
    fac_C = jnp.where(mask_muhi, fac_C, 0.0)
    fad_C = jnp.where(mask_muhi, fad_C, 0.0)
    faf_C = jnp.where(mask_muhi, faf_C, 0.0)

    # block D: v_perp - 1/2 (natural zero flux at mu=0)
    vperp_D = vperp_phys - 0.5 * dvrp
    v_D = jnp.sqrt(jnp.maximum(vp**2 + vperp_D**2, EPS))
    denom_D = jnp.maximum(vp**2 + vperp_D**2, EPS)
    fac_D = jnp.where(pitch_angle, vperp_D * vp**2 * Dth(v_D) / (denom_D * vzero * dvrp**2), 0.0)
    fad_D = jnp.where(en_scatter, vperp_D**3 * Dvv(v_D) / (denom_D * vzero * dvrp**2), 0.0)
    faf_D = jnp.where(friction, vperp_D**2 * Fv(v_D) / (jnp.sqrt(denom_D) * vzero * dvrp), 0.0)

    # cross blocks E, F (vperp half-points; no friction)
    fac_cross_E = jnp.where(pitch_angle, -(vperp_C**2) * vp * Dth(v_C) / (vzero * denom_C), 0.0)
    fad_cross_E = jnp.where(en_scatter, vperp_C**2 * vp * Dvv(v_C) / (vzero * denom_C), 0.0)
    fac_cross_E = jnp.where(mask_muhi, fac_cross_E, 0.0)
    fad_cross_E = jnp.where(mask_muhi, fad_cross_E, 0.0)

    mask_mulo = (jnp.arange(nmu).reshape(1, nmu, 1) > 0) | (not mass_conserve)
    fac_cross_F = jnp.where(pitch_angle, -(vperp_D**2) * vp * Dth(v_D) / (vzero * denom_D), 0.0)
    fad_cross_F = jnp.where(en_scatter, vperp_D**2 * vp * Dvv(v_D) / (vzero * denom_D), 0.0)
    fac_cross_F = jnp.where(mask_mulo, fac_cross_F, 0.0)
    fad_cross_F = jnp.where(mask_mulo, fad_cross_F, 0.0)

    # cross blocks G, H (vpar half-points; no friction)
    fac_cross_G = jnp.where(pitch_angle, -vperp_phys * vpar_A * Dth(v_A) / denom_A, 0.0)
    fad_cross_G = jnp.where(en_scatter, vperp_phys * vpar_A * Dvv(v_A) / denom_A, 0.0)
    fac_cross_G = jnp.where(mask_top, fac_cross_G, 0.0)
    fad_cross_G = jnp.where(mask_top, fad_cross_G, 0.0)

    fac_cross_H = jnp.where(pitch_angle, -vperp_phys * vpar_B * Dth(v_B) / denom_B, 0.0)
    fad_cross_H = jnp.where(en_scatter, vperp_phys * vpar_B * Dvv(v_B) / denom_B, 0.0)
    fac_cross_H = jnp.where(mask_bot, fac_cross_H, 0.0)
    fad_cross_H = jnp.where(mask_bot, fad_cross_H, 0.0)

    # assemble 9-point stencil; ccdelta = 0.5 (collisionop.f90:3552)
    d = 0.5
    one_minus_d = 1.0 - d
    sum_AB = fac_A + fad_A
    sum_BB = fac_B + fad_B
    sum_CC = fac_C + fad_C
    sum_DD = fac_D + fad_D
    cross_factor = 1.0 / (4.0 * dvp * dvrp)
    sum_E = (fac_cross_E + fad_cross_E) * cross_factor
    sum_F = (fac_cross_F + fad_cross_F) * cross_factor
    sum_G = (fac_cross_G + fad_cross_G) * cross_factor
    sum_H = (fac_cross_H + fad_cross_H) * cross_factor

    c_self = -(sum_AB + sum_BB + sum_CC + sum_DD) + d * (faf_A - faf_B + faf_C - faf_D)
    c_vpar_p = sum_AB + one_minus_d * faf_A + sum_E - sum_F
    c_vpar_m = sum_BB - one_minus_d * faf_B - sum_E + sum_F
    c_mu_p = sum_CC + one_minus_d * faf_C + sum_G - sum_H
    c_mu_m = sum_DD - one_minus_d * faf_D - sum_G + sum_H
    c_pp = sum_E + sum_G
    c_mp = -sum_E - sum_H
    c_pm = -sum_F - sum_G
    c_mm = sum_F + sum_H

    # mu = 0: the ghost below mirrors onto the first point (vgridboundary, velocitygrid.f90:798)
    mu0 = jnp.arange(nmu).reshape(1, nmu, 1) == 0
    c_self = c_self + jnp.where(mu0, c_mu_m, 0.0)
    c_vpar_p = c_vpar_p + jnp.where(mu0, c_pm, 0.0)
    c_vpar_m = c_vpar_m + jnp.where(mu0, c_mm, 0.0)
    c_mu_m, c_pm, c_mm = (jnp.where(mu0, 0.0, c) for c in (c_mu_m, c_pm, c_mm))

    stencil = vthrat_target * jnp.stack(
        [c_self, c_vpar_p, c_vpar_m, c_mu_p, c_mu_m, c_pp, c_mp, c_pm, c_mm],
        axis=0,
    )
    return stencil


def _collect_species_arrays(params):
    """Return target and background species arrays as (ntgt,) and (nbg,).

    - target: species the operator applies to (kinetic species).
    - background: species acting as scatterers (all species, kinetic + adiabatic).

    If `coll_bg_signz` etc. are None, falls back to self-collision only
    (backgrounds == targets).
    """

    def _arr(x):
        return jnp.atleast_1d(jnp.asarray(x, dtype=jnp.float64))

    tgt_mas = _arr(params.mas)
    tgt_signz = _arr(params.signz)
    tgt_tmp = _arr(params.tmp)
    tgt_de = _arr(params.de)
    tgt_vthrat = _arr(params.vthrat)

    if params.coll_bg_signz is None:
        bg_mas, bg_signz, bg_tmp, bg_de, bg_vthrat = (
            tgt_mas,
            tgt_signz,
            tgt_tmp,
            tgt_de,
            tgt_vthrat,
        )
    else:
        bg_mas = _arr(params.coll_bg_mas)
        bg_signz = _arr(params.coll_bg_signz)
        bg_tmp = _arr(params.coll_bg_tmp)
        bg_de = _arr(params.coll_bg_de)
        bg_vthrat = _arr(params.coll_bg_vthrat)

    # electron density (ne19 = sum_e de_b * nref), for Coulomb log
    ne19 = jnp.sum(jnp.where(bg_signz < 0, bg_de, 0.0)) * params.coll_nref
    ne19 = jnp.maximum(ne19, EPS)
    return (
        tgt_mas,
        tgt_signz,
        tgt_tmp,
        tgt_de,
        tgt_vthrat,
        bg_mas,
        bg_signz,
        bg_tmp,
        bg_de,
        bg_vthrat,
        ne19,
    )


def _reference_log(params, bg_mas, bg_signz, bg_tmp, bg_de, ne19):
    """Coulomb log of the first ion-ion pair, the freq_override reference (GKW iigamma).

    Falls back to the first species when all species are electrons.
    """
    idx = jnp.argmax(bg_signz > 0)
    iref = jnp.where(jnp.any(bg_signz > 0), idx, 0)
    L_ref = _coulomb_log_pair(
        bg_signz[iref],
        bg_signz[iref],
        bg_tmp[iref],
        bg_tmp[iref],
        bg_mas[iref],
        bg_mas[iref],
        bg_de[iref],
        bg_de[iref],
        ne19,
        params.coll_nref,
        params.coll_tref,
    )
    return jnp.maximum(L_ref, EPS)


def collision_frequencies(params: GKParams):
    """Coulomb logarithms and collision prefactors of every species pair.

    The same numbers as GKW's ``CoulombLog`` and ``CollFreqs`` outputs
    (``collision_init``); the first index is the scattered species, the second the
    scattering one.

    Args:
        params: Run parameters (species, collision backgrounds and references).

    Returns:
        ``(L, Gamma)``, each (n_target, n_background).
    """
    (
        tgt_mas,
        tgt_signz,
        tgt_tmp,
        tgt_de,
        _,
        bg_mas,
        bg_signz,
        bg_tmp,
        bg_de,
        _,
        ne19,
    ) = _collect_species_arrays(params)
    L_ref = _reference_log(params, bg_mas, bg_signz, bg_tmp, bg_de, ne19)

    def pair(mas_a, signz_a, tmp_a, de_a, mas_b, signz_b, tmp_b, de_b):
        L = _coulomb_log_pair(
            signz_a,
            signz_b,
            tmp_a,
            tmp_b,
            mas_a,
            mas_b,
            de_a,
            de_b,
            ne19,
            params.coll_nref,
            params.coll_tref,
        )
        g = _gamma_pair(
            params, signz_a, mas_a, tmp_a, de_a, signz_b, mas_b, tmp_b, de_b, ne19, L_ref
        )
        return L, g

    over_bg = jax.vmap(pair, in_axes=(None,) * 4 + (0,) * 4)
    over_tgt = jax.vmap(over_bg, in_axes=(0,) * 4 + (None,) * 4)
    return over_tgt(tgt_mas, tgt_signz, tgt_tmp, tgt_de, bg_mas, bg_signz, bg_tmp, bg_de)


def precompute_collisions(geometry: Dict, params: GKParams) -> Dict[str, jnp.ndarray]:
    """The 9-point collision stencil in (vpar, mu) and the conservation weights.

    Each target species sums the operator of every background species (kinetic
    and adiabatic), with the pair's ``Gamma^(a/b)``, ``vtb = v vthrat_a / vthrat_b``
    and mass ratio for friction.

    Args:
        geometry: Geometry dict.
        params: Run parameters.

    Returns:
        Dict with ``coll_stencil``, (9, nv, nmu, ns) for a single ion species and
        (nsp, 9, nv, nmu, ns) otherwise. With momentum or energy conservation also the
        conservation weights and, with more than one background, ``coll_self_stencil``.
        Empty when collisions are off.
    """
    if not params.collisions:
        return {}

    vpgr = jnp.asarray(geometry["vpgr"], dtype=jnp.float64)
    mugr = jnp.asarray(geometry["mugr"], dtype=jnp.float64)
    bn = jnp.asarray(geometry["bn"], dtype=jnp.float64)
    dvp = float(geometry["dvp"])
    vperp_grid = jnp.sqrt(jnp.maximum(2.0 * mugr, 0.0))
    dvperp = vperp_grid[0] * 2.0

    flags = (
        params.coll_pitch_angle,
        params.coll_en_scatter,
        params.coll_friction,
        params.coll_mass_conserve,
    )

    (
        tgt_mas,
        tgt_signz,
        tgt_tmp,
        tgt_de,
        tgt_vthrat,
        bg_mas,
        bg_signz,
        bg_tmp,
        bg_de,
        bg_vthrat,
        ne19,
    ) = _collect_species_arrays(params)

    L_ref = _reference_log(params, bg_mas, bg_signz, bg_tmp, bg_de, ne19)

    def pair_stencil(mas_a, signz_a, tmp_a, de_a, vthrat_a, mas_b, signz_b, tmp_b, de_b, vthrat_b):
        gp = _gamma_pair(
            params, signz_a, mas_a, tmp_a, de_a, signz_b, mas_b, tmp_b, de_b, ne19, L_ref
        )
        vtb_scale = vthrat_a / jnp.maximum(vthrat_b, EPS)
        mrat = mas_a / jnp.maximum(mas_b, EPS)
        return _build_stencil(vpgr, mugr, bn, dvp, dvperp, gp, vthrat_a, vtb_scale, mrat, *flags)

    def stencil_for_target(*a):
        per_bg = jax.vmap(lambda *b: pair_stencil(*a, *b))
        return jnp.sum(per_bg(bg_mas, bg_signz, bg_tmp, bg_de, bg_vthrat), axis=0)

    def self_stencil(*a):
        return pair_stencil(*a, *a)

    tgt = (tgt_mas, tgt_signz, tgt_tmp, tgt_de, tgt_vthrat)
    single = params.adiabatic_electrons and tgt_signz.shape[0] == 1

    def per_target(fn):
        return fn(*(x[0] for x in tgt)) if single else jax.vmap(fn)(*tgt)

    out = {"coll_stencil": per_target(stencil_for_target)}
    if params.coll_mom_conservation or params.coll_ene_conservation:
        out.update(_precompute_conservation(geometry, params, vpgr, mugr, bn))
        # moments of the self-collision part only (GKW selfcollcon, collisionop.f90:2931)
        if bg_signz.shape[0] > 1:
            out["coll_self_stencil"] = per_target(self_stencil)
    return out


def _precompute_conservation(geometry, params, vpgr, mugr, bn):
    """Precompute Xu-style momentum/energy conservation weights.

    Returns a dict with keys:
      coll_mom_factor: (nv, nmu, ns): coefficient of Δp in the correction
      coll_ene_factor: (nv, nmu, ns): coefficient of ΔE in the correction
      coll_vpar_weight: (nv, nmu, ns): weight to compute Δp = ∫v_par C(f) d³v
      coll_vsq_weight: (nv, nmu, ns): weight to compute ΔE = ∫v² C(f) d³v

    Kinetic case adds a leading (nsp,) axis to every array.
    """
    intvp = jnp.asarray(geometry["intvp"], dtype=jnp.float64)
    intmu = jnp.asarray(geometry["intmu"], dtype=jnp.float64)
    nv = int(vpgr.shape[0])
    nmu = int(mugr.shape[0])
    ns = int(bn.shape[0])

    vp = vpgr.reshape(nv, 1, 1)
    mu = mugr.reshape(1, nmu, 1)
    bn_b = bn.reshape(1, 1, ns)
    intvp_b = intvp.reshape(nv, 1, 1)
    intmu_b = intmu.reshape(1, nmu, 1)
    vsq = vp**2 + 2.0 * mu * bn_b
    d3v = intvp_b * intmu_b * bn_b

    def _for_species(tmp_val, de_val):
        # velocities are in units of the species' own thermal speed
        fmax = de_val * jnp.exp(-vsq) / jnp.sqrt(jnp.pi) ** 3
        part = jnp.sum(fmax * d3v, axis=(0, 1))
        ene = jnp.sum(vsq * fmax * d3v, axis=(0, 1))
        A = ene / jnp.maximum(part, EPS)
        P = jnp.sum(vp**2 * fmax * d3v, axis=(0, 1))
        E = jnp.sum(vsq * (vsq - A.reshape(1, 1, ns)) * fmax * d3v, axis=(0, 1))
        mom_factor = vp * fmax / jnp.maximum(P, EPS).reshape(1, 1, ns)
        ene_factor = (vsq - A.reshape(1, 1, ns)) * fmax / jnp.maximum(E, EPS).reshape(1, 1, ns)
        vpar_w = vp * d3v
        vsq_w = vsq * d3v
        mom_on = jnp.where(params.coll_mom_conservation, 1.0, 0.0)
        ene_on = jnp.where(params.coll_ene_conservation, 1.0, 0.0)
        return mom_on * mom_factor, ene_on * ene_factor, vpar_w, vsq_w

    if params.adiabatic_electrons:
        tmp_val = jnp.asarray(params.tmp, dtype=jnp.float64)
        de_val = jnp.asarray(params.de, dtype=jnp.float64)
        mf, ef, vpw, vsw = _for_species(tmp_val, de_val)
        return {
            "coll_mom_factor": mf,
            "coll_ene_factor": ef,
            "coll_vpar_weight": vpw,
            "coll_vsq_weight": vsw,
        }
    else:
        tmp_arr = jnp.atleast_1d(jnp.asarray(params.tmp, dtype=jnp.float64))
        de_arr = jnp.atleast_1d(jnp.asarray(params.de, dtype=jnp.float64))
        mf, ef, vpw, vsw = jax.vmap(_for_species)(tmp_arr, de_arr)
        return {
            "coll_mom_factor": mf,
            "coll_ene_factor": ef,
            "coll_vpar_weight": vpw,
            "coll_vsq_weight": vsw,
        }


def conservation_correction(coll_rhs, mom_factor, ene_factor, vpar_w, vsq_w, reduce=None):
    """Xu momentum and energy conservation correction of the collision RHS.

    Args:
        coll_rhs: Collision RHS, (nv, nmu, ns, nkx, nky).
        mom_factor: Coefficient of the momentum change, (nv, nmu, ns).
        ene_factor: Coefficient of the energy change, (nv, nmu, ns).
        vpar_w: Weight of the momentum moment, (nv, nmu, ns).
        vsq_w: Weight of the energy moment, (nv, nmu, ns).
        reduce: Completes the moments of a sharded block (a ``psum``), or None.

    Returns:
        The additive correction, same shape as ``coll_rhs``.
    """
    dp = jnp.sum(vpar_w[:, :, :, None, None] * coll_rhs, axis=(0, 1))
    de = jnp.sum(vsq_w[:, :, :, None, None] * coll_rhs, axis=(0, 1))
    if reduce is not None:
        dp, de = reduce(dp), reduce(de)
    return -(
        dp[None, None, :, :, :] * mom_factor[:, :, :, None, None]
        + de[None, None, :, :, :] * ene_factor[:, :, :, None, None]
    )


_SHIFTS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))
CONSERVATION_KEYS = ("coll_mom_factor", "coll_ene_factor", "coll_vpar_weight", "coll_vsq_weight")
STENCIL_KEYS = ("coll_stencil", "coll_self_stencil")


def collisions_on(params, pre) -> bool:
    return bool(params.collisions) and "coll_stencil" in pre


def conservation_term(base: jnp.ndarray, weights, params, mesh=None) -> jnp.ndarray:
    """:func:`conservation_correction` of a 5D or 6D collision RHS, sharded or not.

    With ``sharding.reduce: ordered`` on a mesh that splits vpar or mu, the
    moments are added with :func:`gyaradax.sharding.mesh_sum`; otherwise the
    arrays are handled whole.

    Args:
        base: Collision RHS the correction is taken from, 5D or 6D.
        weights: The ``CONSERVATION_KEYS`` arrays.
        params: Run parameters.
        mesh: Device mesh, or None.

    Returns:
        The correction, same shape as ``base``.
    """
    from gyaradax import sharding

    def whole(b, *w):
        return jax.vmap(conservation_correction)(b, *w) if b.ndim == 6 else conservation_correction(b, *w)

    if not sharding.splits_velocity(mesh) or sharding.reduce_mode(params) != "ordered":
        return whole(base, *weights)
    from jax.sharding import PartitionSpec

    lead = ("sp",) if base.ndim == 6 else ()
    vel = lead + ("vp", "mu")

    def local(b, *w):
        def block(b, *w):
            return conservation_correction(
                b, *w, reduce=lambda x: sharding.mesh_sum(x, ("vp", "mu"), "ordered")
            )

        return jax.vmap(block)(b, *w) if b.ndim == 6 else block(b, *w)

    args = (base,) + tuple(weights)
    return sharding.velocity_map(local, mesh, args, (vel,) * len(args), PartitionSpec(*vel))


def collision_term(df: jnp.ndarray, params, pre, mesh=None) -> jnp.ndarray:
    """Collision RHS of a 5D or 6D distribution, conservation correction included.

    Args:
        df: Distribution, 5D or 6D (species first).
        params: Run parameters.
        pre: Precomputed coefficients with the collision stencil.
        mesh: Device mesh; with vpar or mu split, the stencil runs on each block.

    Returns:
        The collision RHS, same shape as ``df``.
    """
    from gyaradax import sharding

    conserve = (
        params.coll_mom_conservation or params.coll_ene_conservation
    ) and "coll_mom_factor" in pre
    weights = tuple(pre[k] for k in CONSERVATION_KEYS) if conserve else ()
    self_part = conserve and "coll_self_stencil" in pre
    stencils = (pre["coll_stencil"],) + ((pre["coll_self_stencil"],) if self_part else ())
    args = (df,) + stencils + weights

    def one(f, stencil, *rest, halo=None, reduce=None):
        term = collision_rhs(f, stencil, halo)
        if conserve:
            base = collision_rhs(f, rest[0], halo) if self_part else term
            w = rest[1:] if self_part else rest
            term = term + conservation_correction(base, *w, reduce=reduce)
        return term

    if not sharding.splits_velocity(mesh):
        return one(*args) if df.ndim == 5 else jax.vmap(one)(*args)
    mode = sharding.reduce_mode(params)

    from jax.sharding import PartitionSpec

    lead = ("sp",) if df.ndim == 6 else ()
    vel = lead + ("vp", "mu")
    axes = (vel,) + (lead + (None, "vp", "mu"),) * len(stencils) + (vel,) * len(weights)

    def halo(f):
        # one plane per side in vpar then mu; the second exchange carries the corners
        for axis, name in ((0, "vp"), (1, "mu")):
            if mesh.shape[name] > 1:
                f = sharding.halo(f, axis, name, mesh.shape[name], width=1)
            else:
                f = jnp.pad(f, [(1, 1) if a == axis else (0, 0) for a in range(f.ndim)])
        return f

    def local(*xs):
        def block(f, stencil, *rest):
            return one(f, stencil, *rest, halo=halo, reduce=lambda x: sharding.mesh_sum(x, ("vp", "mu"), mode))

        return jax.vmap(block)(*xs) if df.ndim == 6 else block(*xs)

    return sharding.velocity_map(local, mesh, args, axes, PartitionSpec(*vel))


def collision_rhs(df: jnp.ndarray, stencil: jnp.ndarray, halo=None) -> jnp.ndarray:
    """Apply the 9-point collision stencil to a 5D distribution.

    Neighbours outside the grid contribute zero.

    Args:
        df: Distribution, (nv, nmu, ns, nkx, nky).
        stencil: Collision stencil, (9, nv, nmu, ns).
        halo: Inside ``shard_map``, extends the local block by one plane per side in
            vpar and mu instead of the zero padding.

    Returns:
        The collision RHS, same shape as ``df``.
    """
    if halo is None and jnp.iscomplexobj(df):
        # real and imaginary parts apart run faster than one complex pass (same values)
        return jax.lax.complex(collision_rhs(df.real, stencil), collision_rhs(df.imag, stencil))
    nv, nmu = df.shape[0], df.shape[1]
    out = jnp.zeros_like(df)
    if halo is not None:
        ext = halo(df)
        for k, (di, dj) in enumerate(_SHIFTS):
            shifted = ext[1 + di : 1 + di + nv, 1 + dj : 1 + dj + nmu]
            out = out + stencil[k][:, :, :, None, None] * shifted
        return out
    iv = jnp.arange(nv)
    imu = jnp.arange(nmu)
    for k, (di, dj) in enumerate(_SHIFTS):
        v_idx = jnp.clip(iv + di, 0, nv - 1)
        mu_idx = jnp.clip(imu + dj, 0, nmu - 1)
        v_valid = (iv + di >= 0) & (iv + di < nv)
        mu_valid = (imu + dj >= 0) & (imu + dj < nmu)
        valid = v_valid[:, None] & mu_valid[None, :]
        shifted = jnp.take(df, v_idx, axis=0)
        shifted = jnp.take(shifted, mu_idx, axis=1)
        shifted = jnp.where(valid[:, :, None, None, None], shifted, 0.0)
        out = out + stencil[k][:, :, :, None, None] * shifted
    return out
