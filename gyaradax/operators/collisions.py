"""Linearized Fokker-Planck collision operator.

Multi-species test-particle coefficients on a uniform-in-v_perp mu grid.
The angular and radial fluxes share a nine-point velocity stencil.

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
from gyaradax.core.state import CollisionCoefficients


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


def _x_coth_x(x):
    """Continuous at zero, including faces on a coordinate axis."""
    nonzero = jnp.where(x == 0, 1.0, x)
    return jnp.where(x == 0, 1.0, nonzero / jnp.tanh(nonzero))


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
        params.physics.coll_nref,
        params.physics.coll_tref,
    )
    z2 = signz_a**2 * signz_b**2
    tmp_a_safe = jnp.maximum(tmp_a, EPS)
    if params.physics.coll_freq_override:
        return z2 * params.physics.coll_freq * de_b * (L_ab / jnp.maximum(L_ref, EPS)) / tmp_a_safe**2
    c = 6.5141e-5 * params.physics.coll_rref * params.physics.coll_nref / params.physics.coll_tref**2
    return c * de_b * z2 * L_ab / tmp_a_safe**2


def _pitch_stencil(z, r, dz, dr, gamma_pref, vtb_scale, mass_conserve):
    """Integrate the squared angular derivative of bilinear h = f / F_M.

    Freeze r d/dz - z d/dr and the Maxwellian-weighted diffusion at the
    corner. The cell average of the square is the squared centre derivative
    plus the variance of the two linear terms in the mixed difference.
    """
    nv, nmu = z.shape[0], r.shape[1]
    # Include exterior corners for zero extension. At the axis the cylindrical
    # measure vanishes, and closed outer boundaries omit the exterior flux.
    x = jnp.concatenate((z[:1] - dz, z)) + dz / 2
    y = jnp.arange(nmu + 1)[None, :, None] * dr
    speed2 = x**2 + y**2
    safe = jnp.where(y == 0, 1.0, speed2)
    weight = y * _D_thth(jnp.sqrt(safe), gamma_pref, vtb_scale) / safe
    if mass_conserve:
        weight = weight.at[[0, -1], :, :].set(0).at[:, -1, :].set(0)

    gz, gr = y / dz, -x / dr
    variance = (gz**2 + gr**2) / 12
    corners = {}
    for i in (0, 1):
        for j in (0, 1):
            si, sj = 2 * i - 1, 2 * j - 1
            # F_M(corner) / F_M(input cell) in target thermal units.
            # Form the local ratio directly, even in the Maxwellian tail.
            delta = si * x * dz + sj * y * dr + (dz**2 + dr**2) / 4
            corners[i, j] = ((si * gz + sj * gr) / 2, si * sj, weight * jnp.exp(delta))

    entries = dict.fromkeys(_SHIFTS, 0)
    for (i, j), (g, q, _) in corners.items():
        cell = (slice(1 - i, nv + 1 - i), slice(1 - j, nmu + 1 - j))
        for (k, l), (other_g, other_q, scale) in corners.items():
            gram = g * other_g + variance * (q * other_q)
            entries[k - i, l - j] -= (gram * scale)[cell]
    return jnp.stack([entries[offset] for offset in _SHIFTS]) / r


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
    z = vpgr[:, None, None]
    sqrt_b = jnp.sqrt(bn[None, None, :])
    r = jnp.sqrt(2 * mugr[None, :, None]) * sqrt_b
    dz, dr = dvp, sqrt_b * dvperp
    stencil = jnp.zeros((9, len(vpgr), len(mugr), len(bn)), dtype=z.dtype)
    if pitch_angle:
        stencil = _pitch_stencil(z, r, dz, dr, gamma_pref, vtb_scale, mass_conserve)
    if en_scatter or friction:
        alpha = mrat * vtb_scale**2 if friction else 0.0
        stencil += _radial_stencil(
            z, r, dz, dr, gamma_pref, vtb_scale, alpha, en_scatter, mass_conserve
        )
    return vthrat_target * stencil


def _radial_stencil(z, r, dz, dr, gamma_pref, vtb_scale, alpha, en_scatter, mass_conserve):
    """Energy diffusion and drag in conservative face form."""
    nv, nmu = z.shape[0], r.shape[1]
    # F_v = 2 * alpha * speed * D_vv. Project the fitted Cartesian
    # differences of grad f + 2 alpha v f onto the radial direction.
    def gradient(position, step, index, size):
        # Coefficients at the upper face of index. The adjacent values of
        # exp(-alpha * speed²) have ratio exp(-2u).
        u = alpha * position * step
        diffusion = _x_coth_x(u) if en_scatter else 0.0
        active = ((index >= 0) & (index < size - 1)) if mass_conserve else True
        return (u - diffusion) * active / step, (u + diffusion) * active / step

    def centered(position, step, index, size):
        lo, mid_lo = gradient(position - step / 2, step, index - 1, size)
        mid_hi, hi = gradient(position + step / 2, step, index, size)
        return (lo, mid_lo + mid_hi, hi)

    iz = jnp.arange(nv)[:, None, None]
    ir = jnp.arange(nmu)[None, :, None]
    gz = centered(z, dz, iz, nv)
    gr = centered(r, dr, ir, nmu)
    # The reflected ghost on the axis makes the lower radial difference zero,
    # even with zero extension at the outer edges.
    if not mass_conserve:
        gr = (jnp.where(ir == 0, 0.0, gr[0]), gr[1] + jnp.where(ir == 0, gr[0], 0.0), gr[2])
    entries = dict.fromkeys(_SHIFTS, 0)
    for side in (-1, 1):
        offset = min(side, 0)
        x, y = z + side * dz / 2, r + side * dr / 2
        z2, r2 = x**2 + r**2, jnp.where(y == 0, 1.0, z**2 + y**2)
        z_flux = side * x * _D_vv(jnp.sqrt(z2), gamma_pref, vtb_scale) / (dz * z2)
        r_flux = side * y**2 * _D_vv(jnp.sqrt(r2), gamma_pref, vtb_scale) / (dr * r * r2)
        if mass_conserve:
            z_flux = jnp.where((iz + side >= 0) & (iz + side < nv), z_flux, 0.0)
            r_flux = jnp.where((ir + side >= 0) & (ir + side < nmu), r_flux, 0.0)
        normal_z = gradient(x, dz, iz + offset, nv)
        normal_r = gradient(y, dr, ir + offset, nmu)
        for k in (0, 1):
            shift = offset + k
            entries[shift, 0] += z_flux * x * normal_z[k]
            entries[0, shift] += r_flux * y * normal_r[k]
            # Transverse gradient averaged over the two cells sharing the face.
            for t in (-1, 0, 1):
                entries[shift, t] += z_flux * r * gr[t + 1] / 4
                entries[t, shift] += r_flux * z * gz[t + 1] / 4

    return jnp.stack([entries[offset] for offset in _SHIFTS])


def _collect_species_arrays(params):
    """Return target and background species arrays as (ntgt,) and (nbg,).

    - target: species the operator applies to (kinetic species).
    - background: species acting as scatterers (all species, kinetic + adiabatic).

    If `coll_bg_signz` etc. are None, falls back to self-collision only
    (backgrounds == targets).
    """

    def _arr(x):
        return jnp.atleast_1d(jnp.asarray(x, dtype=jnp.float64))

    tgt_mas = _arr(params.physics.mas)
    tgt_signz = _arr(params.physics.signz)
    tgt_tmp = _arr(params.physics.tmp)
    tgt_de = _arr(params.physics.de)
    tgt_vthrat = _arr(params.physics.vthrat)

    if params.physics.coll_bg_signz is None:
        bg_mas, bg_signz, bg_tmp, bg_de, bg_vthrat = (
            tgt_mas,
            tgt_signz,
            tgt_tmp,
            tgt_de,
            tgt_vthrat,
        )
    else:
        bg_mas = _arr(params.physics.coll_bg_mas)
        bg_signz = _arr(params.physics.coll_bg_signz)
        bg_tmp = _arr(params.physics.coll_bg_tmp)
        bg_de = _arr(params.physics.coll_bg_de)
        bg_vthrat = _arr(params.physics.coll_bg_vthrat)

    # electron density (ne19 = sum_e de_b * nref), for Coulomb log
    ne19 = jnp.sum(jnp.where(bg_signz < 0, bg_de, 0.0)) * params.physics.coll_nref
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
        params.physics.coll_nref,
        params.physics.coll_tref,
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
            params.physics.coll_nref,
            params.physics.coll_tref,
        )
        g = _gamma_pair(
            params, signz_a, mas_a, tmp_a, de_a, signz_b, mas_b, tmp_b, de_b, ne19, L_ref
        )
        return L, g

    over_bg = jax.vmap(pair, in_axes=(None,) * 4 + (0,) * 4)
    over_tgt = jax.vmap(over_bg, in_axes=(0,) * 4 + (None,) * 4)
    return over_tgt(tgt_mas, tgt_signz, tgt_tmp, tgt_de, bg_mas, bg_signz, bg_tmp, bg_de)


def _collision_pairs(params):
    """Collect target and background species and bind their common Coulomb reference."""
    species = _collect_species_arrays(params)
    targets, backgrounds, ne19 = species[:5], species[5:10], species[-1]
    reference = _reference_log(params, *backgrounds[:4], ne19)

    def coefficients(a, b):
        ma, za, ta, da, va = a
        mb, zb, tb, db, vb = b
        gamma = _gamma_pair(params, za, ma, ta, da, zb, mb, tb, db, ne19, reference)
        return gamma, va / jnp.maximum(vb, EPS), ma / jnp.maximum(mb, EPS)

    return targets, backgrounds, coefficients


def precompute_collisions(geometry: Dict, params: GKParams) -> CollisionCoefficients | None:
    """The 9-point collision stencil in (vpar, mu) and the conservation weights.

    Each target species sums the operator of every background species (kinetic
    and adiabatic), with the pair's ``Gamma^(a/b)``, ``vtb = v vthrat_a / vthrat_b``
    and mass ratio for friction.

    Args:
        geometry: Geometry dict.
        params: Run parameters.

    Returns:
        Coefficients with ``stencil``, (9, nv, nmu, ns) for a single ion species and
        (nsp, 9, nv, nmu, ns) otherwise. With momentum or energy conservation also the
        conservation weights and, with more than one background, ``self_stencil``.
        None when collisions are off.
    """
    if not params.physics.collisions:
        return None

    vpgr = jnp.asarray(geometry["vpgr"], dtype=jnp.float64)
    mugr = jnp.asarray(geometry["mugr"], dtype=jnp.float64)
    bn = jnp.asarray(geometry["bn"], dtype=jnp.float64)
    dvp = float(geometry["dvp"])
    vperp_grid = jnp.sqrt(jnp.maximum(2.0 * mugr, 0.0))
    dvperp = vperp_grid[0] * 2.0

    flags = (
        params.physics.coll_pitch_angle,
        params.physics.coll_en_scatter,
        params.physics.coll_friction,
        params.physics.coll_mass_conserve,
    )

    tgt, bg, coefficients = _collision_pairs(params)

    def pair_stencil(a, b):
        gp, vtb_scale, mrat = coefficients(a, b)
        return _build_stencil(vpgr, mugr, bn, dvp, dvperp, gp, a[4], vtb_scale, mrat, *flags)

    def stencil_for_target(*a):
        per_bg = jax.vmap(lambda *b: pair_stencil(a, b))
        return jnp.sum(per_bg(*bg), axis=0)

    def self_stencil(*a):
        return pair_stencil(a, a)

    single = params.physics.adiabatic_electrons and tgt[0].shape[0] == 1

    def per_target(fn):
        return fn(*(x[0] for x in tgt)) if single else jax.vmap(fn)(*tgt)

    out = {"stencil": per_target(stencil_for_target)}
    if params.physics.coll_mom_conservation or params.physics.coll_ene_conservation:
        out.update(_precompute_conservation(geometry, params, vpgr, mugr, bn))
        # moments of the self-collision part only (GKW selfcollcon, collisionop.f90:2931)
        if bg[0].shape[0] > 1:
            out["self_stencil"] = per_target(self_stencil)
    return CollisionCoefficients(**out)


def _precompute_conservation(geometry, params, vpgr, mugr, bn):
    """Precompute Xu-style momentum/energy conservation weights.

    Returns a dict with keys:
      mom_factor: (nv, nmu, ns): coefficient of Δp in the correction
      ene_factor: (nv, nmu, ns): coefficient of ΔE in the correction
      vpar_weight: (nv, nmu, ns): weight to compute Δp = ∫v_par C(f) d³v
      vsq_weight: (nv, nmu, ns): weight to compute ΔE = ∫v² C(f) d³v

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

    def _for_species(de_val):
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
        mom_on = jnp.where(params.physics.coll_mom_conservation, 1.0, 0.0)
        ene_on = jnp.where(params.physics.coll_ene_conservation, 1.0, 0.0)
        return mom_on * mom_factor, ene_on * ene_factor, vpar_w, vsq_w

    if params.physics.adiabatic_electrons:
        de_val = jnp.asarray(params.physics.de, dtype=jnp.float64)
        mf, ef, vpw, vsw = _for_species(de_val)
        return {
            "mom_factor": mf,
            "ene_factor": ef,
            "vpar_weight": vpw,
            "vsq_weight": vsw,
        }
    else:
        de_arr = jnp.atleast_1d(jnp.asarray(params.physics.de, dtype=jnp.float64))
        mf, ef, vpw, vsw = jax.vmap(_for_species)(de_arr)
        return {
            "mom_factor": mf,
            "ene_factor": ef,
            "vpar_weight": vpw,
            "vsq_weight": vsw,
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
def collisions_on(params, pre) -> bool:
    return bool(params.physics.collisions) and pre.collisions is not None


def collision_term(df: jnp.ndarray, params, tables: CollisionCoefficients, mesh=None) -> jnp.ndarray:
    """Collision RHS of a 5D or 6D distribution, conservation correction included.

    Args:
        df: Distribution, 5D or 6D (species first).
        params: Run parameters.
        tables: Collision stencil and optional conservation weights.
        mesh: Device mesh; with vpar or mu split, the stencil runs on each block.

    Returns:
        The collision RHS, same shape as ``df``.
    """
    from gyaradax import sharding

    conserve = (
        params.physics.coll_mom_conservation or params.physics.coll_ene_conservation
    ) and tables.mom_factor is not None
    weights = tables.weights if conserve else ()
    self_part = conserve and tables.self_stencil is not None
    stencils = (tables.stencil,) + ((tables.self_stencil,) if self_part else ())
    args = (df,) + stencils + weights

    def one(f, stencil, *rest, halo=None, reduce=None):
        term = collision_rhs(f, stencil, halo)
        if conserve:
            base = collision_rhs(f, rest[0], halo) if self_part else term
            w = rest[1:] if self_part else rest
            term = term + conservation_correction(base, *w, reduce=reduce)
        return term

    if mesh is None or not sharding.splits_velocity(mesh):
        return one(*args) if df.ndim == 5 else jax.vmap(one)(*args)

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
            return one(f, stencil, *rest, halo=halo, reduce=lambda x: jax.lax.psum(x, ("vp", "mu")))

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
