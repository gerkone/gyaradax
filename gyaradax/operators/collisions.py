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

import functools
from typing import Dict

import jax
import jax.numpy as jnp
from jax.scipy.special import erf

from gyaradax.core.constants import EPS
from gyaradax.core.params import GKParams
from gyaradax.core.state import CollisionCoefficients
from gyaradax.operators.ampere import maxwellian
from gyaradax.operators.poisson import parallel_moment

_SHIFTS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))
COLLISION_WIDTH = len(_SHIFTS)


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


def _pair_frequency(params, a, b, screening_a, screening_b, ne19, L_ref):
    """Return the Γ^(a/b) prefactor and its Coulomb logarithm.

    freq_override=True: Γ = Z_a² Z_b² coll_freq de_b (L_ab/L_ref) / T_a²
    freq_override=False: Γ = 6.5141e-5 (R_ref n_ref / T_ref²) de_b Z_a² Z_b² L_ab / T_a²
    """
    mas_a, signz_a, tmp_a, _, _ = a
    mas_b, signz_b, tmp_b, de_b, _ = b
    L_ab = _coulomb_log_pair(
        signz_a,
        signz_b,
        tmp_a,
        tmp_b,
        mas_a,
        mas_b,
        screening_a,
        screening_b,
        ne19,
        params.physics.coll_nref,
        params.physics.coll_tref,
    )
    z2 = signz_a**2 * signz_b**2
    tmp_a_safe = jnp.maximum(tmp_a, EPS)
    if params.physics.coll_freq_override:
        gamma = (
            z2 * params.physics.coll_freq * de_b * (L_ab / jnp.maximum(L_ref, EPS)) / tmp_a_safe**2
        )
    else:
        c = (
            6.5141e-5
            * params.physics.coll_rref
            * params.physics.coll_nref
            / params.physics.coll_tref**2
        )
        gamma = c * de_b * z2 * L_ab / tmp_a_safe**2
    return gamma, L_ab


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
    stencil = jnp.zeros((COLLISION_WIDTH, len(vpgr), len(mugr), len(bn)), dtype=z.dtype)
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

    By default every evolved species contributes to the collision background.
    """

    def columns(prefix):
        return tuple(
            jnp.atleast_1d(jnp.asarray(getattr(params.physics, prefix + name), dtype=jnp.float64))
            for name in ("mas", "signz", "tmp", "de", "vthrat")
        )

    targets = columns("")
    backgrounds = targets if params.physics.coll_bg_signz is None else columns("coll_bg_")
    return targets, backgrounds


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


def _same_maxwellian(a, b):
    """Labels with identical charge, mass, temperature and velocity coordinates."""
    return (a[0] == b[0]) & (a[1] == b[1]) & (a[2] == b[2]) & (a[4] == b[4])


def _collision_pairs(params):
    """Collect target and background species and bind their common Coulomb reference."""
    targets, backgrounds = _collect_species_arrays(params)
    # Complete lists already include the evolved labels. A fixed bath may
    # omit them, but their densities still enter the Coulomb logarithms.
    missing = None
    electrons = jnp.sum(jnp.where(backgrounds[1] < 0, backgrounds[3], 0))
    if params.physics.coll_bg_signz is not None:
        present = jax.vmap(lambda a: jnp.any(_same_maxwellian(a, backgrounds)))(targets)
        missing = jnp.where(present, 0, targets[3])
        electrons += jnp.sum(jnp.where(targets[1] < 0, missing, 0))
    ne19 = jnp.maximum(electrons * params.physics.coll_nref, EPS)

    def screening_density(a):
        density = jnp.sum(jnp.where(_same_maxwellian(a, backgrounds), backgrounds[3], 0))
        if missing is not None:
            density += jnp.sum(jnp.where(_same_maxwellian(a, targets), missing, 0))
        return density

    bg_density = jax.vmap(screening_density)(backgrounds)
    reference = _reference_log(params, *backgrounds[:3], bg_density, ne19)

    def coefficients(a, b):
        return _pair_frequency(
            params, a, b, screening_density(a), screening_density(b), ne19, reference
        )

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
        conservation tables.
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
        gp, _ = coefficients(a, b)
        vtb_scale = a[4] / jnp.maximum(b[4], EPS)
        mrat = a[0] / jnp.maximum(b[0], EPS)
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
        factors, (vpar_w, vsq_w) = _precompute_conservation(geometry, params, vpgr, mugr, bn)
        out.update(factors)
        if not single:
            out["self_groups"] = jax.vmap(lambda a: _same_maxwellian(a, tgt))(tgt)
        # moments of the self-collision part only (GKW selfcollcon, collisionop.f90:2931)
        own = per_target(self_stencil) if bg[0].shape[0] > 1 else out["stencil"]
        for name, weight in (("mom_weight", vpar_w), ("ene_weight", vsq_w)):
            adjoint = functools.partial(_adjoint_stencil, weight=weight)
            out[name] = adjoint(own) if single else jax.vmap(adjoint)(own)
    return CollisionCoefficients(**out)


def _adjoint_stencil(stencil, weight):
    """Weights ``w'`` with ``sum(w' f) = sum(w C(f))`` over velocity for one species."""
    nv, nmu, ns = weight.shape
    out = jnp.zeros((nv + 2, nmu + 2, ns))
    for tap, (di, dj) in zip(stencil, _SHIFTS):
        out = out.at[1 + di : 1 + di + nv, 1 + dj : 1 + dj + nmu].add(tap * weight)
    return out[1:-1, 1:-1]


def _precompute_conservation(geometry, params, vpgr, mugr, bn):
    """Precompute the Xu-style momentum and energy conservation tables.

    Returns:
        ``(factors, weights)``, all (nv, nmu, ns) and shared by the kinetic species:
        the coefficients ``mom_factor`` of Δp and ``ene_factor`` of ΔE in the correction,
        and the weights of Δp = ∫v_par C(f) d³v and ΔE = ∫v² C(f) d³v.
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

    # All targets use their own density and thermal velocity as units.
    fmax = maxwellian(vp**2, bn_b, mu)
    part = jnp.sum(fmax * d3v, axis=(0, 1))
    ene = jnp.sum(vsq * fmax * d3v, axis=(0, 1))
    centred = vsq - ene / jnp.maximum(part, EPS)
    P = jnp.sum(vp**2 * fmax * d3v, axis=(0, 1))
    E = jnp.sum(vsq * centred * fmax * d3v, axis=(0, 1))
    factors = {
        "mom_factor": params.physics.coll_mom_conservation * vp * fmax / jnp.maximum(P, EPS),
        "ene_factor": params.physics.coll_ene_conservation * centred * fmax / jnp.maximum(E, EPS),
    }
    return factors, (vp * d3v, vsq * d3v)


def conserved_moments(df, tables: CollisionCoefficients):
    """Momentum and energy rates of the self-collisions of f, without applying the stencil.

    The weights are the transposed self-collision stencil applied to the momentum and
    energy weights, so the moments are linear in f and can be formed with the field moments.

    Returns:
        (2, [nsp,] 1, 1, ns, nkx, nky), or None without conservation.
    """
    if tables is None or tables.mom_weight is None:
        return None
    # one reduction for both moments keeps XLA from storing their products
    weight = jnp.stack((tables.mom_weight, tables.ene_weight))
    totals = parallel_moment(df, weight[..., None, None], axis=(-5, -4))
    return group_moments(totals, tables.self_groups)


def group_moments(totals, groups):
    """Sum species moments over identical labels.

    Each label's self stencil already carries its own density. The sums give their common
    field-particle response, including for perturbations with different velocities on the
    two labels.
    """
    if groups is None:
        return totals
    return jnp.einsum("ab,mb...->ma...", groups.astype(totals.real.dtype), totals)


def conservation_correction(moments, tables: CollisionCoefficients):
    """Restore the self-collision momentum and energy of each physical Maxwellian."""
    momentum, energy = moments
    return -(
        tables.mom_factor[..., None, None] * momentum + tables.ene_factor[..., None, None] * energy
    )


def collisions_on(params, pre) -> bool:
    return bool(params.physics.collisions) and pre.collisions is not None


def collision_term(
    df: jnp.ndarray, tables: CollisionCoefficients, mesh=None, moments=None
) -> jnp.ndarray:
    """Collision RHS of a 5D or 6D distribution, conservation correction included.

    Args:
        df: Distribution, 5D or 6D (species first).
        tables: Collision stencil and optional conservation tables.
        mesh: Device mesh; with vpar or mu split, the stencil runs on each block.
        moments: ``conserved_moments(df, tables)`` when already formed.

    Returns:
        The collision RHS, same shape as ``df``.
    """
    from gyaradax import sharding

    from jax.sharding import PartitionSpec

    distributed = mesh is not None and sharding.splits_velocity(mesh)
    lead = ("sp",) if df.ndim == 6 else ()
    vel = lead + ("vp", "mu")
    stencil_axes = lead + (None, "vp", "mu")

    def halo(f):
        for axis, name in ((0, "vp"), (1, "mu")):
            if mesh.shape[name] > 1:
                f = sharding.halo(f, axis, name, mesh.shape[name], width=1)
            else:
                f = jnp.pad(f, [(1, 1) if a == axis else (0, 0) for a in range(f.ndim)])
        return f

    def one(f, stencil):
        return _apply_stencil(halo(f) if distributed else _pad(f), stencil)

    local = jax.vmap(one) if df.ndim == 6 else one
    if distributed:
        term = sharding.velocity_map(
            local, mesh, (df, tables.stencil), (vel, stencil_axes), PartitionSpec(*vel)
        )
    else:
        term = local(df, tables.stencil)
    if moments is None:
        moments = conserved_moments(df, tables)
    return term if moments is None else term + conservation_correction(moments, tables)


def _pad(df):
    """Zero exterior plane on each side of the vpar and mu axes."""
    return jnp.pad(df, ((1, 1), (1, 1)) + ((0, 0),) * (df.ndim - 2))


def _apply_stencil(ext, stencil):
    """Apply the nine velocity shifts to a block with one exterior plane per side."""
    nv, nmu = ext.shape[0] - 2, ext.shape[1] - 2
    out = jnp.zeros((nv, nmu, *ext.shape[2:]), dtype=ext.dtype)
    for k, (di, dj) in enumerate(_SHIFTS):
        shifted = ext[1 + di : 1 + di + nv, 1 + dj : 1 + dj + nmu]
        out = out + stencil[k][:, :, :, None, None] * shifted
    return out
