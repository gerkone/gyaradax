"""Ampere's law: A_parallel solve and the coupled Poisson-B_parallel solve."""

from typing import Any, Dict, Mapping, Optional

import jax.numpy as jnp
from jax.scipy.special import i0e

from gyaradax.core.constants import EPS
from gyaradax.core.state import Precompute
from gyaradax.operators.bessel import j1_hat
from gyaradax.operators.poisson import _species_bessel_gamma, i1e


def maxwellian(de, dgrid, vp_squared, bn, mu):
    """Discrete Maxwellian on broadcast species and velocity grids (tmp/tgrid = 1)."""
    return (de / dgrid) * jnp.exp(-(vp_squared + 2.0 * bn * mu)) / jnp.pi**1.5


def ampere_gamma_num(
    geometry: Dict[str, jnp.ndarray], dgrid: Any = 1.0, bessel: Optional[jnp.ndarray] = None
) -> jnp.ndarray:
    """Velocity-grid moment ``Gamma_num`` of the Ampere diagonal (GKW ``ampere_dia``).

    ``Gamma_num = sum_{mu, vpar} 2 B intmu intvp J0^2 vpar^2 F_M`` on the actual grid,
    so the diagonal cancels the discrete g-to-f correction of the mixed-variable
    solve exactly. The analytic ``Gamma_0`` equals it only in the continuum limit.

    Args:
        geometry: Geometry dict with per-species ``mas``, ``signz``, ``de``,
            ``vthrat`` (e.g. the one built in :func:`precompute_apar`).
        dgrid: Grid density normalisation of the Maxwellian.
        bessel: J0 per species, (nsp, nvpar, nmu, ns, nkx, nky); computed when None.

    Returns:
        ``Gamma_num``, (nsp, ns, nkx, nky).
    """
    if bessel is None:
        bessel, _ = _species_bessel_gamma(geometry)
    de = jnp.atleast_1d(jnp.asarray(geometry["de"], dtype=jnp.float64))
    nsp = de.shape[0]
    de_6d = de.reshape(nsp, 1, 1, 1, 1, 1)
    intvp = jnp.asarray(geometry["intvp"], dtype=jnp.float64).reshape(1, -1, 1, 1, 1, 1)
    intmu = jnp.asarray(geometry["intmu"], dtype=jnp.float64).reshape(1, 1, -1, 1, 1, 1)
    vpgr = jnp.asarray(geometry["vpgr"], dtype=jnp.float64).reshape(1, -1, 1, 1, 1, 1)
    mugr = jnp.asarray(geometry["mugr"], dtype=jnp.float64).reshape(1, 1, -1, 1, 1, 1)
    bn = jnp.asarray(geometry["bn"], dtype=jnp.float64).reshape(1, 1, 1, -1, 1, 1)
    dgrid = jnp.asarray(dgrid, dtype=jnp.float64)
    # Maxwellian on the actual grid (GKW init.f90:1977-1983, tmp/tgrid = 1).
    fmaxwl = maxwellian(de_6d, dgrid, vpgr**2, bn, mugr)
    gamma_num = jnp.sum(
        2.0 * bn * intmu * intvp * bessel**2 * vpgr**2 * fmaxwl,
        axis=(1, 2),
    )
    return gamma_num


def precompute_apar(geometry: Dict[str, jnp.ndarray], params: Any = None, *, bessel=None):
    """Static arrays of the Ampere solve for A_par (GKW ``ampere_int`` and ``ampere_dia``).

    Solves ``[k_perp^2 + beta sum_s Z^2 n / m Gamma_num] A_par = beta sum_s Z v_R n
    2 pi B int vpar J0 g dvpar dmu``, with the numerical ``Gamma_num`` of
    :func:`ampere_gamma_num`.

    Args:
        geometry: Geometry dict.
        params: Run parameters (``beta``, species, ``dgrid``).
        bessel: Optional precomputed species gyroaverages on these geometry samples.

    Returns:
        ``(apar_weight, apar_diag, kperp_sq)``: the numerator weight,
        (nsp, nvpar, nmu, ns, nkx, nky), the denominator, (ns, nkx, nky), and
        ``k_perp^2``, (1, 1, 1, ns, nkx, nky).
    """

    # Use species arrays from params when available (multi-species from input.dat),
    # falling back to geometry arrays (which may be single-species defaults).
    def _sp_arr(key, geom_key=None):
        if geom_key is None:
            geom_key = key
        if params is not None and hasattr(params, key):
            v = getattr(params, key)
            return jnp.atleast_1d(jnp.asarray(v, dtype=jnp.float64))
        return jnp.atleast_1d(jnp.asarray(geometry[geom_key], dtype=jnp.float64))

    mas = _sp_arr("mas")
    signz = _sp_arr("signz")
    de = _sp_arr("de")
    vthrat = _sp_arr("vthrat")
    nsp = mas.shape[0]

    geom_sp = dict(geometry)
    geom_sp["mas"] = mas
    geom_sp["signz"] = signz
    geom_sp["de"] = de
    geom_sp["vthrat"] = vthrat
    if bessel is None:
        bessel, _ = _species_bessel_gamma(geom_sp)

    signz_6d = signz.reshape(nsp, 1, 1, 1, 1, 1)
    de_6d = de.reshape(nsp, 1, 1, 1, 1, 1)
    vthrat_6d = vthrat.reshape(nsp, 1, 1, 1, 1, 1)

    intvp = jnp.asarray(geometry["intvp"], dtype=jnp.float64).reshape(1, -1, 1, 1, 1, 1)
    intmu = jnp.asarray(geometry["intmu"], dtype=jnp.float64).reshape(1, 1, -1, 1, 1, 1)
    vpgr = jnp.asarray(geometry["vpgr"], dtype=jnp.float64).reshape(1, -1, 1, 1, 1, 1)
    bn = jnp.asarray(geometry["bn"], dtype=jnp.float64).reshape(1, 1, 1, -1, 1, 1)

    beta = jnp.asarray(params.beta if params is not None else 0.0, dtype=jnp.float64)

    krho = jnp.asarray(geometry["krho"], dtype=jnp.float64).reshape(1, 1, 1, 1, 1, -1)
    kxrh = jnp.asarray(geometry["kxrh"], dtype=jnp.float64).reshape(1, 1, 1, 1, -1, 1)
    little_g = jnp.asarray(geometry["little_g"], dtype=jnp.float64)
    g0 = little_g[:, 0].reshape(1, 1, 1, -1, 1, 1)
    g1 = little_g[:, 1].reshape(1, 1, 1, -1, 1, 1)
    g2 = little_g[:, 2].reshape(1, 1, 1, -1, 1, 1)
    kperp_sq = krho**2 * g0 + 2 * krho * kxrh * g1 + kxrh**2 * g2

    # Ampere numerator (GKW ampere_int, linear_terms.f90:3246).
    # vthrat converts vpgr (v_ths units) to physical velocity in v_thi units.
    apar_weight = beta * signz_6d * de_6d * vthrat_6d * vpgr * bessel * bn * intvp * intmu
    apar_weight = jnp.where(jnp.abs(intvp) < EPS, 0.0, apar_weight)

    if getattr(params, "sbp_origin", None) == "constrained":
        apar_weight = jnp.where((kxrh == 0) & (jnp.abs(krho) < 1e-10), 0.0, apar_weight)

    # Ampere denominator (GKW ampere_dia, linear_terms.f90:3760-3785): numerical
    # gamma_num from the actual velocity grid, NOT the analytic Gamma_0, so the
    # diagonal exactly cancels the discrete g2f source.  Both the kinetic cell and face solves
    # use this same discrete moment.
    dgrid = getattr(params, "dgrid", 1.0) if params is not None else 1.0
    gamma_num = ampere_gamma_num(geom_sp, dgrid=dgrid, bessel=bessel)  # (nsp, ns, nkx, nky)
    diag_per_sp = signz.reshape(nsp, 1, 1, 1) ** 2 * de.reshape(nsp, 1, 1, 1) * gamma_num / mas.reshape(nsp, 1, 1, 1)
    diag_em = beta * jnp.sum(diag_per_sp, axis=0)
    kperp_sq_3d = kperp_sq.reshape(kperp_sq.shape[-3], kperp_sq.shape[-2], kperp_sq.shape[-1])

    apar_diag = kperp_sq_3d + diag_em
    apar_diag = jnp.where(jnp.abs(apar_diag) < EPS, 1.0, apar_diag)
    return apar_weight, apar_diag, kperp_sq


def apar_response(geometry, params, bessel, fmax):
    """Ampère weights and g-to-f factors on either cell or endpoint samples."""
    adiabatic = params.adiabatic_electrons

    def species(x):
        return jnp.asarray(x).reshape(() if adiabatic else (-1, 1, 1, 1, 1, 1))

    vp = geometry["vpgr"].reshape((-1, 1, 1, 1, 1))
    vfac = -2.0 * species(params.vthrat) * vp
    gfac = species(params.signz) * vfac
    g2f = gfac * bessel * fmax / species(params.tmp)
    weight, diag, kperp_sq = precompute_apar(
        geometry, params, bessel=bessel[None] if adiabatic else bessel
    )
    # The field solve carries a species axis even for a single adiabatic ion.
    correction = jnp.einsum("avmjkl,avmjkl->jkl", weight, g2f[None] if adiabatic else g2f)
    return {
        "apar_weight": weight,
        "apar_diag": diag,
        "kperp_sq": kperp_sq,
        "g2f_factor": g2f,
        "apar_g2f_correction": correction,
        "apar_chi_factor": vfac * bessel,
        "g2f_vfac": gfac,
        "apar_chi_vfac": vfac,
    }


def calculate_apar(
    geometry: Dict[str, jnp.ndarray],
    df: jnp.ndarray,
    params: Any = None,
    pre: Optional[Precompute] = None,
) -> jnp.ndarray:
    """A_par from Ampere's law.

    The source is the evolved mixed variable g, not the physical f: GKW keeps the
    g-to-f correction in the diagonal, so passing f would count it twice.

    Args:
        geometry: Geometry dict.
        df: Mixed variable g, (nsp, nvpar, nmu, ns, nkx, nky).
        params: Run parameters; used when ``pre`` lacks the weights.
        pre: Precomputed coefficients with ``apar_weight`` and ``apar_diag``.

    Returns:
        A_par, (ns, nkx, nky).
    """
    dg = df
    if pre is not None and "apar_weight" in pre:
        apar_weight = pre["apar_weight"]
        apar_diag = pre["apar_diag"]
    else:
        apar_weight, apar_diag, _ = precompute_apar(geometry, params)
    apar_num = jnp.einsum("avmjkl,avmjkl->jkl", apar_weight, dg)
    return apar_num / apar_diag


def precompute_bpar(
    geometry: Dict[str, jnp.ndarray],
    params: Any,
    species_precompute: Precompute | Mapping[str, Any],
) -> Dict[str, jnp.ndarray]:
    """Static arrays of the coupled phi and B_par solve (kinetic species).

    Uses the species arrays already built by
    :func:`gyaradax.operators.precompute.linear_precompute`, so shapes and
    broadcasting match the solver path.

    Args:
        geometry: Geometry dict.
        params: Run parameters (``beta``).
        species_precompute: Precomputed species arrays.

    Returns:
        Dict with ``phi_weight``, ``phi_diag``, ``bpar_weight`` and ``bpar_chi_factor``.
    """

    nsp = jnp.asarray(params.signz, dtype=jnp.float64).reshape(-1).shape[0]
    beta = jnp.asarray(params.beta, dtype=jnp.float64)

    kx = jnp.asarray(geometry["kxrh"], dtype=jnp.float64)
    ky = jnp.asarray(geometry["krho"], dtype=jnp.float64)
    little_g = jnp.asarray(geometry["little_g"], dtype=jnp.float64)
    bn = jnp.asarray(geometry["bn"], dtype=jnp.float64)
    mugr = jnp.asarray(geometry["mugr"], dtype=jnp.float64)

    signz_6 = jnp.asarray(params.signz, dtype=jnp.float64).reshape(nsp, 1, 1, 1, 1, 1)
    tmp_6 = jnp.asarray(params.tmp, dtype=jnp.float64).reshape(nsp, 1, 1, 1, 1, 1)
    vthrat_6 = jnp.asarray(params.vthrat, dtype=jnp.float64).reshape(nsp, 1, 1, 1, 1, 1)
    mas_6 = jnp.asarray(params.mas, dtype=jnp.float64).reshape(nsp, 1, 1, 1, 1, 1)
    de_6 = jnp.asarray(params.de, dtype=jnp.float64).reshape(nsp, 1, 1, 1, 1, 1)
    intmu_6 = jnp.asarray(geometry["intmu"], dtype=jnp.float64).reshape(1, 1, -1, 1, 1, 1)
    intvp_6 = jnp.asarray(geometry["intvp"], dtype=jnp.float64).reshape(1, -1, 1, 1, 1, 1)
    bn_6 = jnp.reshape(bn, (1, 1, 1, -1, 1, 1))
    mugr_6 = mugr.reshape(1, 1, -1, 1, 1, 1)

    kxrh_6 = jnp.reshape(kx, (1, 1, 1, 1, -1, 1))
    ky_6 = jnp.reshape(ky, (1, 1, 1, 1, 1, -1))
    krloc_sq = (
        ky_6**2 * little_g[:, 0].reshape(1, 1, 1, -1, 1, 1)
        + 2 * ky_6 * kxrh_6 * little_g[:, 1].reshape(1, 1, 1, -1, 1, 1)
        + kxrh_6**2 * little_g[:, 2].reshape(1, 1, 1, -1, 1, 1)
    )
    krloc = jnp.sqrt(jnp.maximum(krloc_sq, EPS))
    krloc_is_zero = jnp.abs(krloc) < 1e-5

    sz_6 = jnp.where(jnp.abs(signz_6) < EPS, 1.0, signz_6)
    gamma_arg = 0.5 * (mas_6 * vthrat_6 * krloc / (sz_6 * bn_6)) ** 2
    gamma_arg = jnp.clip(gamma_arg, 0.0, 500.0)
    gamma0 = i0e(gamma_arg)
    gamma1 = i1e(gamma_arg)
    gamma_diff = jnp.where(krloc_is_zero, 1.0, gamma0 - gamma1)

    mugr_bn = jnp.maximum(2.0 * mugr_6 / bn_6, EPS)
    bessel_arg = mas_6 * vthrat_6 * krloc * jnp.sqrt(mugr_bn) / sz_6
    bessel_arg = jnp.where(jnp.isnan(bessel_arg), 0.0, bessel_arg)
    j1hat = jnp.where(krloc_is_zero, 0.5, j1_hat(bessel_arg))

    # coupling coefficients (summed over species)
    gamma0_for_fsp1 = jnp.where(krloc_is_zero, 1.0, gamma0)
    F_sp1 = jnp.sum(signz_6**2 * de_6 * (gamma0_for_fsp1 - 1.0) / tmp_6, axis=0, keepdims=True)
    F_sp2 = jnp.sum(signz_6 * beta * de_6 * gamma_diff / (2.0 * bn_6), axis=0, keepdims=True)
    B_sp1 = jnp.sum(signz_6 * de_6 * gamma_diff / bn_6, axis=0, keepdims=True)
    B_sp2 = jnp.sum(tmp_6 * de_6 * beta * gamma_diff / bn_6**2, axis=0, keepdims=True)

    cdiag = F_sp1 * (1.0 + B_sp2) - F_sp2 * B_sp1
    cdiag_3d = cdiag.reshape(cdiag.shape[-3], cdiag.shape[-2], cdiag.shape[-1])
    cdiag_3d = jnp.where(jnp.abs(cdiag_3d) < EPS, 1.0, cdiag_3d)

    I_sp1 = signz_6 * de_6 * bn_6 * species_precompute["bessel"] * intvp_6 * intmu_6
    I_sp2 = beta * bn_6 * tmp_6 * de_6 * intvp_6 * intmu_6 * mugr_6 * j1hat

    return {
        "phi_weight": I_sp1 * (1.0 + B_sp2) - I_sp2 * B_sp1,
        "phi_diag": cdiag_3d,
        "bpar_weight": I_sp2 * F_sp1 - I_sp1 * F_sp2,
        "bpar_chi_factor": 2.0 * mugr_6 * tmp_6 / signz_6 * j1hat,
    }
