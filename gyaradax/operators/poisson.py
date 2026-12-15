"""Quasineutrality: Bessel helpers and the adiabatic / kinetic phi solve."""

from typing import Any, Dict, Optional

import jax
import jax.numpy as jnp
from einops import rearrange
from jax.scipy.special import i0e

from gyaradax.core.config import SBP
from gyaradax.core.constants import EPS
from gyaradax.core.state import GKPre, GeometryTensors
from gyaradax.operators.bessel import j0

# The precomputed adiabatic surface solve replaces smaller diagonals by one.
ADIABATIC_SURFACE_FLOOR = 1e-15
ADIABATIC_VP_FLOOR = 1e-9


def _gamma0_minus_one(b):
    """Polarization exp(-b) I0(b) - 1 without small-b cancellation."""
    # The first omitted term is 77 b^6 / 3840 (relative error < 3e-17 at 1e-3).
    series = b * (-1 + b * (3 / 4 + b * (-5 / 12 + b * (35 / 192 - b * 21 / 320))))
    return jnp.where(b < 1e-3, series, i0e(b) - 1)


def geom_tensors(
    geometry: Dict[str, jnp.ndarray], params: Any = None, *, bessel=None
) -> GeometryTensors:
    """Geometry arrays broadcast to 6D, with the single-species J0 and Gamma_0.

    Species scalars are reshaped to (1, 1, 1, 1, 1, 1); the leading axis is the
    species axis of length one.

    Args:
        geometry: Geometry dict.
        params: Run parameters; their species scalars override the geometry's.
        bessel: Optional precomputed J0 for this species, with a singleton species axis.

    Returns:
        Broadcast arrays (``krho``, ``ints``, ``bn``, ...) plus ``bessel``,
        ``gamma``, ``has_zonal``, ``ixzero`` and ``iyzero``.
    """
    zonal_weights = None
    krho = rearrange(geometry["krho"], "y -> 1 1 1 1 1 y")
    ints = rearrange(geometry["ints"], "s -> 1 1 1 s 1 1")
    intmu = rearrange(geometry["intmu"], "mu -> 1 1 mu 1 1 1")
    intvp = rearrange(geometry["intvp"], "par -> 1 par 1 1 1 1")
    vpgr = rearrange(geometry["vpgr"], "par -> 1 par 1 1 1 1")
    mugr = rearrange(geometry["mugr"], "mu -> 1 1 mu 1 1 1")
    bn = rearrange(geometry["bn"], "s -> 1 1 1 s 1 1")
    ffun = rearrange(geometry["ffun"], "s -> 1 1 1 s 1 1")
    if params is not None and isinstance(params.numerics.parallel, SBP):
        from gyaradax.operators.sbp_parallel import block_weights

        norm = block_weights(params.numerics.parallel.closure, len(geometry["ints"]))[:, None, None]
        measure = norm / (bn * jnp.abs(ffun))
        zonal_weights = measure / jnp.sum(measure)
    efun = rearrange(geometry["efun"], "s -> 1 1 1 s 1 1")
    rfun = rearrange(geometry["rfun"], "s -> 1 1 1 s 1 1")
    bt_frac = rearrange(geometry["bt_frac"], "s -> 1 1 1 s 1 1")
    parseval = rearrange(geometry["parseval"], "y -> 1 1 1 1 1 y")

    def scalar(name):
        if params is not None:
            val = getattr(params.physics, name)
        else:
            val = jnp.asarray(geometry[name])
            if val.ndim:
                val = val[0]
        return jnp.reshape(jnp.asarray(val, dtype=jnp.float64), (1, 1, 1, 1, 1, 1))

    mas, tmp, de = scalar("mas"), scalar("tmp"), scalar("de")
    d2X, signz, signB = scalar("d2X"), scalar("signz"), scalar("signB")
    vthrat = scalar("vthrat")
    tmp_e = getattr(params, "tmp_e", None)
    de_e = getattr(params, "de_e", None)
    tmp_e = tmp if tmp_e is None else jnp.full_like(tmp, tmp_e)
    de_e = signz * de if de_e is None else jnp.full_like(de, de_e)

    kxrh = rearrange(geometry["kxrh"], "x -> 1 1 1 1 x 1")
    little_g = rearrange(geometry["little_g"], "s three -> three 1 1 1 s 1 1")

    krloc_sq = (
        krho ** 2 * little_g[0]
        + 2 * krho * kxrh * little_g[1]
        + kxrh**2 * little_g[2]
    )
    krloc = jnp.sqrt(jnp.maximum(krloc_sq, EPS))

    sz = jnp.where(jnp.abs(signz) < EPS, 1.0, signz)
    if bessel is None:
        mugr_bn = jnp.maximum(2.0 * mugr / bn, EPS)
        bessel_arg = mas * vthrat * krloc * (jnp.sqrt(mugr_bn) / sz)
        bessel = j0(jnp.where(jnp.isnan(bessel_arg), 0.0, bessel_arg))

    gamma_arg = mas * vthrat * krloc
    gamma_arg = 0.5 * (gamma_arg / (sz * bn)) ** 2
    gamma_arg = jnp.clip(gamma_arg, 0.0, 500.0)
    gamma = i0e(gamma_arg)

    krho_flat = jnp.asarray(geometry["krho"], dtype=jnp.float64)
    kxrh_flat = jnp.asarray(geometry["kxrh"], dtype=jnp.float64)
    iyzero = jnp.argmin(jnp.abs(krho_flat))
    ixzero = jnp.argmin(jnp.abs(kxrh_flat))
    has_zonal = jnp.where(jnp.abs(krho_flat[iyzero]) < 1e-10, 1.0, 0.0)

    return GeometryTensors(
        krho=krho,
        ints=ints,
        intmu=intmu,
        intvp=intvp,
        vpgr=vpgr,
        mugr=mugr,
        bn=bn,
        ffun=ffun,
        efun=efun,
        rfun=rfun,
        bt_frac=bt_frac,
        parseval=parseval,
        mas=mas,
        tmp=tmp,
        de=de,
        d2X=d2X,
        signz=signz,
        signB=signB,
        tmp_e=tmp_e,
        de_e=de_e,
        bessel=bessel,
        gamma=gamma,
        has_zonal=has_zonal,
        ixzero=ixzero,
        iyzero=iyzero,
        zonal_weights=zonal_weights,
    )


@jax.jit
def _phi_adiabatic(geom: GeometryTensors, df: jnp.ndarray) -> jnp.ndarray:
    """Adiabatic electron phi from single-species quasineutrality.

    df: (nvpar, nmu, ns, nkx, nky).
    Internal: use calculate_phi() as the public interface.
    """
    if geom.zonal_weights is not None:
        # Use the same field equation in initialization, diagnostics and RK stages.
        return calculate_phi_adiabatic(df, *precompute_phi_adiabatic(geom))
    de = geom.de
    signz, tmp, bn = geom.signz, geom.tmp, geom.bn
    tmp_e, de_e = geom.tmp_e, geom.de_e
    ints, intvp, intmu = geom.ints, geom.intvp, geom.intmu
    bessel, gamma = geom.bessel, geom.gamma

    poisson_int = signz * de * intmu * intvp * bessel * bn
    poisson_int = jnp.where(jnp.abs(intvp) < EPS, 0.0, poisson_int)

    cfen = 0.0
    diagz = signz * (gamma - 1.0) * jnp.exp(-cfen) / tmp
    denom = diagz - jnp.exp(-cfen) / tmp_e
    denom = jnp.where(jnp.abs(denom) < EPS, 1.0, denom)
    matz = -ints / (signz * de * denom)
    has_zonal = geom.has_zonal
    ixzero, iyzero = geom.ixzero, geom.iyzero

    # zero matz for all ky except the zonal mode
    ky_is_zonal = jnp.arange(matz.shape[-1]) == iyzero
    matz = matz * ky_is_zonal * has_zonal

    phi = poisson_int * df
    phi = jnp.sum(phi, axis=(1, 2), keepdims=True)

    y_mask = jnp.zeros_like(phi)
    y_mask = y_mask.at[..., iyzero].set(has_zonal)

    bufphi = matz * phi
    bufphi = jnp.sum(bufphi, axis=3, keepdims=True)

    maty_sum = jnp.sum(-matz * jnp.exp(-cfen), axis=3, keepdims=True)
    maty = tmp_e / (de_e * jnp.exp(-cfen)) + maty_sum / jnp.exp(-cfen)

    # at kx=0 (ixzero), set maty=1 to skip the correction
    x_is_zero = jnp.arange(phi.shape[-2]) == ixzero
    x_mask = jnp.broadcast_to(x_is_zero[None, None, None, None, :, None], phi.shape)
    maty_val = jnp.where(x_mask, 1.0 + 0j, maty)
    maty_val = jnp.where(jnp.abs(maty_val) < EPS, 1.0, maty_val)
    maty_val = 1.0 / maty_val
    phi = phi + maty_val * bufphi * y_mask

    poisson_diag = jnp.exp(-cfen) * (signz**2) * de * (gamma - 1.0) / tmp
    norm_mask = jnp.ones_like(phi)
    norm_mask = norm_mask.at[..., ixzero, iyzero].set(1.0 - has_zonal)

    pdiag = poisson_diag * norm_mask - jnp.exp(-cfen) * de_e / tmp_e
    pdiag = jnp.where(jnp.abs(pdiag) < EPS, -1.0, pdiag)

    phi = phi * (-1.0 / pdiag)
    return jnp.squeeze(phi, axis=(0, 1, 2))


def _adiabatic_charge_weight(signz, de, intmu, intvp, bessel, bn):
    weight = signz * de * intmu * intvp * bessel * bn
    return jnp.where(jnp.abs(intvp) < ADIABATIC_VP_FLOOR, 0.0, weight)


def precompute_phi_adiabatic(geom: GeometryTensors):
    """Build the arguments after ``df`` in :func:`calculate_phi_adiabatic`."""
    # Remove the singleton species axis for the 5D field solve.
    geom = jax.tree.map(lambda v: v[0] if v.ndim else v, geom)
    de = geom.de
    signz, tmp, bn = geom.signz, geom.tmp, geom.bn
    tmp_e, de_e = geom.tmp_e, geom.de_e
    ints = geom.zonal_weights if geom.zonal_weights is not None else geom.ints
    intvp, intmu = geom.intvp, geom.intmu
    bessel, gamma = geom.bessel, geom.gamma

    # weights for the first reduction: (nv, nmu, ns, nkx, nky)
    phi_weight = _adiabatic_charge_weight(signz, de, intmu, intvp, bessel, bn)

    cfen = 0.0
    diagz = signz * (gamma - 1.0) * jnp.exp(-cfen) / tmp
    denom = diagz - jnp.exp(-cfen) / tmp_e
    denom = jnp.where(jnp.abs(denom) < 1e-15, 1.0, denom)
    matz = -ints / (signz * de * denom)

    has_zonal, ixzero, iyzero = geom.has_zonal, geom.ixzero, geom.iyzero

    # zonal mode correction (sum over ns); zero matz for non-zonal ky
    ky_is_zonal = jnp.arange(matz.shape[-1]) == iyzero
    matz = matz * ky_is_zonal[None, None, None, None, :] * has_zonal
    phi_corr_weight = matz

    return phi_weight, phi_corr_weight, tmp, de, tmp_e, de_e, signz, gamma, ints, has_zonal, ixzero, iyzero


def calculate_phi_adiabatic(
    df: jnp.ndarray,
    phi_weight: jnp.ndarray,
    phi_corr_weight: jnp.ndarray,
    tmp: jnp.ndarray,
    de: jnp.ndarray,
    tmp_e: jnp.ndarray,
    de_e: jnp.ndarray,
    signz: jnp.ndarray,
    gamma: jnp.ndarray,
    ints: jnp.ndarray,
    has_zonal: jax.Array | float,
    ixzero: jax.Array | int,
    iyzero: jax.Array | int,
) -> jnp.ndarray:
    """Potential from quasineutrality with adiabatic electrons, from precomputed weights.

    The zonal mode gets the flux-surface-average correction of the adiabatic
    electron response (GKW ``poisson_zf``).

    Args:
        df: Ion distribution, (nvpar, nmu, ns, nkx, nky).
        phi_weight: Velocity-space weight ``Z n J0 B intvp intmu``.
        phi_corr_weight: Zonal correction weight.
        tmp: Ion temperature.
        de: Ion density.
        tmp_e: Electron temperature.
        de_e: Electron density.
        signz: Ion charge.
        gamma: Gamma_0 of the ions.
        ints: Parallel integration weights.
        has_zonal: 1 when the grid holds ky = 0.
        ixzero: Index of kx = 0.
        iyzero: Index of ky = 0.

    Returns:
        Potential, (ns, nkx, nky).
    """
    phi_raw = jnp.sum(phi_weight * df, axis=(0, 1), keepdims=True)
    bufphi = jnp.sum(phi_corr_weight * phi_raw, axis=2, keepdims=True)

    cfen = 0.0
    exp_cfen = jnp.exp(-cfen)

    # maty_val correction (ky=0 only)
    maty_sum = jnp.sum(-phi_corr_weight * exp_cfen, axis=2, keepdims=True)
    maty = tmp_e / (de_e * exp_cfen) + maty_sum / exp_cfen

    nkx, nky = phi_raw.shape[3], phi_raw.shape[4]
    y_mask = jnp.zeros((1, 1, 1, 1, nky), dtype=phi_raw.dtype).at[..., iyzero].set(has_zonal)
    x_mask = jnp.zeros((1, 1, 1, nkx, 1), dtype=phi_raw.dtype).at[..., ixzero, :].set(1.0)

    maty_val = jnp.where(x_mask > 0, 1.0 + 0j, maty)
    maty_val = jnp.where(jnp.abs(maty_val) < ADIABATIC_SURFACE_FLOOR, 1.0, maty_val)
    phi_corr = phi_raw + (1.0 / maty_val) * bufphi * y_mask

    poisson_diag = exp_cfen * (signz**2) * de * (gamma - 1.0) / tmp
    zonal_mask = x_mask * y_mask
    norm_mask = jnp.ones_like(zonal_mask) - zonal_mask

    pdiag = poisson_diag * norm_mask - exp_cfen * de_e / tmp_e
    pdiag = jnp.where(jnp.abs(pdiag) < 1e-15, -1.0, pdiag)

    phi = phi_corr * (-1.0 / pdiag)
    return phi.reshape(phi.shape[2], phi.shape[3], phi.shape[4])


def _gyroarguments(geometry, species):
    """Per-species Bessel argument and b = (k_perp rho)^2 / 2."""
    mas = jnp.asarray(species["mas"], dtype=jnp.float64).reshape(-1)
    signz = jnp.asarray(species["signz"], dtype=jnp.float64).reshape(-1)
    vthrat = jnp.asarray(species["vthrat"], dtype=jnp.float64).reshape(-1)
    nsp = mas.shape[0]

    mas_6d = mas.reshape(nsp, 1, 1, 1, 1, 1)
    signz_6d = signz.reshape(nsp, 1, 1, 1, 1, 1)
    vthrat_6d = vthrat.reshape(nsp, 1, 1, 1, 1, 1)
    sz = jnp.where(jnp.abs(signz_6d) < EPS, 1.0, signz_6d)

    krho = jnp.asarray(geometry["krho"], dtype=jnp.float64).reshape(1, 1, 1, 1, 1, -1)
    kxrh = jnp.asarray(geometry["kxrh"], dtype=jnp.float64).reshape(1, 1, 1, 1, -1, 1)
    bn = jnp.asarray(geometry["bn"], dtype=jnp.float64).reshape(1, 1, 1, -1, 1, 1)
    mugr = jnp.asarray(geometry["mugr"], dtype=jnp.float64).reshape(1, 1, -1, 1, 1, 1)
    little_g = jnp.asarray(geometry["little_g"], dtype=jnp.float64)

    g0 = little_g[:, 0].reshape(1, 1, 1, -1, 1, 1)
    g1 = little_g[:, 1].reshape(1, 1, 1, -1, 1, 1)
    g2 = little_g[:, 2].reshape(1, 1, 1, -1, 1, 1)
    krloc_sq = krho**2 * g0 + 2 * krho * kxrh * g1 + kxrh**2 * g2
    k2 = jnp.maximum(krloc_sq, 0.0)
    scale = mas_6d * vthrat_6d / sz
    # Keep the square root differentiable at the (fixed) Fourier origin.
    k = jnp.where(k2 > 0, jnp.sqrt(jnp.where(k2 > 0, k2, 1.0)), 0.0)
    return scale * k * jnp.sqrt(2 * mugr / bn), 0.5 * (scale / bn)**2 * k2


def _species_bessel_and_b(geometry):
    argument, b = _gyroarguments(geometry, geometry)
    return j0(argument), b


def precompute_phi_kinetic(geometry: Dict[str, jnp.ndarray]):
    """Static arrays of the kinetic quasineutrality solve.

    Args:
        geometry: Geometry dict with per-species ``mas``, ``signz``, ``tmp``, ``de``,
            ``vthrat``.

    Returns:
        ``(phi_weight, phi_diag)``: the Poisson weight, (nsp, nvpar, nmu, ns, nkx, nky),
        and the diagonal ``sum_s Z^2 n (Gamma_0 - 1) / T``, (ns, nkx, nky), set to 1
        at (kx, ky) = (0, 0).
    """
    return _kinetic_phi_weights(geometry, *_species_bessel_and_b(geometry))


def _kinetic_phi_weights(geometry, bessel, b):
    mas = jnp.asarray(geometry["mas"], dtype=jnp.float64)
    signz = jnp.asarray(geometry["signz"], dtype=jnp.float64)
    tmp = jnp.asarray(geometry["tmp"], dtype=jnp.float64)
    de = jnp.asarray(geometry["de"], dtype=jnp.float64)
    nsp = mas.shape[0]

    signz_6d = signz.reshape(nsp, 1, 1, 1, 1, 1)
    de_6d = de.reshape(nsp, 1, 1, 1, 1, 1)
    tmp_6d = tmp.reshape(nsp, 1, 1, 1, 1, 1)

    intvp = jnp.asarray(geometry["intvp"], dtype=jnp.float64).reshape(1, -1, 1, 1, 1, 1)
    intmu = jnp.asarray(geometry["intmu"], dtype=jnp.float64).reshape(1, 1, -1, 1, 1, 1)
    bn = jnp.asarray(geometry["bn"], dtype=jnp.float64).reshape(1, 1, 1, -1, 1, 1)

    weight = signz_6d * de_6d * intmu * intvp * bessel * bn
    weight = jnp.where(jnp.abs(intvp) < EPS, 0.0, weight)

    # Poisson diagonal: sum_sp Z^2*n*(Gamma_0 - 1)/T
    diag_per_sp = signz_6d**2 * de_6d * _gamma0_minus_one(b) / tmp_6d
    diag = jnp.sum(diag_per_sp, axis=0)
    diag = diag.reshape(diag.shape[-3], diag.shape[-2], diag.shape[-1])

    kxrh = jnp.asarray(geometry["kxrh"], dtype=jnp.float64)
    krho = jnp.asarray(geometry["krho"], dtype=jnp.float64)
    origin = (kxrh[:, None] == 0) & (krho[None, :] == 0)
    diag = jnp.where(origin, 1.0, diag)
    return weight, diag


def _velocity_moment(weight, df, keep_species):
    if weight.shape == df.shape:
        return jnp.einsum(f"avmjkl,avmjkl->{'ajkl' if keep_species else 'jkl'}", weight, df)
    return jnp.sum(weight * df, axis=(-5, -4) if keep_species else (-6, -5, -4))


def charge_density(
    geometry: Dict[str, jnp.ndarray],
    df: jnp.ndarray,
    phi_weight: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Per-species gyrocenter charge density c_s = Z_s n_s int J0 f_s d^3v.

    Its species sum is the numerator of the kinetic quasineutrality solve::

        sum_s Z_s n_s int J0 f_s d^3v = -sum_s Z_s^2 n_s (Gamma0_s - 1) / T_s * phi

    with the right-hand diagonal set to 1 at (kx, ky) = (0, 0).

    Args:
        geometry: geometry dict with per-species mas, signz, tmp, de, vthrat.
        df: (nsp, nvpar, nmu, ns, nkx, nky) distribution.
        phi_weight: Poisson weight Z_s n_s J0 B intvp intmu, dense shape
            (nsp, nvpar, nmu, ns, nkx, nky) or any shape broadcastable to it,
            e.g. (nsp, 1, nmu, ns, nkx, nky) on the uniform vpar grid. Defaults
            to ``precompute_phi_kinetic(geometry)[0]``; ``pre.fields.phi_weight`` is
            the coupled phi-B_par weight when nlbpar is on.

    Returns:
        (nsp, ns, nkx, nky) charge density.
    """
    if phi_weight is None:
        phi_weight, _ = precompute_phi_kinetic(geometry)
    return _velocity_moment(phi_weight, df, keep_species=True)


def calculate_phi_kinetic(
    geometry: Dict[str, jnp.ndarray],
    df: jnp.ndarray,
    phi_weight: Optional[jnp.ndarray] = None,
    phi_diag: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """
    Kinetic electron phi from multi-species quasineutrality.

    phi = -sum_s charge_density_s / phi_diag, with the species sum taken inside
    the same contraction.

    df: (nsp, nvpar, nmu, ns, nkx, nky).
    """
    if phi_weight is None or phi_diag is None:
        phi_weight, phi_diag = precompute_phi_kinetic(geometry)

    return -_velocity_moment(phi_weight, df, keep_species=False) / phi_diag


def parallel_moment(df, weight):
    """Integrate over parallel velocity with real weights, retaining the axis."""

    # separate reductions let XLA fuse each real product into its sum.
    def contract(x):
        return jnp.sum(weight * x, axis=-5, keepdims=True)

    if jnp.iscomplexobj(df):
        return jax.lax.complex(contract(df.real), contract(df.imag))
    return contract(df)


def velocity_pairs(df):
    """Match positive nodes with their reflected partners, excluding the centre."""
    n = df.shape[-5] // 2
    return df[..., -n:, :, :, :, :], jnp.flip(df[..., :n, :, :, :, :], axis=-5)


def even_moment(df, pre, speed=None):
    """Integrate the masked field quadrature, optionally weighted by absolute speed."""
    paired = pre.sbp.paired_vp
    if paired is None:
        weight = pre.fields.field_vp
        return parallel_moment(df, weight if speed is None else weight * speed)
    hi, lo = velocity_pairs(df)
    if speed is not None:
        paired = paired * speed[-len(paired) :]
    total = parallel_moment(hi + lo, paired)
    if df.shape[-5] % 2:
        mid = df.shape[-5] // 2
        w = pre.fields.field_vp[mid]
        total += (w if speed is None else w * speed[mid]) * df[..., mid : mid + 1, :, :, :, :]
    return total


def phi_from_moment(q, df, params, pre):
    """Solve from the even moment, using the full distribution at a constrained origin."""
    if pre.fields.phi_corr_weight is not None:
        phi = calculate_phi_adiabatic(
            q,
            pre.fields.phi_mu_weight,
            pre.fields.phi_corr_weight,
            pre.fields.phi_tmp,
            pre.fields.phi_de,
            pre.fields.phi_tmp_e,
            pre.fields.phi_de_e,
            pre.fields.phi_signz,
            pre.fields.phi_gamma,
            pre.fields.phi_ints,
            pre.fields.phi_has_zonal,
            pre.fields.phi_ixzero,
            pre.fields.phi_iyzero,
        )
    else:
        phi = -_velocity_moment(pre.fields.phi_mu_weight, q, keep_species=False) / pre.fields.phi_diag
    origin = pre.origin
    if origin is not None:
        from gyaradax.operators.sbp_origin import reported_origin_phi

        if params is None:
            raise ValueError("A constrained SBP origin requires params to reconstruct phi")
        phi = reported_origin_phi(phi, df, params, origin)
    return phi


def calculate_phi(
    geometry: Dict[str, jnp.ndarray] | GeometryTensors,
    df: jnp.ndarray,
    params: Any = None,
    pre: Optional[GKPre] = None,
) -> jnp.ndarray:
    """Electrostatic potential from quasineutrality, adiabatic or kinetic electrons.

    Args:
        geometry: Geometry dict, or broadcast :class:`GeometryTensors` (adiabatic only).
        df: Distribution, (nvpar, nmu, ns, nkx, nky) for adiabatic electrons or
            (nsp, nvpar, nmu, ns, nkx, nky) for kinetic ones.
        params: Run parameters, required for a constrained origin. Otherwise
            the electron model defaults to the one implied by ``df.ndim``.
        pre: Stage coefficients. Required for the coupled B_parallel solve.

    Returns:
        Potential, (ns, nkx, nky).
    """
    if params is not None and params.physics.nlbpar:
        if isinstance(geometry, GeometryTensors) or df.ndim != 6:
            raise ValueError("B_parallel requires kinetic electrons and full geometry")
        if pre is None or (pre.fields.bpar_weight is None and pre.fields.bpar_mu_weight is None):
            raise ValueError("B_parallel potential requires precomputed compression coefficients")
    if pre is None and params is not None and params.constrained_origin:
        from gyaradax.operators.precompute import stage_coefficients

        if isinstance(geometry, GeometryTensors):
            raise ValueError("A constrained origin requires the full geometry or prepared coefficients")
        pre = stage_coefficients(geometry, params)
    if pre is not None and pre.fields.field_vp is not None:
        return phi_from_moment(even_moment(df, pre), df, params, pre)

    if isinstance(geometry, GeometryTensors):
        return _phi_adiabatic(geometry, df)

    adiabatic = params.physics.adiabatic_electrons if params is not None else (df.ndim == 5)
    if adiabatic:
        gt = pre.geom_tensors if pre is not None else geom_tensors(geometry, params=params)
        return _phi_adiabatic(gt, df)
    pw = pre.fields.phi_weight if pre is not None else None
    pd = pre.fields.phi_diag if pre is not None else None
    return calculate_phi_kinetic(geometry, df, pw, pd)
