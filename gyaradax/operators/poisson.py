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


def _gamma0_minus_one(b):
    """Polarization exp(-b) I0(b) - 1 without small-b cancellation."""
    # The first omitted term is 77 b^6 / 3840 (relative error < 3e-17 at 1e-3).
    series = b * (-1 + b * (3 / 4 + b * (-5 / 12 + b * (35 / 192 - b * 21 / 320))))
    return jnp.where(b < 1e-3, series, i0e(b) - 1)


def geom_tensors(
    geometry: Dict[str, jnp.ndarray], params: Any = None, *, bessel=None
) -> GeometryTensors:
    """Geometry arrays broadcast to 6D, with the single-species J0 and polarization.

    Species scalars are reshaped to (1, 1, 1, 1, 1, 1); the leading axis is the
    species axis of length one.

    Args:
        geometry: Geometry dict.
        params: Run parameters; their species scalars override the geometry's.
        bessel: Optional precomputed J0 for this species, with a singleton species axis.

    Returns:
        Broadcast arrays (``krho``, ``ints``, ``bn``, ...) plus ``bessel``,
        ``polarization`` and ``kxrh``.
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

        norm = block_weights(len(geometry["ints"]))[:, None, None]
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
    signz, signB = scalar("signz"), scalar("signB")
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

    b = 0.5 * (mas * vthrat / (sz * bn)) ** 2 * jnp.maximum(krloc_sq, 0.0)
    polarization = -signz**2 * de * _gamma0_minus_one(b) / tmp

    return GeometryTensors(
        krho=krho,
        ints=ints,
        intmu=intmu,
        intvp=intvp,
        vpgr=vpgr,
        mugr=mugr,
        bn=bn,
        efun=efun,
        rfun=rfun,
        bt_frac=bt_frac,
        parseval=parseval,
        mas=mas,
        tmp=tmp,
        de=de,
        signz=signz,
        signB=signB,
        tmp_e=tmp_e,
        de_e=de_e,
        bessel=bessel,
        polarization=polarization,
        kxrh=kxrh,
        zonal_weights=zonal_weights,
    )


def adiabatic_surface(geom: GeometryTensors):
    """Return the signed local diagonal and the zonal charge correction."""
    weight = geom.zonal_weights if geom.zonal_weights is not None else geom.ints
    weight = weight / jnp.sum(weight)
    eta = geom.de_e / geom.tmp_e
    ell = geom.polarization + eta
    zonal = geom.krho == 0
    finite = zonal & (geom.kxrh != 0)
    # sum positive polarization fractions to avoid subtracting nearly equal averages
    surface = jnp.sum(weight * (geom.polarization / ell), axis=3, keepdims=True)
    correction = weight * (eta / ell) / jnp.where(finite, surface, 1.0)
    correction = jnp.where(finite, correction, jnp.where(zonal, -weight, 0.0))
    return -ell[0, 0, 0], correction[0, 0, 0]


def precompute_phi_adiabatic(geom: GeometryTensors):
    charge = geom.signz * geom.de * geom.intmu * geom.intvp * geom.bessel * geom.bn
    return charge[0], *adiabatic_surface(geom)


def calculate_phi_adiabatic(df, phi_weight, phi_diag, phi_corr_weight):
    """Solve quasineutrality with a zero surface mean at the Fourier origin."""
    charge = jnp.sum(phi_weight * df, axis=(0, 1))
    correction = jnp.sum(phi_corr_weight * charge, axis=0, keepdims=True)
    return -(charge + correction) / phi_diag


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

    # Poisson diagonal: sum_sp Z^2*n*(Gamma_0 - 1)/T
    diag_per_sp = signz_6d**2 * de_6d * _gamma0_minus_one(b) / tmp_6d
    diag = jnp.sum(diag_per_sp, axis=0)
    diag = diag.reshape(diag.shape[-3], diag.shape[-2], diag.shape[-1])

    kxrh = jnp.asarray(geometry["kxrh"], dtype=jnp.float64)
    krho = jnp.asarray(geometry["krho"], dtype=jnp.float64)
    origin = (kxrh[:, None] == 0) & (krho[None, :] == 0)
    diag = jnp.where(origin, 1.0, diag)
    return weight, diag


def _velocity_moment(weight, df):
    if weight.shape == df.shape:
        return jnp.einsum("avmjkl,avmjkl->jkl", weight, df)
    return jnp.sum(weight * df, axis=(-6, -5, -4))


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

    return -_velocity_moment(phi_weight, df) / phi_diag


def parallel_moment(df, weight, axis=-5):
    """Integrate over parallel velocity or other axes with real weights, retaining them."""

    # separate reductions let XLA fuse each real product into its sum.
    def contract(x):
        return jnp.sum(weight * x, axis=axis, keepdims=True)

    if jnp.iscomplexobj(df):
        return jax.lax.complex(contract(df.real), contract(df.imag))
    return contract(df)


def velocity_pairs(df):
    """Match positive nodes with their reflected partners, excluding the centre."""
    n = df.shape[-5] // 2
    return df[..., -n:, :, :, :, :], jnp.flip(df[..., :n, :, :, :, :], axis=-5)


def even_moment(df, pre, speed=None):
    """Integrate the field quadrature, optionally weighted by absolute speed."""
    paired = pre.sbp.paired_vp if pre.sbp is not None else None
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
        fields = pre.fields
        phi = calculate_phi_adiabatic(q, fields.phi_mu_weight, fields.phi_diag, fields.phi_corr_weight)
    else:
        phi = -_velocity_moment(pre.fields.phi_mu_weight, q) / pre.fields.phi_diag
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
        if pre is None or pre.fields.bpar_mu_weight is None:
            raise ValueError("B_parallel potential requires precomputed compression coefficients")
    if pre is None and params is not None and params.constrained_origin:
        from gyaradax.operators.precompute import stage_coefficients

        if isinstance(geometry, GeometryTensors):
            raise ValueError("A constrained origin requires the full geometry or prepared coefficients")
        pre = stage_coefficients(geometry, params)
    if pre is not None:
        return phi_from_moment(even_moment(df, pre), df, params, pre)

    if not isinstance(geometry, GeometryTensors):
        adiabatic = params.physics.adiabatic_electrons if params is not None else df.ndim == 5
        if not adiabatic:
            return calculate_phi_kinetic(geometry, df)
        geometry = geom_tensors(geometry, params=params)
    return _solve_adiabatic(geometry, df)


@jax.jit
def _solve_adiabatic(geometry, df):
    return calculate_phi_adiabatic(df, *precompute_phi_adiabatic(geometry))
