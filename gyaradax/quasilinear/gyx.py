"""gyx-sat2: TGLF's SAT2 on gyaradax's linear spectra, with one saturated intensity per point.

    Q_c = sum_ky W_c(ky) I_SAT2(ky; b0, b1, b2, b3, cz2, cky) dky / dky_fit,   c = Qi, Qe, Gamma

``I_SAT2`` is TGLF's SAT2 (``tglf_multiscale_spectrum.f90``): the zonal mixing (peak of gamma / ky between
kymin = 0.173 sqrt(2) and kycut = 0.8 in rho_ion units, 0.346 and 1.131 times grad_r0 in gyaradax's k_theta rho_ref
with rho_ref = sqrt(2) rho_i), the high-ky clamp with cz2 and the ky mixing with cky, the kx width with b0 and b1, the
level b2 (12 / dlnpdr) / kymax, and the geometry factor with b3 (SAT_geo1, SAT_geo2, Bt0 / B_geo0 of
:func:`~gyaradax.quasilinear.rules.geom_sat2_factors`). The intensity is zero wherever the growth rate is not positive,
as TGLF's ``gammaeff``. ``W_c`` are the linear QL weights on the kx = 0 chain
(:func:`~gyaradax.quasilinear.point_eval.ql_weights`). ``dky`` is the k_theta rho_ref spacing of the linear ky grid
(krhomax / (nky - 1)) and ``dky_fit`` that of the grid the record was fitted on, so the sum is an integral over ky and
the constants hold on any uniform ky grid. There is no other amplitude, exponent or gate.

sat2 has the six constants: b0, b1, b2 and b3 are fitted, cz2 and cky keep TGLF's values. Records are in the bundled
weight sets (:mod:`~gyaradax.quasilinear.calibration`).
"""

import jax.numpy as jnp

from . import rules as R

CHANNELS = ("Qi", "Qe", "Gamma")
CONSTANTS = ("b0", "b1", "b2", "b3", "cz2", "cky")
# TGLF's single-mode values (gyaradax keeps one mode per ky)
TGLF = dict(b0=0.76, b1=1.22, b2=3.74, b3=1.0, cz2=1.05, cky=3.0)
GEOMETRY = ("grad_r0", "gq", "sat_geo1", "sat_geo2", "bt0_bgeo0")


def sat2_intensity(growth_rate, ky, dlnpdr, geo, b0, b1, b2, b3, cz2, cky, kymin=None, kycut=None, eps=1e-30):
    """SAT2's intensity per ky on ``ky`` in k_theta rho_ref. ``geo`` holds :data:`GEOMETRY`; ``kymin`` and ``kycut`` are
    the zonal-mixing window (gyaradax's, 0.346 and 1.131 times grad_r0, when None)."""
    g0 = geo["grad_r0"]
    ghat = jnp.maximum(growth_rate, 0.0)
    kymin = R._SAT2_KYMIN * g0 if kymin is None else kymin
    kycut = R._SAT2_KYCUT * g0 if kycut is None else kycut
    kymax, vzf, jmax = R._zonal_mixing(ky, ghat, eps, kycut=kycut, kymin=kymin)
    ge = R._gamma_kymix(ky, ghat, kymax, vzf, jmax, 1.0, eps, cz2=cz2, cky=cky)
    kc = b0 * kymax
    kxw = jnp.where(ky < kc, kc / g0, kc / g0 + b1 * (ky - kc) * geo["gq"])
    d1 = geo["bt0_bgeo0"] ** 4 / g0
    d2 = b3 / geo["gq"] ** 2
    sat_geo = jnp.where(ky < kc, d1 * geo["sat_geo1"], (d1 * geo["sat_geo1"] * kc + (ky - kc) * d2 * geo["sat_geo2"]) / jnp.maximum(ky, eps))
    inten = sat_geo * (b2 / kymax) * (12.0 / jnp.clip(dlnpdr, R._DLNPDR_FLOOR, R._DLNPDR_CUTOFF)) * (ge / jnp.maximum(kxw * ky, eps)) ** 2
    return jnp.where((ky > eps) & (growth_rate > 0.0), inten, 0.0)


def ql_flux_gyx(growth_rate, weights, krho, dlnpdr, kthnorm, geo, dky, eps=1e-30, *, dky_fit, **record):
    """``(Qi, Qe, Gamma)`` of a sat2 record at one point, GKW gyroBohm units.

    Args:
        growth_rate: Converged growth rate per ky, (nky,).
        weights: QL weights of Qi, Qe and Gamma on the kx = 0 chain, (3, nky); the zonal entry is ignored.
        krho: Binormal wavenumbers, (nky,); times ``kthnorm`` gives k_theta rho_ref.
        dlnpdr: SAT2's pressure-gradient length (:func:`~gyaradax.quasilinear.rules.dlnpdr_tglf`).
        kthnorm: Converts ``krho`` to k_theta rho_ref.
        geo: SAT2's geometry factors (:func:`~gyaradax.quasilinear.rules.geom_sat2_factors`).
        dky: k_theta rho_ref spacing of the ky grid, krhomax / (nky - 1).
        eps: Floor of the denominators.
        dky_fit: k_theta rho_ref spacing of the ky grid the record was fitted on.
        **record: The record's constants, :data:`CONSTANTS`.

    Returns:
        (3,) array: Qi, Qe, Gamma.
    """
    ky = jnp.abs(krho) * kthnorm
    inten = sat2_intensity(growth_rate, ky, dlnpdr, geo, **{k: record[k] for k in CONSTANTS}, eps=eps)
    w = jnp.where((ky > eps)[None, :], jnp.nan_to_num(jnp.asarray(weights)), 0.0)
    return jnp.sum(w * inten[None, :], axis=1) * (dky / dky_fit)
