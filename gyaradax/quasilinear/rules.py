"""Saturation rules: the canonical ql_flux and its sat0 / sat2 variants.

The variants use more of the linear eigenmode than the canonical γ/⟨k⊥²⟩ rule (ql_flux, the
default). All rules share the ql_flux call signature, are pure jax.numpy (differentiable,
jit-able), have one fitted amplitude `cn`, and are registered in RULES at the bottom.

ĝ = sigmoid(20γ)·relu(γ) is the smooth stability-gated growth rate and
``W(ky) = Σ_kx Γ / Σ_kx |φ|²`` the normalization-invariant QL weight, both
identical to ql_flux.

  canonical      Q = C·Σ W·ĝ/⟨k⊥²⟩.  Plain mixing length, the reference.

  sat0           Q = C·Σ W·ky·(ĝ/⟨k⊥²⟩)².
                 Waltz mixing rule: saturated potential from the mixing
                 estimate φ_sat ~ γ/⟨k⊥²⟩ (zonal-flow/ExB shear balance
                 V_zf ~ γ/ky ⇒ φ² ~ (γ/k⊥²)²), intensity is the SQUARE,
                 and the flux carries the explicit ky factor of the ExB
                 drift v_E = i·ky·φ.

  sat2           SAT2 on the full eigenmode with the amplitude cn; see ql_flux_sat2. The `sat2` of
                 point_eval.ql_at_point and ql-gyx is gyx.ql_flux_gyx, which shares the building blocks here.

Structural constants (SAT2's ay) are fixed by construction
and documented at their definition: they are NOT calibrated; each rule
exposes only cn.
"""

from functools import partial

import jax
import jax.numpy as jnp


def k_perp_squared(krho, kxrh, little_g):
    """``k_perp^2(s, kx, ky)`` from the metric.

    Args:
        krho: Binormal wavenumbers, (nky,).
        kxrh: Radial wavenumbers, (nkx,).
        little_g: Metric ``[g_zz, g_ez, g_ee]``, (3, ns).

    Returns:
        (ns, nkx, nky).
    """
    g_zz = little_g[0][:, None, None]
    g_ez = little_g[1][:, None, None]
    g_ee = little_g[2][:, None, None]
    krho_t = krho[None, None, :]
    kxrh_t = kxrh[None, :, None]
    return krho_t**2 * g_zz + 2.0 * krho_t * kxrh_t * g_ez + kxrh_t**2 * g_ee


def k_perp_eff_squared(phi2, k_perp2, ds, kx_chain=None):
    """Eigenmode-weighted ``<k_perp^2>(ky) = int ds sum_kx k_perp^2 |phi|^2 / int ds sum_kx |phi|^2``.

    Args:
        phi2: ``|phi|^2``, (ns, nkx, nky).
        k_perp2: ``k_perp^2``, (ns, nkx, nky).
        ds: Parallel grid spacing.
        kx_chain: Mask restricting the kx sums to one chain, (nkx, nky); all chains when None.

    Returns:
        (nky,).
    """
    if kx_chain is not None:
        phi2 = phi2 * kx_chain[None]
    norm = jnp.sum(phi2, axis=(0, 1)) * ds
    weighted = jnp.sum(k_perp2 * phi2, axis=(0, 1)) * ds
    return weighted / jnp.maximum(norm, 1e-30)


@partial(jax.jit, static_argnames=("mask_zonal", "kx_ratio_sum"))
def ql_flux(
    growth_rate,
    phi2,
    phi2_kxy,
    flux_kxy,
    krho,
    kxrh,
    little_g,
    ds,
    cn=1.0,
    gate_threshold=0.0,
    gate_sharpness=20.0,
    eps=1e-30,
    mask_zonal=True,
    kx_ratio_sum=False,
    kperp2_eff=None,
    kx_chain=None,
):
    """Compute Q_QL from a gyaradax linear-run end-state.

    Args:
        growth_rate: Converged growth rate per ky, (nky,).
        phi2: ``|phi|^2`` of the eigenmode, (ns, nkx, nky).
        phi2_kxy: ``|phi|^2`` integrated over s with the ``ints`` weights, (nkx, nky).
        flux_kxy: Per-mode linear flux, (nkx, nky), from ``calculate_fluxes(..., reduce=False)``.
        krho: Binormal wavenumbers, (nky,).
        kxrh: Radial wavenumbers, (nkx,).
        little_g: Metric ``[g_zz, g_ez, g_ee]``, (3, ns).
        ds: Parallel grid spacing.
        cn: Amplitude calibration.
        gate_threshold: Growth rate where the smooth stability gate switches on.
        gate_sharpness: Sharpness of the gate's sigmoid; None for TGLF's hard gate (the growth rate where positive).
        eps: Floor of the denominators.
        mask_zonal: Drop the ky = 0 contribution.
        kx_ratio_sum: Sum the per-kx ratios ``Γ / |φ|²`` instead of ``Σ Γ / Σ |φ|²``.
        kx_chain: Mask of the kx chain ``<k_perp^2>`` averages over (see ``kx_chain0``); all chains when None.
        kperp2_eff: ``<k_perp^2>`` per ky; the ``kx_chain`` average when None.

    Returns:
        The flux.
    """
    if kperp2_eff is None:
        kperp2_eff = k_perp_eff_squared(
            phi2, k_perp_squared(krho, kxrh, little_g), ds, kx_chain=kx_chain
        )

    # geometric floor keeps γ/<k_⊥²> bounded for broad eigenmodes
    g_zz_min = jnp.min(little_g[0])
    safe_kperp2 = jnp.maximum(kperp2_eff, jnp.maximum(krho**2 * g_zz_min, eps))

    # smooth stability gate; relu keeps stable modes at exactly zero
    gate = jax.nn.sigmoid(gate_sharpness * (growth_rate - gate_threshold))
    sat_amp = gate * jax.nn.relu(growth_rate) / safe_kperp2

    # W(ky) = sum_kx flux / sum_kx |phi|^2; kx_ratio_sum sums per-kx ratios instead
    if kx_ratio_sum:
        w_kxy = flux_kxy / jnp.maximum(phi2_kxy, eps)
    else:
        w_kxy = (jnp.sum(flux_kxy, axis=0, keepdims=True)
                 / jnp.maximum(jnp.sum(phi2_kxy, axis=0, keepdims=True), eps))

    # mask the zonal mode by wavenumber, so grids without a ky = 0 column keep every mode
    ky_mask = (
        (jnp.abs(krho) > eps).astype(krho.dtype) if mask_zonal else jnp.ones_like(krho)
    )
    return cn * jnp.sum(w_kxy * sat_amp[None, :] * ky_mask[None, :])


# SAT2 spectral-shift weight ay
_SAT2_AY = 1.0

# zonal-mixing cz2 = 1.05 |alpha_zf| with alpha_zf = -1
_SAT2_CZ2 = 1.05

# floor of the gamma/ky peak search, TGLF's 0.173 sqrt(2) / rho_ion in k_theta rho_ref (rho_ref = sqrt(2) rho_i)
_SAT2_KYMIN = 0.173 * 2.0

# cap of the gamma/ky peak search, TGLF's 0.8 / rho_ion in k_theta rho_ref
_SAT2_KYCUT = 0.8 * 2.0**0.5

# kx width model: b0 sets kycut, b1 the slope above it (grad_r0, gq from the geometry)
_SAT2_B0, _SAT2_B1 = 0.76, 1.22
_CKY = 3.0
_SQCKY = _CKY**0.5


# dlnpdr clamp [4, rlnp_cutoff]
_DLNPDR_FLOOR, _DLNPDR_CUTOFF = 4.0, 18.0


def dlnpdr_tglf(rlt, rln, te_ti=1.0, adiabatic=False):
    """TGLF's normalised pressure-gradient length of SAT2's ``cnorm``, clamped to [4, 18].

    TGLF (tglf_multiscale_spectrum.f90) forms ``rmaj sum_s a_s tau_s (rln_s + rlt_s) / p_tot``
    with ``a/L`` gradients. gyaradax gradients are already ``R/L``, so ``rmaj`` is 1.
    For a pure deuterium plasma both species have ``a_s = 1`` and ``tau_s`` is
    normalised to the electron temperature. Adiabatic runs still count the
    electrons, as TGLF does, with ``rlt_e = 0`` and ``Te = Ti``.

    Args:
        rlt: Temperature gradients R/L_T (ion first).
        rln: Density gradients R/L_n.
        te_ti: Electron-to-ion temperature ratio.
        adiabatic: Adiabatic electrons.

    Returns:
        The pressure-gradient length.
    """
    rlt_i, rlt_e = (rlt, 0.0) if adiabatic else (rlt[0], rlt[1])
    rln_i = rln if adiabatic else rln[0]
    ti_te = 1.0 if adiabatic else 1.0 / te_ti
    num = (rln_i + rlt_e) + ti_te * (rln_i + rlt_i)
    # jnp.clip: the arguments are tracers under the plugin's vmap
    return jnp.clip(num / (1.0 + ti_te), _DLNPDR_FLOOR, _DLNPDR_CUTOFF)


def _gated_gamma(growth_rate, gate_threshold, gate_sharpness):
    """Smooth stability gate x relu: exactly zero for stable modes; ``gate_sharpness`` None is TGLF's hard gate, relu."""
    if gate_sharpness is None:
        return jax.nn.relu(growth_rate)
    gate = jax.nn.sigmoid(gate_sharpness * (growth_rate - gate_threshold))
    return gate * jax.nn.relu(growth_rate)


def _w_ky(flux_kxy, phi2_kxy, eps):
    """Intensity-weighted QL weight W(ky) = Σ_kx Γ / Σ_kx |φ|²."""
    return jnp.sum(flux_kxy, axis=0) / jnp.maximum(jnp.sum(phi2_kxy, axis=0), eps)


def _ky_mask(krho, mask_zonal, eps):
    if mask_zonal:
        return (jnp.abs(krho) > eps).astype(krho.dtype)
    return jnp.ones_like(krho)


def _safe_kperp2_eff(phi2, krho, kxrh, little_g, ds, eps, kperp2_eff=None):
    """Eigenmode-weighted ⟨k⊥²⟩(ky) with the canonical geometric floor.

    `kperp2_eff` supplied skips the internal all-chain average, which is
    contaminated by the chain comb (it scales with ikxspace).
    """
    if kperp2_eff is None:
        kperp2_eff = k_perp_eff_squared(
            phi2, k_perp_squared(krho, kxrh, little_g), ds)
    g_zz_min = jnp.min(little_g[0])
    return jnp.maximum(kperp2_eff, jnp.maximum(krho**2 * g_zz_min, eps))


@partial(jax.jit, static_argnames=("mask_zonal",))
def ql_flux_sat0(
    growth_rate,
    phi2,
    phi2_kxy,
    flux_kxy,
    krho,
    kxrh,
    little_g,
    ds,
    cn=1.0,
    gate_threshold=0.0,
    gate_sharpness=20.0,
    eps=1e-30,
    mask_zonal=True,
    kperp2_eff=None,
):
    """SAT0-style Waltz mixing rule, ``Q = cn sum_ky W ky (gamma_hat / <k_perp^2>)^2``.

    Args:
        growth_rate: Converged growth rate per ky, (nky,).
        phi2: ``|phi|^2`` of the eigenmode, (ns, nkx, nky).
        phi2_kxy: ``|phi|^2`` integrated over s with the ``ints`` weights, (nkx, nky).
        flux_kxy: Per-mode linear flux, (nkx, nky), from ``calculate_fluxes(..., reduce=False)``.
        krho: Binormal wavenumbers, (nky,).
        kxrh: Radial wavenumbers, (nkx,).
        little_g: Metric ``[g_zz, g_ez, g_ee]``, (3, ns).
        ds: Parallel grid spacing.
        cn: Amplitude calibration.
        gate_threshold: Growth rate where the smooth stability gate switches on.
        gate_sharpness: Sharpness of the gate's sigmoid; None for TGLF's hard gate (the growth rate where positive).
        eps: Floor of the denominators.
        mask_zonal: Drop the ky = 0 contribution.
        kperp2_eff: ``<k_perp^2>`` per ky to use instead of the all-chain average.

    Returns:
        The flux.
    """
    ghat = _gated_gamma(growth_rate, gate_threshold, gate_sharpness)
    safe_kperp2 = _safe_kperp2_eff(phi2, krho, kxrh, little_g, ds, eps,
                                   kperp2_eff=kperp2_eff)
    w = _w_ky(flux_kxy, phi2_kxy, eps)
    mask = _ky_mask(krho, mask_zonal, eps)
    intensity = (ghat / safe_kperp2) ** 2
    return cn * jnp.sum(w * jnp.abs(krho) * intensity * mask)


def geom_sat2_factors(geom):
    """SAT2's geometry factors from a gyaradax geometry, as defined in TGLF's tglf_geometry.f90.

    ``grad_r0 = |grad r|`` and ``gq = B_geo0 / grad_r0`` are values at the outboard midplane, with ``B_geo0`` the field
    there. ``sat_geo1 = <(B_geo0 / B)^4>`` and ``sat_geo2 = <(qrat0 / qrat)^4>``, with ``qrat = B / |grad r|``, are
    flux-surface averages, and ``bt0_bgeo0 = (F / R_maj) / B_geo0``. Midplane values are taken at s = 0 by trigonometric
    interpolation of the periodic s samples. ``gq`` is in units of gyaradax's B_ref, TGLF's is in units of B_unit.

    Args:
        geom: Geometry dict.

    Returns:
        Dict with ``grad_r0``, ``gq``, ``sat_geo1``, ``sat_geo2`` and ``bt0_bgeo0``.
    """
    lg = jnp.asarray(geom["little_g"])
    lg = lg if lg.shape[-1] == 3 else lg.T
    n = lg.shape[0]
    s = jnp.asarray(geom["sgrid"], dtype=jnp.float64) if "sgrid" in geom else -0.5 + (jnp.arange(n) + 0.5) / n
    bn = jnp.asarray(geom["bn"], dtype=jnp.float64)
    grad_r = jnp.sqrt(jnp.abs(lg[:, 2]))
    b_geo0, grad_r0, qrat0 = _midplane(bn, s), _midplane(grad_r, s), _midplane(bn / grad_r, s)
    w = jnp.asarray(geom["ints"], dtype=jnp.float64)
    w = w / jnp.sum(w)
    return {
        "grad_r0": grad_r0,
        "gq": b_geo0 / grad_r0,
        "sat_geo1": jnp.sum(w * (b_geo0 / bn) ** 4),
        "sat_geo2": jnp.sum(w * (qrat0 * grad_r / bn) ** 4),
        # F = B_t R, with R = R_maj (1 + eps) at the outboard midplane
        "bt0_bgeo0": _midplane(jnp.asarray(geom["bt_frac"], dtype=jnp.float64), s) * (1.0 + jnp.asarray(geom["eps"])),
    }


def _midplane(f, s):
    """Value at s = 0 of the trigonometric interpolant of uniform samples ``f`` at ``s``, period ``n * ds``."""
    n = f.shape[0]
    ds = s[1] - s[0]
    c = jnp.fft.fft(f) / n
    k = jnp.fft.fftfreq(n)
    arg = 2.0 * jnp.pi * k * s[0] / ds
    ph = jnp.exp(-1j * arg)
    if n % 2 == 0:
        # nyquist term as a cosine, so the interpolant is real
        ph = ph.at[n // 2].set(jnp.cos(arg[n // 2]))
    return jnp.real(jnp.sum(c * ph))


def _zonal_mixing(ky, gamma, eps, kycut=_SAT2_KYCUT, kymin=0.0):
    """TGLF get_zonal_mixing: the low-k peak of gamma/ky, quadratically refined.

    Returns (kymax, vzf, jmax). The search is capped at kycut so it cannot run
    away to electron scales, and the three-point fit around the discrete peak
    matters on coarse ky grids, which is why TGLF refines rather than taking
    the bare argmax. kymin floors the peak: TGLF switches it on with
    ALPHA_ZF < 0, which stops the lowest ky being picked as the maximum.
    """
    n = ky.shape[0]
    ratio = jnp.where(ky > eps, gamma / jnp.maximum(ky, eps), 0.0)
    nxt = jnp.concatenate([ky[1:], ky[-1:]])
    # tglf searches j = 1 .. nky-1 and falls back to the window's last point when no gamma/ky there is positive
    inwin = (nxt >= kymin) & (ky <= kycut) & (jnp.arange(n) < n - 1)
    j1 = jnp.max(jnp.where(inwin, jnp.arange(n), 0))
    pos = inwin & (ratio > 0.0)
    jmax = jnp.where(jnp.any(pos), jnp.argmax(jnp.where(pos, ratio, -jnp.inf)), j1)
    jm = jnp.clip(jmax, 1, n - 2)

    f0, f1, f2 = ratio[jm - 1], ratio[jm], ratio[jm + 1]
    k0, k2 = ky[jm - 1], ky[jm + 1]
    dky = jnp.maximum(k2 - k0, eps)
    x1 = (ky[jm] - k0) / dky
    b = (f1 - f0 * (1.0 - x1 * x1) - f2 * x1 * x1) / jnp.maximum(x1 - x1 * x1, eps)
    c = f2 - f0 - b

    def quad(x):
        return f0 + b * x + c * x * x

    xmin = jnp.where(k0 < kymin, (kymin - k0) / dky, 0.0)
    xmax = jnp.clip(-b / jnp.where(jnp.abs(c) > eps, 2.0 * c, eps), 0.0, 1.0)

    # f0 >= f1: the discrete peak is not a local maximum, fall back to f0 floored at kymin
    lo_k = jnp.where(k0 < kymin, kymin, k0)
    lo_g = jnp.where(k0 < kymin, quad(xmin) * kymin, f0 * k0)
    # xmax <= xmin: the fitted peak sits below the floor
    clamped = xmax <= xmin
    ref_k = jnp.where(clamped, jnp.where(xmin > 0.0, kymin, k0), k0 + dky * xmax)
    ref_g = jnp.where(
        clamped,
        jnp.where(xmin > 0.0, quad(xmin) * kymin, f0 * k0),
        quad(xmax) * (k0 + dky * xmax),
    )

    refine = (jmax > 0) & (jmax < j1)
    peak_ok = f0 < f1
    # unrefined peak, also floored at kymin by linear interpolation off the grid
    raw_k, raw_g = ky[jmax], gamma[jmax]
    slope = (gamma[1] - gamma[0]) / jnp.maximum(ky[1] - ky[0], eps)
    raw_g = jnp.where(raw_k < kymin, gamma[0] + slope * (kymin - ky[0]), raw_g)
    raw_k = jnp.maximum(raw_k, kymin)

    kymax = jnp.where(refine, jnp.where(peak_ok, ref_k, lo_k), raw_k)
    gammamax = jnp.where(refine, jnp.where(peak_ok, ref_g, lo_g), raw_g)
    kymax = jnp.maximum(kymax, eps)
    return kymax, gammamax / kymax, jmax


def _gamma_kymix(ky, gamma, kymax, vzf, jmax, etg_stiff, eps, cz2=_SAT2_CZ2, cky=_CKY):
    """TGLF's zonal-mixing growth rate: high-ky clamp then Lorentzian average.

    Above kymax the growth rate is clamped to gammamax plus whatever exceeds
    the zonal-flow mixing rate cz2*vzf*ky, then averaged over the high-ky
    range with weight sqcky*ky0^2/(ky0^2 + cky*(ky-ky0)^2). This is what
    flattens SAT2's spectrum above the peak; the raw gamma does not.
    """
    n = ky.shape[0]
    idx = jnp.arange(n)
    gammamax = vzf * kymax
    sqcky = jnp.sqrt(cky)

    clamped = gammamax + etg_stiff * jnp.maximum(gamma - cz2 * vzf * ky, 0.0)
    g = jnp.where(ky < kymax, gamma, clamped)

    ky0 = jnp.maximum(ky, eps)[:, None]
    ky1, ky2 = ky[None, :-1], ky[None, 1:]
    g1, g2 = g[None, :-1], g[None, 1:]

    a1 = jnp.arctan(sqcky * (ky1 / ky0 - 1.0))
    a2 = jnp.arctan(sqcky * (ky2 / ky0 - 1.0))
    mix1 = ky0 * (a2 - a1)
    delta = (g2 - g1) / jnp.maximum(ky2 - ky1, eps)
    mix2 = ky0 * mix1 + (ky0 * ky0 / (2.0 * sqcky)) * (
        jnp.log(cky * (ky2 - ky0) ** 2 + ky0 * ky0)
        - jnp.log(cky * (ky1 - ky0) ** 2 + ky0 * ky0)
    )
    terms = (g1 - ky1 * delta) * mix1 + delta * mix2
    inner = (idx[None, :-1] >= jmax + 1) & (idx[None, :-1] <= n - 2)
    gamma_ave = jnp.sum(jnp.where(inner, terms, 0.0), axis=1)

    ky_lo = jnp.take(ky, jnp.minimum(jmax + 1, n - 1))
    ky_hi = ky[-1]
    mixnorm = ky[:] * (
        jnp.arctan(sqcky * (ky_hi / jnp.maximum(ky, eps) - 1.0))
        - jnp.arctan(sqcky * (ky_lo / jnp.maximum(ky, eps) - 1.0))
    )
    mixed = gamma_ave / jnp.where(jnp.abs(mixnorm) > eps, mixnorm, eps)
    return jnp.where(idx >= jmax + 2, mixed, g)


@partial(jax.jit, static_argnames=("mask_zonal", "kx_width_model"))
def ql_flux_sat2(
    growth_rate,
    phi2,
    phi2_kxy,
    flux_kxy,
    krho,
    kxrh,
    little_g,
    ds,
    cn=1.0,
    dlnpdr=None,
    kx0_e=0.0,
    etg_stiff=1.0,
    kymin=None,
    kthnorm=1.0,
    grad_r0=1.0,
    gq=1.0,
    kx_width_model="tglf",
    gate_threshold=0.0,
    gate_sharpness=20.0,
    eps=1e-30,
    mask_zonal=True,
):
    """SAT2 flux ``Q = cn sum_ky W(ky) I(ky)`` on the full linear eigenmode.

    ``I(ky) = (1 / kymax) (12 / dlnpdr) (gamma_eff / (kx_width ky) / (1 + ay kx_hat^2))^2``.
    ``kymax`` is the quadratically refined peak of ``gamma / ky``, ``gamma_eff`` the
    growth rate clamped above ``kymax`` and Lorentzian-averaged over high ky, and
    ``kx_width`` comes from SAT2's model or from ``|phi|^2``. ``b2`` folds into
    ``cn``, and SAT2's ``sat_geo`` factor is left out.

    Args:
        growth_rate: Converged growth rate per ky, (nky,).
        phi2: ``|phi|^2`` of the eigenmode, (ns, nkx, nky).
        phi2_kxy: ``|phi|^2`` integrated over s with the ``ints`` weights, (nkx, nky).
        flux_kxy: Per-mode linear flux, (nkx, nky), from ``calculate_fluxes(..., reduce=False)``.
        krho: Binormal wavenumbers, (nky,).
        kxrh: Radial wavenumbers, (nkx,).
        little_g: Metric ``[g_zz, g_ez, g_ee]``, (3, ns).
        ds: Parallel grid spacing.
        cn: Amplitude calibration.
        dlnpdr: Pressure-gradient length (:func:`dlnpdr_tglf`); None drops ``12 / dlnpdr``.
        kx0_e: ExB spectral shift, 0 without rotation.
        etg_stiff: Weight of the growth above the zonal-mixing clamp.
        kymin: Floor of ``kymax``; TGLF's, ``0.346 grad_r0`` in k_theta rho_ref, when None.
        kthnorm: Converts ``krho`` to ``k_theta rho``.
        grad_r0: SAT2's ``grad_r0`` (:func:`geom_sat2_factors`).
        gq: SAT2's ``Gq`` (:func:`geom_sat2_factors`).
        kx_width_model: ``"tglf"`` for SAT2's model, otherwise measured from ``|phi|^2``.
        gate_threshold: Growth rate where the smooth stability gate switches on.
        gate_sharpness: Sharpness of the gate's sigmoid; None for TGLF's hard gate (the growth rate where positive).
        eps: Floor of the denominators.
        mask_zonal: Drop the ky = 0 contribution.

    Returns:
        The flux.
    """
    ghat = _gated_gamma(growth_rate, gate_threshold, gate_sharpness)
    w = _w_ky(flux_kxy, phi2_kxy, eps)
    mask = _ky_mask(krho, mask_zonal, eps)
    # the thresholds are in k_theta rho; gyaradax's krho is k_theta rho / kthnorm
    ky = jnp.abs(krho) * kthnorm

    ky_floor = _SAT2_KYMIN * grad_r0 if kymin is None else kymin
    kymax, vzf, jmax = _zonal_mixing(ky, ghat, eps, kycut=_SAT2_KYCUT * grad_r0, kymin=ky_floor)
    # zero where the growth rate is not positive, as TGLF's gammaeff
    gamma_eff = jnp.where(growth_rate > 0.0, _gamma_kymix(ky, ghat, kymax, vzf, jmax, etg_stiff, eps), 0.0)
    measure = 1.0 / kymax

    if kx_width_model == "tglf":
        kycut = _SAT2_B0 * kymax
        kx_width = jnp.where(
            ky < kycut,
            kycut / grad_r0,
            kycut / grad_r0 + _SAT2_B1 * (ky - kycut) * gq,
        )
    else:
        # measured width of |phi|^2 over all kx: follows the chain spacing, not the mode
        p_kx = phi2_kxy / jnp.maximum(jnp.sum(phi2_kxy, axis=0, keepdims=True), eps)
        kx_bar = jnp.sum(kxrh[:, None] * p_kx, axis=0)
        sig2_kx = jnp.sum((kxrh[:, None] - kx_bar[None, :]) ** 2 * p_kx, axis=0)
        kx_width = jnp.sqrt(jnp.maximum(sig2_kx, eps))

    # ExB spectral shift; kx0_e = 0 without rotation
    kx_hat = kx0_e * ky / kx_width

    denom = jnp.maximum(kx_width * ky, eps)

    cnorm = 1.0 if dlnpdr is None else 12.0 / jnp.maximum(dlnpdr, 4.0)
    intensity = (
        measure
        * cnorm
        * ((gamma_eff / denom) / (1.0 + _SAT2_AY * kx_hat**2)) ** 2
    )
    return cn * jnp.sum(w * jnp.where(intensity > 0.0, intensity, 0.0) * mask)


RULES = {
    "canonical": ql_flux,
    "sat0": ql_flux_sat0,
    "sat2": ql_flux_sat2,
}

# rules taking the pressure-gradient normalization dlnpdr
RULES_WITH_DLNPDR = ("sat2",)

# rules whose thresholds are in k_theta rho, so need kthnorm
RULES_WITH_KTHNORM = ("sat2",)

# rules averaging <k_⊥²> over the theta0 = 0 chain, so need kx_chain
RULES_WITH_KX_CHAIN = ("canonical",)


def kx_chain0(mode_label, kxrh):
    """(nkx, nky) mask of the theta0 = 0 chain: the kx modes linked to kx = 0 at each ky."""
    ixzero = jnp.argmin(jnp.abs(kxrh))
    return (mode_label == mode_label[ixzero][None, :]).astype(jnp.float64)


def ql_flux_per_species(
    rule,
    growth_rate,
    phi2,
    phi2_kxy,
    flux_kxy_sp,
    krho,
    kxrh,
    little_g,
    ds,
    **kwargs,
):
    """Per-species / per-channel QL fluxes from ONE shared saturated intensity.

    QL postulate: the saturated ``|φ|²`` amplitude is common to all species:
    species and channels differ only through their QL weights W_{s,c}(ky).
    Every rule in RULES is linear in `flux_kxy` (the flux enters only via
    ``W = Σ_kx Γ / Σ_kx |φ|²``), so evaluating the rule on each (species,
    channel) flux slice with the SAME (γ, ``|φ|²``, geometry) realizes exactly
    that decomposition, and the per-species outputs sum to the
    species-summed call by linearity.

    Args:
        rule: A RULES entry or its name (e.g. "canonical").
        growth_rate: Converged growth rate per ky, (nky,).
        phi2: ``|phi|^2`` of the eigenmode, (ns, nkx, nky).
        phi2_kxy: ``|phi|^2`` integrated over s with the ``ints`` weights, (nkx, nky).
        flux_kxy_sp: Linear flux fields, (..., nkx, nky), with any leading axes,
            e.g. the (nsp, 3, nkx, nky) ``fluxes_kxy_sp`` of kinetic runs (channels
            pflux, eflux, vflux, EM flutter included).
        krho: Binormal wavenumbers, (nky,).
        kxrh: Radial wavenumbers, (nkx,).
        little_g: Metric ``[g_zz, g_ez, g_ee]``, (3, ns).
        ds: Parallel grid spacing.
        kwargs: Keyword arguments of the rule (cn, gate, ...).

    Returns:
        Array of shape ``flux_kxy_sp.shape[:-2]``, e.g. (nsp, 3) with ``[s, 1]`` the
        heat flux and ``[s, 0]`` the particle flux of species s.
    """
    if isinstance(rule, str):
        rule = RULES[rule]
    flux_kxy_sp = jnp.asarray(flux_kxy_sp)
    lead = flux_kxy_sp.shape[:-2]
    flat = flux_kxy_sp.reshape((-1,) + flux_kxy_sp.shape[-2:])
    outs = [
        rule(growth_rate, phi2, phi2_kxy, flat[i], krho, kxrh, little_g, ds, **kwargs)
        for i in range(flat.shape[0])
    ]
    return jnp.stack(outs).reshape(lead)
