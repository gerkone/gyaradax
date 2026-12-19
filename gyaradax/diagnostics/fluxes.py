"""Flux-surface-averaged transport fluxes (electrostatic and magnetic flutter)."""

from functools import partial
from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from einops import rearrange

from gyaradax.core.params import GKParams
from gyaradax.core.state import GKPre, GeometryTensors
from gyaradax.operators.fields import _compute_fields, g_to_f
from gyaradax.operators.poisson import calculate_phi, geom_tensors
from gyaradax.operators.prepare.species import species_geometry


@partial(jax.jit, static_argnames=("reduce",))
def calculate_fluxes(
    geom: GeometryTensors,
    df: jnp.ndarray,
    phi: jnp.ndarray,
    reduce: bool = True,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Particle, heat and momentum flux of one species.

    Args:
        geom: :func:`~gyaradax.operators.poisson.geom_tensors` result of the species.
        df: Distribution, (nvpar, nmu, ns, nkx, nky).
        phi: Potential, (ns, nkx, nky).
        reduce: Sum over (kx, ky). With False the per-mode flux fields are returned,
            e.g. for quasilinear weights ``Γ(kx, ky) / |φ(kx, ky)|²``.

    Returns:
        ``(pflux, eflux, vflux)``, scalars or (nkx, nky) fields.
    """
    bn, bt_frac, parseval = geom.bn, geom.bt_frac, geom.parseval
    rfun, efun, d2X, signB = geom.rfun, geom.efun, geom.d2X, geom.signB
    ints, intvp, intmu = geom.ints, geom.intvp, geom.intmu
    vpgr, mugr, krho = geom.vpgr, geom.mugr, geom.krho
    bessel = geom.bessel

    phi_expanded = rearrange(phi, "s x y -> 1 1 1 s x y")
    phi_gyro = bessel * phi_expanded

    dum = parseval * ints * (efun * krho) * df
    dum1 = dum * jnp.conj(phi_gyro)
    dum2 = dum1 * bn
    d3v = d2X * intmu * bn * intvp

    pflux = d3v * jnp.imag(dum1)
    eflux = d3v * (vpgr**2 * jnp.imag(dum1) + 2 * mugr * jnp.imag(dum2))
    vflux = d3v * (jnp.imag(dum1) * vpgr * rfun * bt_frac * signB)

    # flux-surface average (sum(ints) = 1 for nperiod=1)
    fsa = jnp.sum(ints)

    if reduce:
        return jnp.sum(pflux) / fsa, jnp.sum(eflux) / fsa, jnp.sum(vflux) / fsa

    # per-(kx, ky) flux fields: sum over everything except the last two axes.
    # the integrand can pick up an extra singleton leading axis from the
    # rearrange(phi, "s x y -> 1 1 1 s x y") above, so we compute the axis
    # tuple dynamically rather than hardcoding (0, 1, 2).
    axes = tuple(range(pflux.ndim - 2))
    return (
        jnp.sum(pflux, axis=axes) / fsa,
        jnp.sum(eflux, axis=axes) / fsa,
        jnp.sum(vflux, axis=axes) / fsa,
    )


def calculate_fluxes_kinetic(
    geometry: Dict[str, jnp.ndarray],
    df: jnp.ndarray,
    phi: jnp.ndarray,
    reduce: bool = True,
    *,
    pre: Optional[GKPre] = None,
) -> jnp.ndarray:
    """Particle, heat and momentum flux of every species.

    Args:
        geometry: Geometry dict with per-species arrays.
        df: Distribution, (nsp, nvpar, nmu, ns, nkx, nky).
        phi: Potential, (ns, nkx, nky).
        reduce: Sum over (kx, ky).
        pre: Precomputed coefficients supplying each species' J0.

    Returns:
        (nsp, 3), or (nsp, 3, nkx, nky) without ``reduce``; columns pflux, eflux, vflux.
    """

    def flux(f, species, bessel):
        gt = geom_tensors({**geometry, **species}, bessel=None if bessel is None else bessel[None])
        return jnp.stack(calculate_fluxes(gt, f, phi, reduce=reduce))

    # keep species batched through the velocity reduction
    bessel = pre.species.bessel if pre is not None else None
    return jax.vmap(flux)(df, _flux_species(geometry, df.shape[0]), bessel)


def _flux_species(geometry, nsp):
    return {
        key: jnp.broadcast_to(jnp.asarray(geometry[key]).reshape(-1), (nsp,))
        for key in ("mas", "tmp", "de", "signz", "vthrat")
    }


def calculate_em_fluxes(
    geometry: Dict[str, jnp.ndarray],
    df: jnp.ndarray,
    apar: Optional[jnp.ndarray],
    params: GKParams,
    bpar: Optional[jnp.ndarray] = None,
    pre: Optional[GKPre] = None,
    reduce: bool = True,
) -> Any:
    """Electromagnetic (flutter) fluxes of A_par and B_par.

    The EM parts of GKW's generalised-potential flux ``f conj(chi)``
    (``diagnos_fluxes_vspace.F90``): A_par couples through ``-2 vthrat vpar J0 A_par``,
    B_par through ``2 mu T / Z J1hat B_par``.

    Args:
        geometry: Geometry dict.
        df: Distribution f, 5D or 6D.
        apar: A_par, (ns, nkx, nky), or None.
        params: Run parameters.
        bpar: B_par, (ns, nkx, nky), or None (kinetic runs only).
        pre: Precomputed coefficients, required for B_parallel flux.
        reduce: Sum over (kx, ky).

    Returns:
        ``(em_pflux, em_eflux, em_vflux)`` for 5D, (nsp, 3) for 6D; per (kx, ky)
        without ``reduce``.
    """
    if df.ndim not in (5, 6):
        raise ValueError("calculate_em_fluxes expects a 5D or 6D distribution")
    if apar is None and bpar is None:
        shape = () if reduce else df.shape[-2:]
        if df.ndim == 6:
            return jnp.zeros((df.shape[0], 3, *shape), dtype=jnp.float64)
        return (jnp.zeros(shape, dtype=jnp.float64),) * 3

    ints = jnp.asarray(geometry["ints"], dtype=jnp.float64)
    fsa = jnp.sum(ints)

    if df.ndim == 5:
        if bpar is not None:
            raise NotImplementedError(
                "calculate_em_fluxes: the 5D (adiabatic) branch implements the "
                "A_par flutter flux only; the B_par compressional flux is "
                "implemented in the 6D kinetic branch. Passing bpar here would "
                "silently drop it."
            )
        parseval = jnp.asarray(geometry["parseval"], dtype=jnp.float64)
        intvp = jnp.asarray(geometry["intvp"], dtype=jnp.float64)
        intmu = jnp.asarray(geometry["intmu"], dtype=jnp.float64)
        vpgr = jnp.asarray(geometry["vpgr"], dtype=jnp.float64)
        mugr = jnp.asarray(geometry["mugr"], dtype=jnp.float64)
        bn = jnp.asarray(geometry["bn"], dtype=jnp.float64)
        efun = jnp.asarray(geometry["efun"], dtype=jnp.float64)
        krho = jnp.asarray(geometry["krho"], dtype=jnp.float64)
        rfun = jnp.asarray(geometry["rfun"], dtype=jnp.float64)
        bt_frac = jnp.asarray(geometry["bt_frac"], dtype=jnp.float64)
        signB = jnp.asarray(geometry["signB"], dtype=jnp.float64)
        d2X = jnp.asarray(geometry.get("d2X", 1.0), dtype=jnp.float64)

        if pre is not None:
            bessel = jnp.asarray(pre.species.bessel, dtype=jnp.float64)
        else:
            bessel = geom_tensors(geometry, params=params).bessel[0]

        vthrat_val = jnp.asarray(params.physics.vthrat, dtype=jnp.float64).reshape(())
        vpgr_b = vpgr.reshape(-1, 1, 1, 1, 1)
        mugr_b = mugr.reshape(1, -1, 1, 1, 1)
        bn_b = bn.reshape(1, 1, -1, 1, 1)
        ints_b = ints.reshape(1, 1, -1, 1, 1)
        parseval_b = parseval.reshape(1, 1, 1, 1, -1)
        efun_b = efun.reshape(1, 1, -1, 1, 1)
        krho_b = krho.reshape(1, 1, 1, 1, -1)
        intvp_b = intvp.reshape(-1, 1, 1, 1, 1)
        intmu_b = intmu.reshape(1, -1, 1, 1, 1)
        rfun_b = rfun.reshape(1, 1, -1, 1, 1)
        bt_frac_b = bt_frac.reshape(1, 1, -1, 1, 1)

        d3v = d2X * intmu_b * bn_b * intvp_b
        dum = parseval_b * ints_b * (efun_b * krho_b) * df

        # integrand shape (nvpar, nmu, ns, nkx, nky); axes (0,1,2) are velocity-space + s.
        # reduce=True sums everything (scalar); reduce=False keeps (kx, ky).
        sum_axes = (0, 1, 2, 3, 4) if reduce else (0, 1, 2)
        # With compression excluded, the only active channel is flutter.
        dum_a = -2.0 * vthrat_val * vpgr_b * dum * jnp.conj(bessel * apar)
        em_pflux = jnp.sum(d3v * jnp.imag(dum_a), axis=sum_axes)
        em_eflux = jnp.sum(
            d3v * (vpgr_b**2 + 2 * mugr_b * bn_b) * jnp.imag(dum_a), axis=sum_axes
        )
        em_vflux = jnp.sum(
            d3v * (jnp.imag(dum_a) * vpgr_b * rfun_b * bt_frac_b * signB), axis=sum_axes
        )
        return em_pflux / fsa, em_eflux / fsa, em_vflux / fsa

    else:
        if bpar is not None and (pre is None or pre.fields.bpar_chi_factor is None):
            raise ValueError("B_parallel flux requires precomputed compression coefficients")

        def flux(f, species, bessel, bpar_chi):
            gt = geom_tensors(
                {**geometry, **species}, bessel=None if bessel is None else bessel[None]
            )
            d3v = gt.d2X * gt.intmu * gt.bn * gt.intvp
            dum = gt.parseval * gt.ints * (gt.efun * gt.krho) * f
            axes = tuple(range(dum.ndim if reduce else dum.ndim - 2))

            def moments(x):
                value = jnp.imag(x)
                energy = gt.vpgr**2 * value + 2 * gt.mugr * gt.bn * value
                momentum = value * gt.vpgr * gt.rfun * gt.bt_frac * gt.signB
                return jnp.stack([jnp.sum(d3v * m, axis=axes) for m in (value, energy, momentum)])

            result = 0
            if apar is not None:
                flutter = -2.0 * species["vthrat"] * gt.vpgr * dum * jnp.conj(gt.bessel * apar)
                result = moments(flutter)
            if bpar is not None:
                result = result + moments(dum * bpar_chi * jnp.conj(bpar))
            return result / fsa

        species = _flux_species(species_geometry(geometry, params), df.shape[0])
        bessel = pre.species.bessel if pre is not None else None
        bpar_chi = pre.fields.bpar_chi_factor if bpar is not None else None
        return jax.vmap(flux)(df, species, bessel, bpar_chi)


def get_integrals(
    df: jnp.ndarray,
    geometry: Dict[str, jnp.ndarray],
    params: Any = None,
    pre: Optional[GKPre] = None,
) -> Tuple[jnp.ndarray, Any]:
    """Potential and fluxes of a distribution.

    Args:
        df: Distribution f, 5D (adiabatic) or 6D (kinetic).
        geometry: Geometry dict.
        params: Run parameters.
        pre: Precomputed coefficients, including the coupled response when B_parallel is active.

    Returns:
        ``(phi, fluxes)``: fluxes are ``(pflux, eflux, vflux)`` for adiabatic
        electrons and an (nsp, 3) array for kinetic ones.
    """
    if df.ndim not in (5, 6):
        raise ValueError("get_integrals expects a 5D or 6D distribution")
    if params is not None and params.physics.adiabatic_electrons != (df.ndim == 5):
        raise ValueError("Distribution rank does not match the electron model")
    if df.ndim == 6:
        phi = calculate_phi(geometry, df, params=params, pre=pre)
        fluxes = calculate_fluxes_kinetic(geometry, df, phi, pre=pre)
    else:
        gt = pre.geom_tensors if pre is not None else geom_tensors(geometry, params=params)
        if params is not None and params.constrained_origin:
            phi = calculate_phi(geometry, df, params=params, pre=pre)
        else:
            phi = calculate_phi(gt, df, params=params)
        fluxes = calculate_fluxes(gt, df, phi)

    return phi, fluxes


def state_integrals(df, geometry, params, pre):
    """Report phi and electrostatic fluxes from the evolved state at any block boundary."""
    if params.physics.nlapar:
        _, apar, _ = _compute_fields(df, geometry, params, pre)
        df = g_to_f(df, apar, params, pre)
    return get_integrals(df, geometry, params, pre)


def _compute_em_fluxes_arr(df, geometry, params, pre, fluxes_shape):
    """Sum the enabled magnetic channels using the physical distribution."""
    if not (params.physics.nlapar or params.physics.nlbpar):
        return np.zeros(fluxes_shape, dtype=np.float64)
    _, apar, bpar = _compute_fields(df, geometry, params, pre)
    f = g_to_f(df, apar, params, pre)
    fluxes = calculate_em_fluxes(geometry, f, apar, params=params, bpar=bpar, pre=pre)
    return np.asarray(fluxes, dtype=np.float64).reshape(fluxes_shape)
