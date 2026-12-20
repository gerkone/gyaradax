"""QL inputs from a GKW run directory (`linear_from_fds`) and the spectra harvest of one linear run."""

import os

import jax.numpy as jnp

from gyaradax.io.gkw import load_gkw_table, run_inputs


def _linear_spectra(geom, dg, phi, growth_rate, params, pre, apar, bpar):
    """Saturation inputs and per-mode fluxes for a solver state or GKW dump."""
    from gyaradax.diagnostics.fluxes import (
        calculate_em_fluxes,
        calculate_fluxes,
        calculate_fluxes_kinetic,
    )
    from gyaradax.operators.fields import g_to_f
    from gyaradax.operators.prepare.species import species_geometry

    df = g_to_f(dg, apar, params, pre)
    kinetic = not params.physics.adiabatic_electrons
    if kinetic:
        flux = calculate_fluxes_kinetic(
            species_geometry(geom, params), df, phi, reduce=False, pre=pre
        )
    else:
        flux = calculate_fluxes(pre.geom_tensors, df, phi, reduce=False)

    flutter = None
    if apar is not None or bpar is not None:
        flutter = calculate_em_fluxes(geom, df, apar, params, bpar, pre, reduce=False)
        if kinetic:
            flux = flux + flutter
        else:
            flux = tuple(es + em for es, em in zip(flux, flutter, strict=True))

    ints = jnp.asarray(geom["ints"])
    phi2 = jnp.abs(phi) ** 2
    lg = jnp.asarray(geom["little_g"])
    spec = dict(
        growth_rate=growth_rate,
        phi2=phi2,
        phi2_kxy=jnp.sum(phi2 * ints[:, None, None], axis=0),
        krho=jnp.asarray(geom["krho"], dtype=jnp.float64),
        kxrh=jnp.asarray(geom["kxrh"], dtype=jnp.float64),
        little_g=lg.T if lg.shape[0] != 3 else lg,
        ds=jnp.mean(ints),
    )
    return spec, flux, flutter


def linear_from_fds(gkw_dir, dump="FDS"):
    """QL inputs from a distribution dump of a GKW run, without time stepping.

    The electron model comes from ``input.dat``, the EM fields from ``nlapar`` /
    ``nlbpar``, and the growth rates from ``growth.dat``.

    Args:
        gkw_dir: GKW run directory.
        dump: Dump file to read, GKW's final state ``FDS`` by default.

    Returns:
        Dict of the QL inputs (growth rates, spectra, per-mode fluxes, geometry).
    """
    from gyaradax.io.gkw import load_gkw_dump
    from gyaradax.operators.fields import _compute_fields
    from gyaradax.operators.precompute import stage_coefficients
    from gyaradax.sharding import grid_shape_from

    geometry, params, _ = run_inputs(gkw_dir, disable_per_ky_norm=True)
    grid = grid_shape_from(params, geometry)
    df, _ = load_gkw_dump(os.path.join(gkw_dir, dump), grid[1:], n_species=grid.nsp)
    df = df.reshape(grid.distribution_shape(kinetic=not params.physics.adiabatic_electrons))

    pre = stage_coefficients(geometry, params)
    phi, apar, bpar = _compute_fields(df, geometry, params, pre)

    # converged γ from growth.dat last row
    growth = load_gkw_table(os.path.join(gkw_dir, "growth.dat"))
    gamma = growth[-1]
    if gamma.shape[0] == grid.nky + 1:
        gamma = gamma[1:]
    gamma = jnp.asarray(gamma)

    out, flux, flutter = _linear_spectra(geometry, df, phi, gamma, params, pre, apar, bpar)
    kinetic = not params.physics.adiabatic_electrons
    if kinetic:
        out["fluxes_kxy_sp"] = flux
        flux = jnp.sum(flux, axis=0)
        if flutter is not None:
            flutter = jnp.sum(flutter, axis=0)
    if flutter is None:
        flutter = (jnp.zeros_like(flux[0]),) * 3
    out["pflux_kxy"], out["eflux_kxy"], out["vflux_kxy"] = flux
    out["em_pflux_kxy"], out["em_eflux_kxy"], out["em_vflux_kxy"] = flutter
    out.update(is_kinetic=kinetic, df=df, params=params, phi=phi)
    if apar is not None:
        out["apar"] = apar
    if bpar is not None:
        out["bpar"] = bpar
    return out
