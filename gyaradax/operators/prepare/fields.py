"""Field responses for native and summation-by-parts closures."""

from dataclasses import replace

import jax.numpy as jnp

from gyaradax.core.config import SBP
from gyaradax.core.constants import EPS
from gyaradax.core.state import FieldCoefficients
from gyaradax.operators.ampere import apar_response, precompute_bpar
from gyaradax.operators.poisson import (
    ADIABATIC_VP_FLOOR,
    geom_tensors,
    precompute_phi_adiabatic,
    precompute_phi_kinetic,
)
from gyaradax.operators.prepare.species import SpeciesLayout, species_geometry


def field_coefficients(geometry, params, layout: SpeciesLayout, sp):
    """Prepare Poisson or the coupled magnetic solve, and optional Ampere response."""
    out = {}
    # SBP applies the even field rows to a shared integral over v_parallel.
    # Build only the remaining mu weights, including for the coupled B solve.
    unit_vp = None
    if isinstance(params.numerics.parallel, SBP):
        vp = jnp.asarray(geometry["intvp"]).reshape(-1, 1, 1, 1, 1)
        floor = ADIABATIC_VP_FLOOR if params.physics.adiabatic_electrons else EPS
        out["field_vp"] = vp if params.physics.nlbpar else jnp.where(abs(vp) < floor, 0, vp)
        unit_vp = jnp.ones(1, dtype=vp.dtype)

    match layout:
        case SpeciesLayout.KINETIC:
            tensors = None
            geom_sp = species_geometry(geometry, params)
            if unit_vp is not None:
                geom_sp["intvp"] = unit_vp
            if params.physics.nlbpar:
                out.update(precompute_bpar(geom_sp, params, sp.bessel))
            else:
                out["phi_weight"], out["phi_diag"] = precompute_phi_kinetic(geom_sp)
        case SpeciesLayout.ADIABATIC:
            tensors = geom_tensors(geometry, params=params)
            field_tensors = (
                replace(tensors, intvp=unit_vp.reshape((1,) * 6))
                if unit_vp is not None
                else tensors
            )
            (
                out["phi_weight"],
                out["phi_corr_weight"],
                out["phi_tmp"],
                out["phi_de"],
                out["phi_tmp_e"],
                out["phi_de_e"],
                out["phi_signz"],
                out["phi_gamma"],
                out["phi_ints"],
                out["phi_has_zonal"],
                out["phi_ixzero"],
                out["phi_iyzero"],
            ) = precompute_phi_adiabatic(field_tensors)

    if unit_vp is not None:
        out["phi_mu_weight"] = out.pop("phi_weight")
        if params.physics.nlbpar:
            out["bpar_mu_weight"] = out.pop("bpar_weight")

    if params.physics.nlapar:
        out.update(apar_response(geometry, params, sp.bessel, sp.fmaxwl))

    return FieldCoefficients(**out), tensors
