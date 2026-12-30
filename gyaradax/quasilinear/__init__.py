"""Quasilinear transport: saturation rules, the single-point linear solve and the weight sets.

  rules            the saturation rules (canonical, sat0) and SAT2's building blocks
  gyx              sat2: TGLF's SAT2 on the linear spectra, with the constants of a weight-set record
  point_eval       linear solve + rule at one operating point, the entry point the TORAX
                   plugin calls; nl_at_point for the nonlinear ground truth
  linear_pipeline  QL inputs from a GKW run directory
  calibration      bundled weight sets (weights/*.json), one per grid preset: load and save
"""

from . import calibration
from .gyx import ql_flux_gyx, sat2_intensity
from .linear_pipeline import linear_from_fds
from .point_eval import nl_at_point, ql_at_point
from .rules import (
    RULES,
    RULES_WITH_DLNPDR,
    RULES_WITH_KTHNORM,
    dlnpdr_tglf,
    geom_sat2_factors,
    k_perp_eff_squared,
    k_perp_squared,
    ql_flux,
    ql_flux_per_species,
    ql_flux_sat0,
    ql_flux_sat2,
)

__all__ = [
    "calibration",
    "ql_flux_gyx",
    "sat2_intensity",
    "RULES",
    "RULES_WITH_DLNPDR",
    "RULES_WITH_KTHNORM",
    "ql_flux",
    "ql_flux_sat0",
    "ql_flux_sat2",
    "ql_flux_per_species",
    "dlnpdr_tglf",
    "geom_sat2_factors",
    "k_perp_squared",
    "k_perp_eff_squared",
    "ql_at_point",
    "nl_at_point",
    "linear_from_fds",
]
