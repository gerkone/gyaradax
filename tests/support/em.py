"""Canonical electromagnetic inputs shared by operator and cross-code tests."""

from pathlib import Path

from gyaradax.core.params import gkparams_from_input_and_geometry
from gyaradax.geometry import compute_geometry_from_input
from gyaradax.io.gkw import parse_input_dat

_DATA = Path(__file__).resolve().parents[1] / "data"
GKW_CASES_DIR = _DATA / "gkw_cases"
TEMPLATES = _DATA / "em_validation" / "templates"
_INPUTS = {
    "em_bpar_waltz": "waltz_bpar_linear.input.dat",
    "em_adiabat_apar": "em_adiabat_apar.input.dat",
    "em_cbc_apar": "em_cbc_apar.input.dat",
}


def em_case(name):
    """Build JAX coefficients' inputs from the tracked template."""
    path = str(TEMPLATES / _INPUTS[name])
    geometry = compute_geometry_from_input(path)
    deck = parse_input_dat(path)
    if name == "em_adiabat_apar":
        # The tracked reference evolves two ions. The 5D field and flux
        # checks use its main ion and the same adiabatic electron response.
        deck["gridsize"]["number_of_species"] = 1
    return geometry, gkparams_from_input_and_geometry(
        deck, geometry, backend="jax", parallel_closure="native"
    )
