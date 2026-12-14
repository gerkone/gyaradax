"""Canonical electromagnetic inputs shared by operator and cross-code tests."""

from pathlib import Path

from gyaradax.core.params import gkparams_from_input_and_geometry
from gyaradax.geometry import compute_geometry_from_input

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
    return geometry, gkparams_from_input_and_geometry(path, geometry, backend="jax")
