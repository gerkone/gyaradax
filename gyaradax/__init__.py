"""gyaradax: local flux-tube gyrokinetics in JAX.

Importing the package enables JAX 64-bit mode; the names in ``__all__`` are
imported lazily on first use.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from gyaradax.core.jax_config import enable_x64

enable_x64()

__all__ = [
    "GKParams",
    "GKPre",
    "default_state",
    "gksolve",
    "gkstep_single",
    "gksimulate",
    "gk_init",
    "prepare_solver",
    "gk_run",
    "gk_from_config",
    "gk_from_gkw_dir",
    "init_f",
    "load_config",
    "gkparams_from_config",
    "gkparams_from_input_and_geometry",
    "compute_geometry_from_input",
    "geometry_from_geom_dat_and_input",
    "load_geometry",
    "compute_geometry",
    "get_integrals",
    "load_gkw_dump",
    "eigensolve",
    "eigensolve_ky_spectrum",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "GKParams": ("gyaradax.core.params", "GKParams"),
    "load_config": ("gyaradax.core.params", "load_config"),
    "gkparams_from_config": ("gyaradax.core.params", "gkparams_from_config"),
    "gkparams_from_input_and_geometry": (
        "gyaradax.core.params",
        "gkparams_from_input_and_geometry",
    ),
    "GKPre": ("gyaradax.core.state", "GKPre"),
    "default_state": ("gyaradax.solver.rk4", "default_state"),
    "gksolve": ("gyaradax.solver.rk4", "gksolve"),
    "gkstep_single": ("gyaradax.solver.rk4", "gkstep_single"),
    "init_f": ("gyaradax.solver.initialization", "init_f"),
    "gksimulate": ("gyaradax.solver.driver", "gksimulate"),
    "gk_init": ("gyaradax.solver.prepare", "gk_init"),
    "prepare_solver": ("gyaradax.solver.prepare", "prepare_solver"),
    "gk_run": ("gyaradax.solver.driver", "gk_run"),
    "gk_from_config": ("gyaradax.solver.driver", "gk_from_config"),
    "gk_from_gkw_dir": ("gyaradax.solver.driver", "gk_from_gkw_dir"),
    "compute_geometry": ("gyaradax.geometry", "compute_geometry"),
    "compute_geometry_from_input": ("gyaradax.geometry", "compute_geometry_from_input"),
    "geometry_from_geom_dat_and_input": (
        "gyaradax.geometry",
        "geometry_from_geom_dat_and_input",
    ),
    "get_integrals": ("gyaradax.diagnostics.fluxes", "get_integrals"),
    "load_geometry": ("gyaradax.io.gkw", "load_geometry"),
    "load_gkw_dump": ("gyaradax.io.gkw", "load_gkw_dump"),
    "eigensolve": ("gyaradax.solver.eigenvalue", "eigensolve"),
    "eigensolve_ky_spectrum": ("gyaradax.solver.eigenvalue", "eigensolve_ky_spectrum"),
}


def __getattr__(name: str) -> Any:
    """Lazily resolve top-level convenience exports."""
    try:
        module_name, attr_name = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return module attributes including lazy convenience exports."""
    return sorted(set(globals()) | set(__all__))
