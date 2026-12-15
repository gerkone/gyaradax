"""Load gyaradax.core.runtime_config without importing the gyaradax package."""

from __future__ import annotations

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Callable, cast

_RUNTIME_CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "gyaradax" / "core" / "runtime_config.py"
)
_SPEC = spec_from_file_location("_gyaradax_runtime_config", _RUNTIME_CONFIG_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"could not load runtime config from {_RUNTIME_CONFIG_PATH}")
_MODULE = module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

configure_runtime_env = cast(Callable[..., None], getattr(_MODULE, "configure_runtime_env"))


def runtime_parser(*, default_device=-1, multi_device=False):
    """Apply runtime flags before JAX import and reuse them in the command parser."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument(
        "--device", type=int, default=default_device, help="CUDA index, -1 keeps current visibility"
    )
    if multi_device:
        parser.add_argument(
            "--device-list", help="Comma-separated CUDA indices, overrides --device"
        )
        parser.add_argument("--preallocate", choices=("true", "false"), default="false")
    options, _ = parser.parse_known_args()
    configure_runtime_env(**vars(options))
    return parser


COMPONENT_CONFIG = "configs/adiabatic/nonlinear/itg_high_shear.yaml"


def component_parser(*, baseline=False):
    """Common options for standalone components and the benchmark runner."""
    parser = runtime_parser(default_device=1)
    parser.add_argument("--config", default=COMPONENT_CONFIG)
    if not baseline:
        parser.add_argument("--mp", action="store_true", help="Enable mixed precision")
    return parser
