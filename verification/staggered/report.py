"""Shared report metadata and numerical JSON values."""

import json

import jax
import numpy as np

from gyaradax.diagnostics.telemetry import _git_revision


def provenance():
    return {
        "operator": "staggered",
        "velocity_basis": "nodal",
        "revision": _git_revision(),
        "device": jax.devices()[0].device_kind,
        "jax": jax.__version__,
        "precision": "fp64",
    }


def encode(value):
    if isinstance(value, complex):
        return [value.real, value.imag]
    if isinstance(value, (np.ndarray, np.generic, jax.Array)):
        return value.tolist()
    raise TypeError(type(value).__name__)


def write_case(directory, label, result):
    """Write all check outcomes, including unresolved cases, before returning success."""
    path = directory / f"{label}.json"
    path.write_text(json.dumps(result, default=encode, allow_nan=False) + "\n")
    print(path, result["status"], result.get("reason", ""), flush=True)
    return result["status"] in ("pass", "diagnostic")
