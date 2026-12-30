"""The bundled weight sets in `weights/`, one per grid preset of the linear solve.

A weight set is a JSON file keyed by rule. A record holds ``rule``, ``electrons`` ("kinetic"), ``weights`` ("kx_chain0",
the QL weights on the kx = 0 chain) and ``parameters``: for ``sat2`` the keyword arguments of
:func:`~gyaradax.quasilinear.gyx.ql_flux_gyx` (SAT2's constants ``b0``, ``b1``, ``b2``, ``b3``, ``cz2``, ``cky`` and
``dky_fit``, the k_theta rho_ref spacing of the ky grid of the fit), for ``canonical`` the amplitude ``cn``.
"""

import functools
import json
import pathlib

_DIR = pathlib.Path(__file__).parent / "weights"

# bundled weight set per grid preset
WEIGHTS = {"kinetic": _DIR / "kinetic.json", "kinetic_linear": _DIR / "kinetic_linear.json"}


def bundled(preset):
    """Path of the bundled weight set of a grid preset."""
    if preset not in WEIGHTS:
        raise ValueError(f"no bundled weight set for the grid preset {preset!r} (has {sorted(WEIGHTS)})")
    return WEIGHTS[preset]


@functools.lru_cache(maxsize=8)
def weight_set(path):
    with open(path) as f:
        return json.load(f)


def load(rule, path):
    """The record of ``rule`` (``"sat2"`` or ``"canonical"``) from the weight set at ``path``."""
    ws = weight_set(str(path))
    if rule not in ws:
        raise ValueError(f"no {rule!r} in the weight set {path} (has {sorted(ws)})")
    return ws[rule]


def parameters(cal, electrons):
    """Fitted keyword arguments of the record's rule for one electron model (``"kinetic"`` or ``"adiabatic"``)."""
    if cal["electrons"] != electrons:
        raise ValueError(f"the {cal['rule']!r} record is fitted on {cal['electrons']} electrons, not {electrons}")
    return dict(cal["parameters"])


def save(records, path):
    with open(path, "w") as f:
        json.dump(records, f, indent=1)
        f.write("\n")
