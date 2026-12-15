"""Config builders and equivalence checks for external input decks."""

import math

import numpy as np

PHYSICS = (
    "species",
    "adiabatic",
    "te_ad",
    "ne_ad",
    "model",
    "q",
    "shat",
    "eps",
    "beta",
    "betaprime",
    "gradp_type",
    "nlapar",
    "nlbpar",
    "krhomax",
    "nky",
    "non_linear",
)


def _cfg(model="miller", adiabatic=True, **over):
    phys = {"rlt": 6.9, "rln": 2.2, "mas": 1.0, "tmp": 1.0, "de": 1.0, "signz": 1.0}
    if not adiabatic:
        phys = {
            "rlt": [6.9, 6.9],
            "rln": [2.2, 2.2],
            "mas": [1.0, 2.7244e-4],
            "tmp": [1.0, 1.0],
            "de": [1.0, 1.0],
            "signz": [1.0, -1.0],
        }
    cfg = {
        "run": {"name": "t"},
        "solver": {"dt": 0.01, "n_steps": 2000, "naverage": 40, "non_linear": False},
        "physics": phys,
        "geometry": {"geometry_model": model, "q": 1.4, "shat": 0.8, "eps": 0.18},
        "grid": {
            "nvpar": 32,
            "nmu": 8,
            "ns": 48,
            "nkx": 1,
            "nky": 2,
            "krhomax": 0.3,
            "ikxspace": 1,
            "nperiod": 2,
            "vpar_max": 3.0,
            "adiabatic_electrons": adiabatic,
        },
    }
    for sec, vals in over.items():
        cfg.setdefault(sec, {}).update(vals)
    return cfg


def _same(a, b, fields=PHYSICS, rtol=1e-9):
    for f in fields:
        x, y = getattr(a, f), getattr(b, f)
        if f == "species":
            assert len(x) == len(y)
            for sx, sy in zip(x, y):
                np.testing.assert_allclose(
                    np.array(list(vars(sx).values())),
                    np.array(list(vars(sy).values())),
                    rtol=rtol,
                    atol=1e-12,
                    err_msg=f,
                )
        elif isinstance(x, float):
            assert math.isclose(x, y, rel_tol=rtol, abs_tol=1e-12), (f, x, y)
        else:
            assert x == y, (f, x, y)
    for k, v in a.miller().items():
        assert math.isclose(v, b.miller()[k], rel_tol=rtol, abs_tol=1e-12), k


SHAPED = {
    "geometry": {
        "kappa": 1.6,
        "delta": 0.3,
        "skappa": 0.2,
        "sdelta": 0.35,
        "dRmil": -0.15,
        "gradp_type": "beta_prime",
    },
    "physics": {"beta": 0.004, "betaprime": -0.15},
    "solver": {"nlapar": True},
}
