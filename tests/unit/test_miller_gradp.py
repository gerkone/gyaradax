"""Miller pressure gradient (gradp, gradp_type) from YAML configs."""

import math
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.geometry import (
    compute_geometry,
    compute_geometry_from_config,
    geometry_from_geom_dat_and_input,
    geometry_spec_from_config,
    geometry_spec_from_input_dat,
    get_geometry_model,
)
from tests.support.cases import rel_max

SHAPE = dict(kappa=1.6, delta=0.3, skappa=0.15, sdelta=0.25 / math.sqrt(1 - 0.3**2), dRmil=-0.15)
SURFACE = dict(q=2.0, shat=1.0, eps=0.5 / 3.0)
GRID = dict(ns=16, nkx=5, nky=3, nvpar=8, nmu=4, nperiod=1, krhomax=0.6, ikxspace=2)
KEYS = ("bn", "ffun", "gfun", "little_g", "dfun", "efun", "hfun", "ifun", "kthnorm", "krho", "kxrh")

def _config(physics=None, **geometry):
    geo = {"geometry_model": "miller", **SURFACE, **SHAPE, **geometry}
    return {"geometry": geo, "physics": physics or {}, "grid": dict(GRID)}


def _direct(**extra):
    return compute_geometry(**SURFACE, **GRID, geom_type="miller", **SHAPE, **extra)


def _assert_same(a, b, exact=True):
    for k in KEYS:
        if exact:
            assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k
        else:
            np.testing.assert_allclose(
                np.asarray(a[k]), np.asarray(b[k]), rtol=1e-11, atol=1e-13, err_msg=k
            )


def test_reference_geometry_ignores_unmapped_miller_pressure(tmp_path):
    source = Path(__file__).parents[1] / "data/gkw_cases/geometry_parity/miller"
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "geom.dat").write_bytes((source / "geom.dat").read_bytes())
    path = tmp_path / "input.dat"
    deck = (source / "input.dat").read_text()
    path.write_text(deck)
    expected = geometry_from_geom_dat_and_input(path)
    path.write_text(deck.replace("&geom", "&geom\n    gradp_type = 'unmapped'"))
    _assert_same(expected, geometry_from_geom_dat_and_input(path))
    with pytest.raises(NotImplementedError, match="gradp_type"):
        geometry_spec_from_input_dat(path)


def test_absent_or_zero_gradp_keeps_geometry_bitwise():
    spec = geometry_spec_from_config(_config())
    assert "gradp" not in spec.model_params and "gradp_type" not in spec.model_params
    base = compute_geometry_from_config(_config())
    _assert_same(base, _direct())
    _assert_same(base, compute_geometry_from_config(_config(gradp=0.0, gradp_type="alpha")))


def test_beta_prime_reads_physics_betaprime():
    cfg = _config(physics={"betaprime": -0.3}, gradp_type="beta_prime")
    spec = geometry_spec_from_config(cfg)
    assert (
        spec.model_params["gradp"] == -0.3 and spec.model_params["gradp_type"] == "beta_prime_input"
    )
    geom = compute_geometry_from_config(cfg)
    _assert_same(geom, _direct(gradp=-0.3, gradp_type="beta_prime_input"))
    assert rel_max(geom["dfun"], _direct()["dfun"]) > 1e-2


@pytest.mark.parametrize(
    "geometry, match",
    [
        ({"gradp": -0.1}, "needs gradp_type"),
        ({"gradp_type": "alpha"}, "needs gradp"),
        ({"gradp_type": "pprime"}, "needs gradp"),
        ({"gradp_type": "beta_prime"}, "needs physics.betaprime"),
        ({"gradp_type": "rota"}, "not one of"),
        ({"gradp": -0.1, "gradp_type": "beta_prime"}, "drop gradp"),
    ],
)
def test_gradp_config_errors(geometry, match):
    with pytest.raises(ValueError, match=match):
        geometry_spec_from_config(_config(**geometry))


def test_gradp_types_describe_one_equilibrium():
    bp = -0.3
    dpfdpsi = float(
        get_geometry_model("miller").continuous_geometry(
            sgrid=jnp.zeros(1), nperiod=1, signB=1.0, signJ=1.0, model_params=SHAPE, **SURFACE
        )["dpfdpsi"]
    )
    ref = _direct(gradp=bp, gradp_type="beta_prime_input")
    _assert_same(ref, _direct(gradp=bp / (2.0 * dpfdpsi), gradp_type="pprime"), exact=False)
    _assert_same(
        ref,
        _direct(gradp=-bp * SURFACE["eps"] ** 2 / (2.0 * dpfdpsi**2), gradp_type="alpha_mhd"),
        exact=False,
    )


def test_non_miller_pressure_gradient_warns():
    with pytest.warns(UserWarning, match="only to Miller geometry"):
        spec = geometry_spec_from_config(_config(geometry_model="circ", gradp=-0.3))
    assert "gradp" not in spec.model_params
