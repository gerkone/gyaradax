"""Tests of gyaradax.interop: decks, round trips, units and readers of GKW, CGYRO, GENE and GX.

With ``GYX_TEST_PYRO=1``, pyrokinetics (Patel et al., JOSS 9, 5866 (2024),
doi:10.21105/joss.05866) reads the written decks as an independent check.
"""

import math
import os

import numpy as np
import pytest

from gyaradax.interop import GKW, Reference, case_from_config, cgyro, config_from_case, convert, gene, gkw, gx, surface
from gyaradax.interop.case import Species
from gyaradax.interop.quantities import Integrated

PHYSICS = ("species", "adiabatic", "te_ad", "ne_ad", "model", "q", "shat", "eps", "beta", "betaprime", "gradp_type",
           "nlapar", "nlbpar", "krhomax", "nky", "non_linear")


def _cfg(model="miller", adiabatic=True, **over):
    phys = {"rlt": 6.9, "rln": 2.2, "mas": 1.0, "tmp": 1.0, "de": 1.0, "signz": 1.0}
    if not adiabatic:
        phys = {"rlt": [6.9, 6.9], "rln": [2.2, 2.2], "mas": [1.0, 2.7244e-4], "tmp": [1.0, 1.0], "de": [1.0, 1.0],
                "signz": [1.0, -1.0]}
    cfg = {
        "run": {"name": "t"},
        "solver": {"dt": 0.01, "n_steps": 2000, "naverage": 40, "non_linear": False},
        "physics": phys,
        "geometry": {"geometry_model": model, "q": 1.4, "shat": 0.8, "eps": 0.18},
        "grid": {"nvpar": 32, "nmu": 8, "ns": 48, "nkx": 1, "nky": 2, "krhomax": 0.3, "ikxspace": 1, "nperiod": 2,
                 "vpar_max": 3.0, "adiabatic_electrons": adiabatic},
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
                np.testing.assert_allclose(np.array(list(vars(sx).values())),
                                           np.array(list(vars(sy).values())), rtol=rtol, atol=1e-12, err_msg=f)
        elif isinstance(x, float):
            assert math.isclose(x, y, rel_tol=rtol, abs_tol=1e-12), (f, x, y)
        else:
            assert x == y, (f, x, y)
    for k, v in a.miller().items():
        assert math.isclose(v, b.miller()[k], rel_tol=rtol, abs_tol=1e-12), k


SHAPED = {"geometry": {"kappa": 1.6, "delta": 0.3, "skappa": 0.2, "sdelta": 0.35, "dRmil": -0.15,
                       "gradp_type": "beta_prime"},
          "physics": {"beta": 0.004, "betaprime": -0.15}, "solver": {"nlapar": True}}


def test_config_case_round_trip():
    c = case_from_config(_cfg(adiabatic=False, **SHAPED))
    _same(c, case_from_config(config_from_case(c)))


@pytest.mark.parametrize("model", ["circ", "s-alpha", "miller"])
def test_gkw_round_trip(tmp_path, model):
    c = case_from_config(_cfg(model=model, solver={"disp_par": 1.0, "disp_vp": 0.2}))
    gkw.write_input(c, str(tmp_path / "input.dat"))
    back = gkw.read_input(str(tmp_path / "input.dat"))
    _same(c, back, PHYSICS + ("ns", "nperiod", "nvpar", "nmu", "vpar_max", "nkx", "ikxspace", "dt", "n_steps"))


def test_gkw_round_trip_kinetic_em_collisions(tmp_path):
    c = case_from_config(_cfg(adiabatic=False, collisions={"freq_override": True, "freq": 0.01}, **SHAPED))
    gkw.write_input(c, str(tmp_path / "input.dat"))
    back = gkw.read_input(str(tmp_path / "input.dat"))
    _same(c, back)
    assert back.collisions["freq"] == 0.01 and back.collisions["freq_override"] is True


def test_gkw_adiabatic_electron_temperature(tmp_path):
    c = case_from_config(_cfg(physics={"tmp_e": 2.0}))
    assert c.te_ad == 2.0 and config_from_case(c)["physics"]["tmp_e"] == 2.0
    gkw.write_input(c, str(tmp_path / "input.dat"))
    assert gkw.read_input(str(tmp_path / "input.dat")).te_ad == 2.0
    with pytest.raises(NotImplementedError):
        gene.write_input(c)


@pytest.mark.parametrize("model", ["circ", "s-alpha", "miller"])
def test_gene_round_trip(tmp_path, model):
    over = {} if model != "miller" else {k: v for k, v in SHAPED.items()}
    c = case_from_config(_cfg(model=model, adiabatic=model != "miller", **over))
    gene.write_input(c, str(tmp_path / "parameters"))
    _same(c, gene.read_parameters(str(tmp_path / "parameters")), PHYSICS + ("ns", "nperiod", "nkx", "ikxspace"))


@pytest.mark.parametrize("adiabatic", [True, False])
def test_gx_round_trip(tmp_path, adiabatic):
    c = case_from_config(_cfg(adiabatic=adiabatic, **SHAPED))
    fields = PHYSICS + ("ns", "nperiod", "nkx", "ikxspace", "dt", "n_steps")
    if adiabatic:
        # gx sets beta = 0 with Boltzmann electrons, so the adiabatic case is electrostatic
        with pytest.raises(NotImplementedError, match="Boltzmann electrons with A_par"):
            gx.write_input(c)
        c = c.with_(nlapar=False, beta=0.0)
    gx.write_input(c, str(tmp_path / "t.in"))
    _same(c, gx.read_input(str(tmp_path / "t.in")), fields)


def test_cgyro_round_trip(tmp_path):
    c = case_from_config(_cfg(adiabatic=False, collisions={"freq_override": True, "freq": 0.01}, **SHAPED))
    cgyro.write_input(c, str(tmp_path / "input.cgyro"))
    back = cgyro.read_input(str(tmp_path))
    _same(c, back, tuple(f for f in PHYSICS if f != "gradp_type"))
    assert math.isclose(back.collisions["freq"], 0.01, rel_tol=1e-12)


def test_refusals():
    c = case_from_config(_cfg(model="circ"))
    with pytest.raises(NotImplementedError):
        gx.write_input(c)
    with pytest.raises(NotImplementedError):
        cgyro.write_input(c)
    with pytest.raises(NotImplementedError):
        gx.write_input(case_from_config(_cfg(physics={"beta": 0.01, "betaprime": -0.1})))


def test_surface_factors():
    s = surface(case_from_config(_cfg(model="miller")))
    assert math.isclose(s.b_u, 1.0 / math.sqrt(1.0 - 0.18**2), rel_tol=1e-8)
    assert math.isclose(s.grad_r, 1.0, rel_tol=1e-10)
    sa = surface(case_from_config(_cfg(model="s-alpha")))
    assert math.isclose(sa.kfac, 1.0, rel_tol=1e-12) and math.isclose(sa.b_u, 1.0, rel_tol=1e-12)
    shaped = surface(case_from_config(_cfg(model="miller", **SHAPED)))
    assert abs(shaped.grad_r - 1.0) > 0.05


def test_cgyro_reference_matches_translator_units(tmp_path):
    from gyaradax.interop.cgyro.input import load_deck
    from gyaradax.interop.cgyro.units import cgyro_units

    c = case_from_config(_cfg(adiabatic=False, **SHAPED))
    cgyro.write_input(c, str(tmp_path / "input.cgyro"))
    u = cgyro_units(load_deck(str(tmp_path)), check_equilibrium=False)
    r = cgyro.CODE.reference(c)
    assert math.isclose(r.time, u.time, rel_tol=1e-12)
    assert math.isclose(r.rate, u.rate, rel_tol=1e-12)
    assert math.isclose(r.kperp, u.kperp, rel_tol=1e-8)
    assert math.isclose(r.binormal * u.ky_cgyro, u.ky, rel_tol=1e-8)
    assert math.isclose(1.0 / r.heat_flux, u.flux_gb, rel_tol=1e-8)
    assert math.isclose(u.beta, c.beta, rel_tol=1e-8) and math.isclose(u.betaprime, c.betaprime, rel_tol=1e-8)


def test_reference_algebra():
    gxr = Reference("gx", length=0.36, velocity=1 / math.sqrt(2), binormal=1.2)
    assert math.isclose(gxr.time, 0.36 * math.sqrt(2))
    assert math.isclose(convert(0.1259, gxr, GKW, "rate"), 0.1259 / (0.36 * math.sqrt(2)))
    assert math.isclose(convert(convert(0.3, gxr, GKW, "ky"), GKW, gxr, "ky"), 0.3)
    cg = Reference("cgyro", frequency_sign=-1.0)
    assert convert(-0.2, cg, GKW, "frequency") == pytest.approx(0.2)
    res = Integrated("gx", gxr, time=np.array([0.0, 1.0]), gamma=np.array([[0.1], [0.2]]), omega=np.array([[0.3], [0.4]]))
    g = res.to_gkw()
    assert g.units == "gkw" and np.allclose(g.gamma, res.gamma * gxr.rate) and np.allclose(g.time, res.time * gxr.time)
    assert g.final()["gamma"][0] == pytest.approx(0.2 * gxr.rate)


def test_gkw_species_block_order(tmp_path):
    c = case_from_config(_cfg())
    text = gkw.write_input(c)
    assert text.count("&species") == 2 and "adiabatic_electrons = .true." in text
    assert c.species == (Species(1.0, 1.0, 1.0, 1.0, 6.9, 2.2),)


pyro = pytest.importorskip("pyrokinetics") if os.environ.get("GYX_TEST_PYRO") else None


@pytest.mark.skipif(pyro is None, reason="set GYX_TEST_PYRO=1 with pyrokinetics installed")
def test_decks_against_pyrokinetics(tmp_path):
    from pyrokinetics import Pyro

    c = case_from_config(_cfg(adiabatic=False, **SHAPED))
    cgyro.write_input(c, str(tmp_path / "input.cgyro"))
    gene.write_input(c, str(tmp_path / "parameters"))
    gx.write_input(c, str(tmp_path / "t.in"))
    for code, path in (("CGYRO", "input.cgyro"), ("GENE", "parameters"), ("GX", "t.in")):
        p = Pyro(gk_file=str(tmp_path / path), gk_code=code)
        lg, ls = p.local_geometry, p.local_species
        assert lg.q.m == pytest.approx(1.4) and lg.shat.m == pytest.approx(0.8)
        assert (lg.rho / lg.Rmaj).m == pytest.approx(0.18)
        assert lg.kappa.m == pytest.approx(1.6) and lg.delta.m == pytest.approx(0.3)
        assert lg.s_kappa.m == pytest.approx(0.2) and lg.s_delta.m == pytest.approx(0.35)
        assert lg.shift.m == pytest.approx(-0.15)
        assert (ls["ion1"].inverse_lt * lg.Rmaj).m == pytest.approx(6.9)
        assert lg.bunit_over_b0.m == pytest.approx(surface(c).b_u, rel=1e-6)
