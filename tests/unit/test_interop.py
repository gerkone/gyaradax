"""Tests of gyaradax.interop: decks, round trips, units and readers of GKW, CGYRO, GENE and GX.

With ``GYX_TEST_PYRO=1``, pyrokinetics (Patel et al., JOSS 9, 5866 (2024),
doi:10.21105/joss.05866) reads the written decks as an independent check.
"""

import math
import os
from dataclasses import replace

import numpy as np
import pytest

from gyaradax.interop import GKW, Reference, case_from_config, cgyro, config_from_case, convert, gene, gkw, gx, surface
from gyaradax.interop.case import COLLISION_TERM_DEFAULTS, Species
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
    electrons_first = replace(c, species=c.species[::-1])
    gkw.write_input(electrons_first, str(tmp_path / "input.dat"))
    back = gkw.read_input(str(tmp_path / "input.dat"))
    _same(c, back)
    assert back.collisions == c.collisions


def test_gkw_collisions_keep_two_mu_points_per_rank(tmp_path):
    from gyaradax.io.gkw import parse_input_dat

    case = case_from_config(_cfg(collisions={"freq_override": True, "freq": 0.01}))
    path = str(tmp_path / "input.dat")
    gkw.write_input(case, path, max_ranks=16)
    grid = parse_input_dat(path)["gridsize"]
    assert grid["n_mu_grid"] // grid["n_procs_mu"] >= 2
    assert grid["n_procs_s"] * grid["n_procs_vpar"] * grid["n_procs_mu"] == 16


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
        c = replace(c, nlapar=False, beta=0.0)
    gx.write_input(c, str(tmp_path / "t.in"))
    _same(c, gx.read_input(str(tmp_path / "t.in")), fields)


def test_cgyro_round_trip(tmp_path):
    collisions = {"freq_override": True, "freq": 0.01, **dict.fromkeys(COLLISION_TERM_DEFAULTS, True)}
    c = case_from_config(_cfg(adiabatic=False, collisions=collisions, **SHAPED))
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


@pytest.mark.parametrize("physics", [{"vcor": 0.1}, {"uprim": [0.0, -0.5]}])
def test_config_refuses_unmapped_rotation(physics):
    with pytest.raises(NotImplementedError, match="rotation"):
        case_from_config(_cfg(physics=physics))


def test_gkw_dissipation_mapping(tmp_path):
    case = case_from_config(_cfg(solver={"idisp": 1}))
    path = str(tmp_path / "input.dat")
    text = gkw.write_input(case, path)
    assert "meth = 2" in text
    assert "&linear_term_switches\n idisp = 1" in text
    assert gkw.read_input(path).dissipation["idisp"] == 1
    with pytest.raises(NotImplementedError, match="disp_par_conserve"):
        gkw.write_input(replace(case, dissipation={"disp_par_conserve": 1}))
    with pytest.raises(NotImplementedError, match="derivative order"):
        gkw.write_input(replace(case, dissipation={"idisp": -1}))


@pytest.mark.parametrize("code", [cgyro, gene], ids=["cgyro", "gene"])
@pytest.mark.parametrize("term", COLLISION_TERM_DEFAULTS)
def test_refuses_partial_collision_operator(term, code):
    case = case_from_config(_cfg(adiabatic=False))
    collisions = {"freq_override": True, "freq": 0.03, **dict.fromkeys(COLLISION_TERM_DEFAULTS, True)}
    collisions[term] = False
    with pytest.raises(NotImplementedError, match=term):
        code.write_input(replace(case, collisions=collisions))


def test_gene_refuses_unmapped_collision_conservation(tmp_path):
    case = case_from_config(_cfg(adiabatic=False))
    collisions = {"freq_override": True, "freq": 0.03, **dict.fromkeys(COLLISION_TERM_DEFAULTS, True)}
    case = replace(case, collisions=collisions)
    path = str(tmp_path / "parameters")
    gene.write_input(case, path)
    assert gene.read_input(path).collisions == pytest.approx(collisions)
    gene.write_input(case, path, native={"general": {"coll_cons_model": "none"}})
    with pytest.raises(NotImplementedError, match="coll_cons_model"):
        gene.read_input(path)


def test_gyaradax_refuses_nonunit_kinetic_density(tmp_path):
    from gyaradax.interop import get

    case = case_from_config(_cfg(adiabatic=False))
    main, electron = case.species
    main = replace(main, dens=0.8)
    impurity = Species(2.0, 6.0, 1.0, 0.1, main.rlt, main.rln)
    path = str(tmp_path / "input.dat")
    gkw.write_input(replace(case, species=(main, impurity, electron)), path)
    imported = gkw.read_input(path)
    assert imported.species[1].dens == 0.1
    with pytest.raises(NotImplementedError, match="unit kinetic-species densities"):
        get("gyaradax").write_input(imported)
    with pytest.raises(NotImplementedError, match="unit kinetic-species densities"):
        config_from_case(imported)
    with pytest.raises(NotImplementedError, match="unit kinetic-species densities"):
        case_from_config(_cfg(adiabatic=False, physics={"de": [0.8, 1.0]}))



def test_gene_refuses_inconsistent_miller_pressure_gradient(tmp_path):
    case = case_from_config(_cfg(adiabatic=False, **SHAPED))
    path = str(tmp_path / "parameters")
    gene.write_input(case, path, native={"geometry": {"amhd": 1.0}})
    with pytest.raises(NotImplementedError, match="differs from"):
        gene.read_input(path)
