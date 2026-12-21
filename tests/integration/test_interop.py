"""Tests of gyaradax.interop: decks, round trips, units and readers of GKW, CGYRO, GENE and GX.

With ``GYX_TEST_PYRO=1``, pyrokinetics (Patel et al., JOSS 9, 5866 (2024),
doi:10.21105/joss.05866) reads the written decks as an independent check.
"""

import math
import os
from dataclasses import replace

import numpy as np
import pytest

from gyaradax.interop import (
    GKW,
    Reference,
    case_from_config,
    config_from_case,
    convert,
    get,
    surface,
)
from gyaradax.interop.case import COLLISION_TERM_DEFAULTS, Species
from gyaradax.interop.quantities import Integrated
from tests.support.interop import PHYSICS, SHAPED, _cfg, _same

cgyro, gene, gkw, gx = (get(name) for name in ("cgyro", "gene", "gkw", "gx"))


def test_config_case_round_trip():
    c = case_from_config(_cfg(adiabatic=False, **SHAPED))
    _same(c, case_from_config(config_from_case(c)))


@pytest.mark.parametrize("model", ["circ", "s-alpha", "miller"])
def test_gkw_round_trip(tmp_path, model):
    c = case_from_config(_cfg(model=model, solver={"disp_par": 1.0, "disp_vp": 0.2}))
    gkw.write_input(c, str(tmp_path / "input.dat"))
    back = gkw.read_input(str(tmp_path / "input.dat"))
    _same(
        c,
        back,
        PHYSICS + ("ns", "nperiod", "nvpar", "nmu", "vpar_max", "nkx", "ikxspace", "dt", "n_steps"),
    )


def test_gkw_round_trip_kinetic_em_collisions(tmp_path):
    c = case_from_config(
        _cfg(adiabatic=False, collisions={"freq_override": True, "freq": 0.01}, **SHAPED)
    )
    gkw.write_input(c, str(tmp_path / "input.dat"))
    back = gkw.read_input(str(tmp_path / "input.dat"))
    _same(c, back)
    assert back.collisions["freq"] == 0.01 and back.collisions["freq_override"] is True
    electrons_first = replace(c, species=c.species[::-1])
    gkw.write_input(electrons_first, str(tmp_path / "input.dat"))
    back = gkw.read_input(str(tmp_path / "input.dat"))
    _same(c, back)
    assert back.collisions == c.collisions


def test_adiabatic_collision_background_exports(tmp_path):
    from gyaradax.interop.cgyro.input import load_deck

    collisions = {
        "freq_override": True,
        "freq": 0.01,
        **dict.fromkeys(COLLISION_TERM_DEFAULTS, True),
    }
    path = str(tmp_path / "input.dat")
    gkw.write_input(case_from_config(_cfg(collisions=collisions)), path)
    case = gkw.read_input(path)
    for code in (gkw, cgyro, gene):
        code.write_input(case)
        with pytest.raises(NotImplementedError, match="collision background"):
            code.write_input(replace(case, ne_ad=2.0))

    background = {**case.collisions["background"], "mas": [1.0, 0.25]}
    heavy = replace(case, collisions={**collisions, "background": background})
    cgyro.write_input(heavy, str(tmp_path / "input.cgyro"))
    assert load_deck(str(tmp_path)).electron.mass == 0.25
    with pytest.raises(NotImplementedError, match="electron collision mass"):
        gene.write_input(heavy)
    with pytest.raises(NotImplementedError, match="collision background"):
        gkw.write_input(replace(case, species=(replace(case.species[0], mass=2.0),)))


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
    _same(
        c,
        gene.read_input(str(tmp_path / "parameters")),
        PHYSICS + ("ns", "nperiod", "nkx", "ikxspace"),
    )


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
    collisions = {
        "freq_override": True,
        "freq": 0.01,
        **dict.fromkeys(COLLISION_TERM_DEFAULTS, True),
    }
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
    res = Integrated(
        "gx",
        gxr,
        time=np.array([0.0, 1.0]),
        gamma=np.array([[0.1], [0.2]]),
        omega=np.array([[0.3], [0.4]]),
    )
    g = res.to_gkw()
    assert (
        g.units == "gkw"
        and np.allclose(g.gamma, res.gamma * gxr.rate)
        and np.allclose(g.time, res.time * gxr.time)
    )
    assert g.final()["gamma"][0] == pytest.approx(0.2 * gxr.rate)


def test_gkw_species_block_order():
    c = case_from_config(_cfg())
    text = gkw.write_input(c)
    assert text.count("&species") == 2 and "adiabatic_electrons = .true." in text
    assert c.species == (Species(1.0, 1.0, 1.0, 1.0, 6.9, 2.2),)


@pytest.mark.optional
@pytest.mark.skipif(
    not os.environ.get("GYX_TEST_PYRO"), reason="set GYX_TEST_PYRO=1 with pyrokinetics installed"
)
def test_decks_against_pyrokinetics(tmp_path):
    Pyro = pytest.importorskip("pyrokinetics").Pyro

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
    collisions = {
        "freq_override": True,
        "freq": 0.03,
        **dict.fromkeys(COLLISION_TERM_DEFAULTS, True),
    }
    collisions[term] = False
    with pytest.raises(NotImplementedError, match=term):
        code.write_input(replace(case, collisions=collisions))


def test_gene_refuses_unmapped_collision_conservation(tmp_path):
    case = case_from_config(_cfg(adiabatic=False))
    collisions = {
        "freq_override": True,
        "freq": 0.03,
        **dict.fromkeys(COLLISION_TERM_DEFAULTS, True),
    }
    case = replace(case, collisions=collisions)
    path = str(tmp_path / "parameters")
    gene.write_input(case, path)
    assert gene.read_input(path).collisions == pytest.approx(collisions)
    gene.write_input(case, path, native={"general": {"coll_cons_model": "none"}})
    with pytest.raises(NotImplementedError, match="coll_cons_model"):
        gene.read_input(path)


def test_gyaradax_runs_imported_deuterium_tritium_deck(tmp_path):
    from gyaradax import gk_from_config

    case = case_from_config(_cfg(
        adiabatic=False,
        physics={"beta": 0.09},
        solver={"nlapar": True, "nlbpar": True},
        grid={"ns": 8, "nvpar": 8, "nmu": 4, "nperiod": 1},
    ))
    deuterium, electron = case.species
    tritium = replace(deuterium, mass=1.5, dens=0.4, rln=1.3)
    case = replace(case, species=(replace(deuterium, dens=0.6), tritium, electron))
    path = str(tmp_path / "input.dat")
    gkw.write_input(case, path)
    imported = gkw.read_input(path)
    code = get("gyaradax")
    path = str(tmp_path / "config.yaml")
    code.write_input(imported, path)
    assert code.read_input(path).species == case.species
    solver, initial = gk_from_config(path, backend="jax", dt=1e-5, mixed_precision=False)
    for name in ("de", "mas", "rln"):
        np.testing.assert_array_equal(solver.geometry[name], getattr(solver.params, name))
    np.testing.assert_allclose(solver.params.de, [0.6, 0.4, 1.0])
    np.testing.assert_allclose(solver.params.mas, [1.0, 1.5, electron.mass])
    result = solver.run(initial, steps=1)
    assert np.isfinite(result.state.df).all()


def test_gene_refuses_inconsistent_miller_pressure_gradient(tmp_path):
    case = case_from_config(_cfg(adiabatic=False, **SHAPED))
    path = str(tmp_path / "parameters")
    gene.write_input(case, path, native={"geometry": {"amhd": 1.0}})
    with pytest.raises(NotImplementedError, match="differs from"):
        gene.read_input(path)
