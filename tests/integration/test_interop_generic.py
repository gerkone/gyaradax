"""Generic paths of gyaradax.interop: registry, several species, s-alpha EM, nonlinear boxes, refusals."""

import math
from dataclasses import replace

import pytest

import gyaradax.interop as interop
from gyaradax.interop import case_from_config
from gyaradax.interop.case import Species
from tests.support.interop import PHYSICS, _cfg, _same

DECKS = {"gkw": "input.dat", "gene": "parameters", "cgyro": "input.cgyro", "gx": "t.in"}


def _write_read(code, case, tmp_path, **opt):
    c = interop.get(code)
    path = tmp_path / code / DECKS[code]
    c.write_input(case, str(path), **opt)
    return c.read_input(str(path.parent if code == "cgyro" else path))


def test_registry():
    assert set(interop.codes()) == {"gyaradax", "gkw", "gene", "cgyro", "gx"}
    for name in interop.codes():
        c = interop.get(name)
        assert c.name == name and hasattr(c, "write_input") and hasattr(c, "read_output")
    with pytest.raises(KeyError):
        interop.get("gs2")


def _impurity_case(adiabatic, model="miller"):
    base = case_from_config(_cfg(model=model, adiabatic=True))
    # deuterium, carbon (z 6, n 1/30 of n_e) and kinetic or adiabatic electrons, quasineutral
    nc = 1.0 / 30.0
    sp = (Species(1.0, 1.0, 1.0, 1.0 - 6 * nc, 6.9, 2.2), Species(6.0, 6.0, 1.0, nc, 6.9, 2.2))
    if not adiabatic:
        sp += (Species(-1.0, 2.7244e-4, 1.0, 1.0, 6.9, 2.2),)
    return replace(base, species=sp, adiabatic=adiabatic, te_ad=1.0, ne_ad=1.0, nperiod=1, ns=24)


@pytest.mark.parametrize("adiabatic", [True, False])
@pytest.mark.parametrize("code", ["gkw", "gene", "cgyro", "gx"])
def test_impurity_species_decks(tmp_path, code, adiabatic):
    c = _impurity_case(adiabatic)
    back = _write_read(code, c, tmp_path)
    _same(c, back, tuple(f for f in PHYSICS if f != "gradp_type"))
    assert len(back.species) == len(c.species) and back.species[1].z == 6.0


def test_gyaradax_unit_density_case_round_trip(tmp_path):
    case = _impurity_case(adiabatic=False)
    case = replace(case, species=tuple(replace(sp, dens=1.0) for sp in case.species))
    code = interop.get("gyaradax")
    path = str(tmp_path / code.input_file)
    code.write_input(case, path)
    assert code.read_input(path).species == case.species
    with pytest.raises(NotImplementedError, match="more than one kinetic species"):
        code.write_input(_impurity_case(adiabatic=True))


@pytest.mark.parametrize("code", ["gkw", "gene"])
def test_s_alpha_electromagnetic(tmp_path, code):
    c = case_from_config(
        _cfg(
            model="s-alpha",
            adiabatic=False,
            physics={"beta": 0.005},
            solver={"nlapar": True, "nlbpar": True},
        )
    )
    back = _write_read(code, c, tmp_path)
    _same(c, back, PHYSICS + ("ns", "nperiod", "nkx", "ikxspace"))


@pytest.mark.parametrize("code", ["gkw", "gene", "cgyro", "gx"])
def test_nonlinear_box(tmp_path, code):
    c = case_from_config(
        _cfg(
            adiabatic=True,
            solver={"non_linear": True},
            grid={"nkx": 85, "nky": 16, "krhomax": 1.5, "ikxspace": 5, "nperiod": 1, "ns": 16},
        )
    )
    back = _write_read(code, c, tmp_path)
    _same(c, back, ("nky", "krhomax", "ikxspace", "non_linear", "nkx"))


def test_deck_refusals(tmp_path):
    gkw, gene, gx = interop.get("gkw"), interop.get("gene"), interop.get("gx")
    c = case_from_config(_cfg())
    path = tmp_path / "k" / "input.dat"
    gkw.write_input(c, str(path))
    path.write_text(path.read_text().replace("shear_rate = 0.0", "shear_rate = 0.1"))
    with pytest.raises(NotImplementedError, match="shear_rate"):
        gkw.read_input(str(tmp_path / "k" / "input.dat"))
    gene.write_input(
        c,
        str(tmp_path / "g" / "parameters"),
        native={"general": {"ExBrate": 0.2}, "box": {"kx_center": 0.1}},
    )
    with pytest.raises(NotImplementedError, match="exbrate.*kx_center"):
        gene.read_input(str(tmp_path / "g" / "parameters"))
    gx.write_input(c, str(tmp_path / "x" / "t.in"), native={"Physics": {"g_exb": 0.1}})
    with pytest.raises(NotImplementedError, match="ExB"):
        gx.read_input(str(tmp_path / "x" / "t.in"))
    flipped = replace(c, signB=-1.0)
    with pytest.raises(NotImplementedError) as err:
        gx.write_input(replace(flipped, collisions={"freq_override": True, "freq": 0.01}))
    # every reason at once
    assert "orientation" in str(err.value) and "collisions" in str(err.value)


def test_gene_dpdx_pm_from_gradients(tmp_path):
    gene = interop.get("gene")
    c = case_from_config(_cfg(adiabatic=False, physics={"beta": 0.004}, solver={"nlapar": True}))
    gene.write_input(c, str(tmp_path / "parameters"), native={"geometry": {"dpdx_pm": -1}})
    back = gene.read_input(str(tmp_path / "parameters"))
    want = -0.004 * sum(s.dens * s.temp * (s.rln + s.rlt) for s in c.species)
    assert math.isclose(back.betaprime, want, rel_tol=1e-12)


@pytest.mark.parametrize("model", ["circ", "slab"])
def test_gene_single_zonal_mode_round_trip(tmp_path, model):
    c = replace(
        case_from_config(_cfg()),
        model=model,
        eps=0.0 if model == "slab" else 0.1,
        q=1.6,
        shat=0.0,
        nperiod=1,
        ns=24,
        nkx=1,
        nky=1,
        krhomax=0.0,
        kxmax=0.2,
    )
    assert c.ky.size == 0
    back = _write_read("gene", c, tmp_path)
    _same(c, back, ("model", "q", "nkx", "nky", "krhomax", "kxmax"))


def test_cgyro_zonal_test_box_uses_radial_reference(tmp_path):
    from gyaradax.interop.cgyro.input import read_input_cgyro

    c = replace(case_from_config(_cfg()), nperiod=1, nkx=1, nky=1, krhomax=0.0, kxmax=0.1)
    code = interop.get("cgyro")
    path = tmp_path / "input.cgyro"
    code.write_input(c, str(path), rmin=c.eps)
    deck = read_input_cgyro(str(path))
    ref = code.reference(c, rmin=c.eps)
    assert deck["ZF_TEST_MODE"] == deck["N_RADIAL"] == deck["N_TOROIDAL"] == 1
    assert deck["KY"] * 2 * math.pi * abs(c.shat) * ref.kperp / deck["BOX_SIZE"] == pytest.approx(
        c.kxmax
    )


def test_gkw_native_values_override_in_place(tmp_path):
    c = case_from_config(_cfg())
    path = tmp_path / "input.dat"
    text = interop.get("gkw").write_input(c, str(path), native={"control": {"dtim": 0.002}})
    assert text.count("&control") == 1
    assert " gradp = 0.0" in text
    assert interop.get("gkw").read_input(str(path)).dt == 0.002


def test_explicit_miller_gradient_round_trip(tmp_path):
    c = case_from_config(_cfg(geometry={"gradp_type": "alpha_mhd", "gradp": 0.15}))
    expect = ("gradp_type", "gradp")
    _same(c, case_from_config(interop.config_from_case(c)), expect)
    _same(c, _write_read("gkw", c, tmp_path), expect)
    for code in ("gene", "cgyro", "gx"):
        with pytest.raises(NotImplementedError, match="explicit Miller gradp"):
            interop.get(code).write_input(c)
