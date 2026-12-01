"""Generic paths of gyaradax.interop: registry, several species, s-alpha EM, nonlinear boxes, refusals."""

import math

import pytest

import gyaradax.interop as interop
from gyaradax.interop import case_from_config
from gyaradax.interop.case import Species
from gyaradax.interop.gyaradax import check_gyaradax, gyaradax_unsupported

from test_interop import _cfg, _same, PHYSICS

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
    return base.with_(species=sp, adiabatic=adiabatic, te_ad=1.0, ne_ad=1.0, nperiod=1, ns=24)


@pytest.mark.parametrize("adiabatic", [True, False])
@pytest.mark.parametrize("code", ["gkw", "gene", "cgyro", "gx"])
def test_impurity_species_decks(tmp_path, code, adiabatic):
    c = _impurity_case(adiabatic)
    back = _write_read(code, c, tmp_path)
    _same(c, back, tuple(f for f in PHYSICS if f != "gradp_type"))
    assert len(back.species) == len(c.species) and back.species[1].z == 6.0


def test_gyaradax_refuses_what_it_cannot_hold():
    c = _impurity_case(adiabatic=False)
    bad = gyaradax_unsupported(c)
    assert any("density" in b for b in bad)
    with pytest.raises(NotImplementedError, match="density"):
        check_gyaradax(c)
    with pytest.raises(NotImplementedError, match="more than one kinetic species"):
        check_gyaradax(_impurity_case(adiabatic=True))


@pytest.mark.parametrize("code", ["gkw", "gene"])
def test_s_alpha_electromagnetic(tmp_path, code):
    c = case_from_config(_cfg(model="s-alpha", adiabatic=False, physics={"beta": 0.005}, solver={"nlapar": True, "nlbpar": True}))
    back = _write_read(code, c, tmp_path)
    _same(c, back, PHYSICS + ("ns", "nperiod", "nkx", "ikxspace"))


@pytest.mark.parametrize("code", ["gkw", "gene", "cgyro", "gx"])
def test_nonlinear_box(tmp_path, code):
    c = case_from_config(_cfg(adiabatic=True, solver={"non_linear": True}, grid={"nkx": 85, "nky": 16, "krhomax": 1.5, "ikxspace": 5, "nperiod": 1, "ns": 16}))
    back = _write_read(code, c, tmp_path)
    keys = ("nky", "krhomax", "ikxspace", "non_linear") + (("nkx",) if code != "cgyro" else ())
    _same(c, back, keys)
    if code == "cgyro":
        # cgyro's radial modes cover the extended domain, N_RADIAL = nkx + 1, read back as nkx = N_RADIAL + 1
        assert back.nkx == 87


def test_deck_refusals(tmp_path):
    gkw, gene, gx = interop.get("gkw"), interop.get("gene"), interop.get("gx")
    c = case_from_config(_cfg())
    path = tmp_path / "k" / "input.dat"
    gkw.write_input(c, str(path))
    path.write_text(path.read_text().replace("shear_rate = 0.0", "shear_rate = 0.1"))
    with pytest.raises(NotImplementedError, match="shear_rate"):
        gkw.read_input(str(tmp_path / "k" / "input.dat"))
    gene.write_input(c, str(tmp_path / "g" / "parameters"), native={"general": {"ExBrate": 0.2}, "box": {"kx_center": 0.1}})
    with pytest.raises(NotImplementedError, match="exbrate.*kx_center"):
        gene.read_input(str(tmp_path / "g" / "parameters"))
    gx.write_input(c, str(tmp_path / "x" / "t.in"), native={"Physics": {"g_exb": 0.1}})
    with pytest.raises(NotImplementedError, match="ExB"):
        gx.read_input(str(tmp_path / "x" / "t.in"))
    flipped = c.with_(signB=-1.0)
    with pytest.raises(NotImplementedError) as err:
        gx.write_input(flipped.with_(collisions={"freq_override": True, "freq": 0.01}))
    # every reason at once
    assert "orientation" in str(err.value) and "collisions" in str(err.value)


def test_gene_dpdx_pm_from_gradients(tmp_path):
    gene = interop.get("gene")
    c = case_from_config(_cfg(adiabatic=False, physics={"beta": 0.004}, solver={"nlapar": True}))
    gene.write_input(c, str(tmp_path / "parameters"), native={"geometry": {"dpdx_pm": -1}})
    back = gene.read_input(str(tmp_path / "parameters"))
    want = -0.004 * sum(s.dens * s.temp * (s.rln + s.rlt) for s in c.species)
    assert math.isclose(back.betaprime, want, rel_tol=1e-12)
