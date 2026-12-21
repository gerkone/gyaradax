"""CGYRO decks without CGYRO: parsing, refusals, gyaradax configs and unit factors."""

from dataclasses import replace

import numpy as np
import pytest

from gyaradax.interop import config_from_case, get
from gyaradax.interop.case import COLLISION_TERM_DEFAULTS
from gyaradax.interop.cgyro.input import case_from_deck, load_deck

BASE_DECK = """
N_ENERGY=4
N_XI=6
N_THETA=8
N_RADIAL=4
DELTA_T=0.01
KY=0.3
RMIN=0.5
RMAJ=3.0
Q=2.0
S=1.0
NU_EE=0.0
BETA_STAR_SCALE=0.0
"""
KINETIC = """
N_SPECIES=2
Z_1=1
MASS_1=1.0
DENS_1=1.0
TEMP_1=1.0
DLNNDR_1=1.0
DLNTDR_1=3.0
Z_2=-1
MASS_2=0.0002724
DENS_2=1.0
TEMP_2=1.0
DLNNDR_2=1.0
DLNTDR_2=3.0
"""
ADIABATIC = """
N_SPECIES=1
Z_1=1
MASS_1=1.0
DENS_1=1.0
TEMP_1=1.0
DLNNDR_1=1.0
DLNTDR_1=3.0
"""
CASES = {
    "es": KINETIC + "N_FIELD=1\n",
    "apar": KINETIC + "N_FIELD=2\nBETAE_UNIT=0.004\n",
    "em": KINETIC + "N_FIELD=3\nBETAE_UNIT=0.004\n",
    "em_nonlinear": KINETIC + "N_FIELD=3\nBETAE_UNIT=0.004\nNONLINEAR_FLAG=1\nN_TOROIDAL=3\n",
    "adiabatic": ADIABATIC + "N_FIELD=1\n",
    "adiabatic_nonlinear": ADIABATIC + "N_FIELD=1\nNONLINEAR_FLAG=1\nN_TOROIDAL=3\n",
}
SMALL = dict(ns=8, nvpar=8, nmu=3, nkx=5, vpar_max=3.0)


def _deck(tmp_path, body):
    d = tmp_path / "run"
    d.mkdir(exist_ok=True)
    (d / "input.cgyro").write_text(BASE_DECK + body)
    return load_deck(str(d))


def test_deck_parsing_and_refusals(tmp_path):
    deck = _deck(tmp_path, CASES["em"])
    assert deck.as_int("N_FIELD") == 3 and not deck.adiabatic_electrons
    assert deck.electron.z == -1 and deck["E_MAX"] == 8.0
    assert deck.beta_star == 0.0
    cfg = config_from_case(case_from_deck(deck, **SMALL))
    assert cfg["grid"]["nky"] == 2 and cfg["grid"]["nkx"] == 5
    assert cfg["solver"]["nlapar"] and cfg["solver"]["nlbpar"]
    (tmp_path / "run" / "input.cgyro").write_text(BASE_DECK + CASES["es"] + "NOT_A_KEY=1\n")
    with pytest.raises(ValueError):
        load_deck(str(tmp_path / "run"))
    (tmp_path / "run" / "input.cgyro").write_text(BASE_DECK + CASES["es"] + "NU_EE=0.1\n")
    deck = load_deck(str(tmp_path / "run"))
    coll = config_from_case(case_from_deck(deck, **SMALL))["collisions"]
    # nu_i = nu_ee sqrt(m_e / m_i) for z = n = T = 1, in v_th / R: times RMAJ / sqrt(2)
    assert coll["freq_override"] and coll["freq"] == pytest.approx(
        0.1 * np.sqrt(0.0002724) * 3.0 / np.sqrt(2.0), rel=1e-12
    )
    (tmp_path / "run" / "input.cgyro").write_text(
        BASE_DECK + CASES["es"] + "NU_EE=0.1\nCOLLISION_MODEL=5\n"
    )
    with pytest.raises(NotImplementedError, match="COLLISION_MODEL"):
        case_from_deck(load_deck(str(tmp_path / "run")), **SMALL)
    deck = _deck(tmp_path, CASES["es"] + "N_TOROIDAL=3\n")
    assert config_from_case(case_from_deck(deck, **SMALL))["grid"]["nky"] == 3


def test_round_trip_grid_and_pressure(tmp_path):
    deck = _deck(tmp_path, CASES["em"] + "E_MAX=4.0\n")
    case = case_from_deck(deck)
    assert (case.nkx, case.vpar_max) == (5, 2.0)
    path = tmp_path / "input.cgyro"
    get("cgyro").write_input(case, str(path))
    text = path.read_text()
    assert "N_RADIAL=4\n" in text
    assert "BETA_STAR_SCALE=0.0\n" in text
    back = get("cgyro").read_input(str(path))
    assert (back.nkx, back.vpar_max, back.betaprime) == (5, 2.0, 0.0)
    assert back.beta == pytest.approx(case.beta)
    assert back.krhomax == pytest.approx(case.krhomax)
    assert back.dt == pytest.approx(case.dt)
    flat_species = tuple(replace(sp, rln=0.0, rlt=0.0) for sp in case.species)
    with pytest.raises(NotImplementedError, match="zero total pressure gradient"):
        get("cgyro").write_input(replace(case, betaprime=-0.1, species=flat_species))


@pytest.mark.parametrize("electrons_first", [False, True])
def test_collision_prefactor_uses_electron_normalisation(tmp_path, electrons_first):
    case = case_from_deck(_deck(tmp_path, CASES["es"]))
    ion, electron = case.species
    ion = replace(ion, dens=0.4, temp=0.7)
    electron = replace(electron, dens=0.4, temp=1.6)
    species = (electron, ion) if electrons_first else (ion, electron)
    frequency = 0.03
    collisions = {
        "freq_override": True,
        "freq": frequency,
        **dict.fromkeys(COLLISION_TERM_DEFAULTS, True),
    }
    case = replace(case, species=species, collisions=collisions)
    path = tmp_path / "input.cgyro"
    get("cgyro").write_input(case, str(path))
    deck = load_deck(str(tmp_path))
    expected = (
        frequency
        * np.sqrt(2.0)
        / deck["RMAJ"]
        * electron.dens
        / (np.sqrt(electron.mass) * electron.temp**1.5)
    )
    assert deck["NU_EE"] == pytest.approx(expected)
    assert get("cgyro").read_input(str(path)).collisions["freq"] == pytest.approx(frequency)


@pytest.mark.parametrize(
    "flag",
    [
        "COLLISION_MOM_RESTORE",
        "COLLISION_ENE_RESTORE",
        "COLLISION_ENE_DIFFUSION",
        "COLLISION_KPERP",
        "COLLISION_FIELD_MODEL",
    ],
)
def test_refuses_nondefault_collision_flags(tmp_path, flag):
    deck = _deck(tmp_path, CASES["es"] + f"NU_EE=0.1\n{flag}=0\n")
    with pytest.raises(NotImplementedError, match=flag):
        case_from_deck(deck)


def test_adiabatic_electron_collision_rate_round_trip(tmp_path):
    deck = _deck(tmp_path, ADIABATIC + "AE_FLAG=1\nNU_EE=0.1\n")
    case = case_from_deck(deck)
    path = tmp_path / "input.cgyro"
    get("cgyro").write_input(case, str(path))
    written = load_deck(str(tmp_path))
    assert written["MASS_AE"] == deck["MASS_AE"]
    assert written["NU_EE"] == pytest.approx(deck["NU_EE"], rel=1e-14)
