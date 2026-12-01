"""CGYRO decks without CGYRO: parsing, refusals, gyaradax configs and unit factors."""

import numpy as np
import pytest

from gyaradax.interop.cgyro.input import gyaradax_config, load_deck
from gyaradax.interop.cgyro.units import cgyro_units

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
    cfg = gyaradax_config(deck, **SMALL)
    assert cfg["grid"]["nky"] == 2 and cfg["grid"]["nkx"] == 5
    assert cfg["solver"]["nlapar"] and cfg["solver"]["nlbpar"]
    (tmp_path / "run" / "input.cgyro").write_text(BASE_DECK + CASES["es"] + "NOT_A_KEY=1\n")
    with pytest.raises(ValueError):
        load_deck(str(tmp_path / "run"))
    (tmp_path / "run" / "input.cgyro").write_text(BASE_DECK + CASES["es"] + "NU_EE=0.1\n")
    deck = load_deck(str(tmp_path / "run"))
    coll = gyaradax_config(deck, **SMALL)["collisions"]
    # nu_i = nu_ee sqrt(m_e / m_i) for z = n = T = 1, in v_th / R: times RMAJ / sqrt(2)
    assert coll["freq_override"] and coll["freq"] == pytest.approx(0.1 * np.sqrt(0.0002724) * 3.0 / np.sqrt(2.0), rel=1e-12)
    (tmp_path / "run" / "input.cgyro").write_text(BASE_DECK + CASES["es"] + "NU_EE=0.1\nCOLLISION_MODEL=5\n")
    with pytest.raises(NotImplementedError, match="COLLISION_MODEL"):
        gyaradax_config(load_deck(str(tmp_path / "run")), **SMALL)
    (tmp_path / "run" / "input.cgyro").write_text(BASE_DECK + CASES["es"].replace("DENS_1=1.0", "DENS_1=0.9"))
    with pytest.raises(NotImplementedError, match="density"):
        gyaradax_config(load_deck(str(tmp_path / "run")), **SMALL)
    deck = _deck(tmp_path, CASES["es"] + "N_TOROIDAL=3\n")
    assert gyaradax_config(deck, **SMALL)["grid"]["nky"] == 3


def test_units_round_trip(tmp_path):
    deck = _deck(tmp_path, CASES["em"])
    u = cgyro_units(deck)
    eps = 0.5 / 3.0
    assert u.b_u == pytest.approx(1.0 / np.sqrt(1.0 - eps**2), rel=1e-8)
    assert u.rate * u.time == pytest.approx(1.0)
    assert u.rho == pytest.approx(0.3 * 0.5 / 2.0)
    assert u.rho_star == pytest.approx(np.sqrt(2.0) * u.b_u * u.rho / 3.0)
    assert u.phi == pytest.approx(1.0 / u.rho_star)
    assert u.apar == pytest.approx(u.phi / np.sqrt(2.0))
    assert u.bpar == pytest.approx(u.b_u * u.phi)
    assert u.beta == pytest.approx(0.004 * u.b_u**2)
    assert u.ky == pytest.approx(0.3 * np.sqrt(2.0) * u.b_u * 2.0 * np.pi * eps * u.kthnorm / 2.0)
    e = np.linspace(0.0, 8.0, 5)
    assert np.allclose(u.distribution(e) * u.rho_star, np.exp(-e) / np.pi**1.5)
