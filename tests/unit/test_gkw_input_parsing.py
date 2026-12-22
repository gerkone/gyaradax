"""Characterization tests for GKW input.dat parsing and species defaults.

These tests freeze current parser quirks before loader/geometry consolidation.
They intentionally cover public APIs rather than introducing new schema rules.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gyaradax.core.params import gkparams_from_input_and_geometry
from gyaradax.geometry import compute_geometry
from gyaradax.io.gkw import (
    as_bool,
    as_float,
    as_int,
    dump_scalar,
    gkw_ranks,
    load_gkw_table,
    parse_input_dat,
    species_arrays,
    species_blocks,
)


def test_parse_input_dat_preserves_repeated_section_suffix_order(tmp_path: Path) -> None:
    """Repeated namelist sections keep today's species/species0/species00 keys."""
    input_dat = tmp_path / "input.dat"
    input_dat.write_text(
        """
 &SPECIES
 MASS = 1.0
 Z = 1.0
 /
 &SPECIES
 MASS = 2.0
 Z = -1.0
 /
 &SPECIES
 MASS = 3.0
 Z = 2.0
 /
""",
        encoding="utf-8",
    )

    parsed = parse_input_dat(str(input_dat))

    assert [key for key in parsed if key.startswith("species")] == [
        "species",
        "species0",
        "species00",
    ]
    assert parsed["species"]["mass"] == 1.0
    assert parsed["species0"]["mass"] == 2.0
    assert parsed["species00"]["z"] == 2.0


def test_parse_input_dat_keeps_comments_and_commas_inside_quotes(tmp_path: Path) -> None:
    """Inline comments and top-level comma splitting respect quoted strings."""
    input_dat = tmp_path / "input.dat"
    input_dat.write_text(
        """
 &CONTROL
 METHOD = 'EX,P ! not comment', NON_LINEAR = .true. ! real comment
 DTIM = 1.0d-2
 /
 &SPCGENERAL
 finit = "cos,! still string"
 /
""",
        encoding="utf-8",
    )

    parsed = parse_input_dat(str(input_dat))

    assert parsed["control"]["method"] == "EX,P ! not comment"
    assert parsed["control"]["non_linear"] is True
    assert parsed["control"]["dtim"] == 1.0e-2
    assert parsed["spcgeneral"]["finit"] == "cos,! still string"


def test_parse_input_dat_missing_file_returns_empty_dict(tmp_path: Path) -> None:
    assert parse_input_dat(str(tmp_path / "missing.input.dat")) == {}


def test_gkw_input_helpers_preserve_species_section_ordering(tmp_path: Path) -> None:
    input_dat = tmp_path / "input.dat"
    input_dat.write_text(
        """
 &SPECIES
 MASS = 1.0
 /
 &SPECIES
 MASS = 2.0
 /
 &SPECIES
 MASS = 3.0
 /
""",
        encoding="utf-8",
    )
    parsed = parse_input_dat(str(input_dat))

    assert [block["mass"] for block in species_blocks(parsed)] == [1.0, 2.0, 3.0]


def test_gkw_input_scalar_coercion_helpers_match_runtime_defaults() -> None:
    assert as_float(None, 1.25) == 1.25
    assert as_float("1.0e-2", 0.0) == 1.0e-2
    assert as_int(None, 7) == 7
    assert as_int("5", 0) == 5
    assert as_bool(".true.", False) is True
    assert as_bool("false", True) is False
    assert as_bool("not-a-bool", True) is True


def _minimal_species_input(adiabatic_electrons: bool) -> str:
    ae = ".true." if adiabatic_electrons else ".false."
    return f"""
 &CONTROL
 DTIM = 0.02
 NAVERAGE = 7
 /
 &GRIDSIZE
 number_of_species = 2
 /
 &SPCGENERAL
 adiabatic_electrons = {ae}
 beta = 0.0
 /
 &SPECIES
 MASS = 1.0
 Z = 1.0
 TEMP = 2.0
 DENS = 3.0
 RLT = 4.0
 RLN = 5.0
 /
 &SPECIES
 MASS = 0.25
 Z = -1.0
 TEMP = 0.5
 DENS = 0.75
 RLT = 6.0
 RLN = 7.0
 /
"""


def test_gkparams_from_input_and_geometry_filters_adiabatic_electrons_but_keeps_collision_backgrounds(
    tmp_path: Path,
) -> None:
    """Adiabatic path evolves ion species only, but collision backgrounds keep all species."""
    input_dat = tmp_path / "input.dat"
    input_dat.write_text(_minimal_species_input(adiabatic_electrons=True), encoding="utf-8")
    geometry = compute_geometry(q=1.4, shat=0.8, eps=0.2, ns=8, nkx=3, nky=2, nvpar=6, nmu=4)

    params = gkparams_from_input_and_geometry(str(input_dat), geometry)

    assert params.adiabatic_electrons is True
    assert float(np.asarray(params.mas)) == 1.0
    assert float(np.asarray(params.signz)) == 1.0
    assert float(np.asarray(params.tmp)) == 2.0
    np.testing.assert_allclose(np.asarray(params.coll_bg_mas), [1.0, 0.25])
    np.testing.assert_allclose(np.asarray(params.coll_bg_signz), [1.0, -1.0])


def test_gkparams_from_input_and_geometry_keeps_all_species_for_kinetic_electrons(
    tmp_path: Path,
) -> None:
    """Kinetic-electron path preserves species order from repeated GKW sections."""
    input_dat = tmp_path / "input.dat"
    input_dat.write_text(_minimal_species_input(adiabatic_electrons=False), encoding="utf-8")
    geometry = compute_geometry(q=1.4, shat=0.8, eps=0.2, ns=8, nkx=3, nky=2, nvpar=6, nmu=4)

    params = gkparams_from_input_and_geometry(str(input_dat), geometry)

    assert params.adiabatic_electrons is False
    np.testing.assert_allclose(np.asarray(params.mas), [1.0, 0.25])
    np.testing.assert_allclose(np.asarray(params.signz), [1.0, -1.0])
    np.testing.assert_allclose(np.asarray(params.rlt), [4.0, 6.0])
    np.testing.assert_allclose(np.asarray(params.rln), [5.0, 7.0])


def test_dump_metadata_requires_explicit_defaults(tmp_path):
    header = tmp_path / "K.dat"
    assert dump_scalar(header, "TIME", default=0.0) == 0.0
    with pytest.raises(FileNotFoundError):
        dump_scalar(header, "DTIM")
    header.write_text("ENDTIME=50, DTIM=1.5D-2")
    assert dump_scalar(header, "DTIM") == 0.015
    with pytest.raises(ValueError, match="TIME"):
        dump_scalar(header, "TIME")
    assert dump_scalar(header, "TIME", default=0.0) == 0.0


def test_gkw_rank_product_uses_gridsize_assignments():
    assert gkw_ranks("&GRIDSIZE\nN_PROCS_S=2, n_procs_mu=4 ! n_procs_vpar=3\nn_procs_sp=2\n/") == 16
    assert gkw_ranks("") == 1


def test_gkw_table_preserves_diagnostic_axes(tmp_path):
    path = tmp_path / "growth.dat"
    assert load_gkw_table(path, optional=True) is None
    with pytest.raises(FileNotFoundError):
        load_gkw_table(path)
    path.write_text("1.234-100\n2.345+100\n")
    np.testing.assert_array_equal(load_gkw_table(path), [[1.234e-100], [2.345e100]])
    path.write_text("1 2\n")
    assert load_gkw_table(path).shape == (1, 2)


def test_parsed_deck_honors_linear_normalization_override():
    params = gkparams_from_input_and_geometry({}, {}, disable_per_ky_norm=True)
    assert params.integration.disable_per_ky_norm


def test_explicit_overrides_take_precedence_over_gkw_controls():
    overrides = dict(dt=0.004, idisp=1, drive_scale=0.75, mixed_precision=False, use_z2z=True)
    params = gkparams_from_input_and_geometry({"control": {"dtim": 0.2}}, {}, **overrides)
    for name, value in overrides.items():
        assert getattr(params, name) == value
    with pytest.raises(TypeError, match="typo"):
        gkparams_from_input_and_geometry({}, {}, typo=1)


@pytest.mark.parametrize("adiabatic", [True, False])
def test_gkw_conversion_preserves_controls_and_species(tmp_path, adiabatic):
    from gyaradax.core.params import gkparams_from_config, load_config
    from gyaradax.io.gkw import gkw_to_yaml

    deck = _minimal_species_input(adiabatic).replace(
        "NAVERAGE = 7", "NAVERAGE = 7, NTIME = 9, METH = 2, COLLISIONS = .true., NON_LINEAR = .true., NL_DTIM_EST = .false."
    )
    deck = deck.replace("RLT = 4.0", "RLT = 4.0, UPRIM = 0.3").replace("RLT = 6.0", "RLT = 6.0, UPRIM = -0.5")
    deck += "&LINEAR_TERM_SWITCHES\n IDISP = 1\n/\n&ROTATION\n VCOR = 0.2\n/\n"
    (tmp_path / "input.dat").write_text(deck)
    (tmp_path / "geom.dat").write_text("kthnorm\n2.0\n")
    (tmp_path / "krho").write_text("0.0\n1.2\n")
    output = tmp_path / "run.yaml"
    gkw_to_yaml(tmp_path, output)
    cfg = load_config(str(output))
    params = gkparams_from_config(cfg)
    assert cfg.solver.parallel_closure == params.parallel_closure == "native"
    assert cfg.solver.n_steps == 63
    assert params.idisp == 1
    assert params.non_linear and not params.adaptive_dt
    assert params.kymax == 0.6
    assert params.vcor == 0.2
    np.testing.assert_array_equal(params.uprim, 0.3 if adiabatic else [0.3, -0.5])
    assert params.collisions
    if adiabatic:
        from gyaradax.interop import case_from_config

        assert params.tmp_e == 0.5 and params.de_e == 0.75
        direct = gkparams_from_input_and_geometry(tmp_path / "input.dat", {})
        for key in ("coll_bg_mas", "coll_bg_signz", "coll_bg_tmp", "coll_bg_de", "coll_bg_vthrat"):
            np.testing.assert_array_equal(getattr(params, key), getattr(direct, key))
        cfg.physics.vcor = cfg.physics.uprim = 0.0
        case = case_from_config(cfg)
        assert case.collisions["background"]["signz"] == [1, -1]
        cfg.collisions.background.mas = [1.0]
        with pytest.raises(ValueError, match="equal length"):
            gkparams_from_config(cfg)
    else:
        assert "background" not in cfg.collisions


@pytest.mark.parametrize("flag, expected", [("", False), (".false.", False), (".true.", True)])
def test_gkw_electron_model_is_shared_by_direct_and_interop_readers(tmp_path, flag, expected):
    from gyaradax.interop import get

    deck = _minimal_species_input(False).replace(" adiabatic_electrons = .false.", "")
    if flag:
        deck = deck.replace("&GRIDSIZE", f"&GRIDSIZE\n adiabatic_electrons = {flag}")
    path = tmp_path / "input.dat"
    path.write_text(deck)
    params = gkparams_from_input_and_geometry(path, {})
    case = get("gkw").read_input(str(path))
    assert params.adiabatic_electrons == case.adiabatic == expected
    assert not params.nlapar and not case.nlapar
    assert np.size(params.mas) == case.nsp == (1 if expected else 2)
    overridden = gkparams_from_input_and_geometry(path, {}, adiabatic_electrons=False)
    np.testing.assert_array_equal(overridden.signz, [1, -1])


@pytest.mark.parametrize("adaptive", [False, True])
def test_gkw_adaptive_timestep_round_trip(tmp_path, adaptive):
    from gyaradax.interop import get

    path = tmp_path / "input.dat"
    control = f"&CONTROL\n non_linear=.true., nl_dtim_est=.{str(adaptive).lower()}."
    path.write_text(_minimal_species_input(False).replace("&CONTROL", control))
    gkw = get("gkw")
    case = gkw.read_input(str(path))
    assert case.adaptive_dt == gkparams_from_input_and_geometry(path, {}).adaptive_dt == adaptive
    gkw.write_input(case, str(path))
    assert gkw.read_input(str(path)).adaptive_dt == adaptive


def test_interleaved_adiabatic_electron_does_not_hide_second_ion(tmp_path):
    from gyaradax.geometry.loaded import _add_loaded_species_metadata
    from gyaradax.interop import get

    path = tmp_path / "input.dat"
    path.write_text(_minimal_species_input(True) + "&SPECIES\n z=1., mass=3., temp=1., dens=0.1\n/\n")
    case = get("gkw").read_input(str(path))
    geometry = {}
    _add_loaded_species_metadata(geometry, parse_input_dat(path))
    np.testing.assert_array_equal(geometry["mas"], [1, 3])
    assert [s.mass for s in case.species] == [1, 3]
    assert (case.te_ad, case.ne_ad) == (0.5, 0.75)
    with pytest.raises(NotImplementedError, match="one kinetic ion"):
        gkparams_from_input_and_geometry(path, {})
    with pytest.raises(NotImplementedError, match="adiabatic"):
        get("gyaradax").write_input(case)


@pytest.mark.parametrize("idisp", [-2, -1, 0, 1.5, 3])
def test_unsupported_dissipation_rejected_on_import(tmp_path, idisp):
    from omegaconf import OmegaConf

    from gyaradax import GKParams, gkparams_from_config
    from gyaradax.interop import get

    path = tmp_path / "input.dat"
    path.write_text(_minimal_species_input(False) + f"&LINEAR_TERM_SWITCHES\n idisp={idisp}\n/\n")
    with pytest.raises(NotImplementedError, match="derivative order"):
        gkparams_from_input_and_geometry(path, {})
    with pytest.raises(NotImplementedError, match="derivative order"):
        get("gkw").read_input(str(path))
    with pytest.raises(ValueError, match="idisp"):
        GKParams(idisp=idisp)
    with pytest.raises(ValueError, match="idisp"):
        gkparams_from_config(OmegaConf.create({"solver": {"idisp": idisp}, "grid": {}}))


@pytest.mark.parametrize("per_mode", [False, True])
def test_gkw_normalization_survives_conversion(tmp_path, per_mode):
    from gyaradax import gkparams_from_config, load_config
    from gyaradax.interop import get
    from gyaradax.io.gkw import gkw_to_yaml

    template = Path(__file__).parents[1] / "data/em_validation/templates/linear_apar.input.dat"
    path = tmp_path / "input.dat"
    deck = template.read_text()
    if per_mode:
        deck = deck.replace("normalize_per_toroidal_mode = .false.", "normalize_per_toroidal_mode = .true.")
    path.write_text(deck)
    (tmp_path / "geom.dat").write_text("kthnorm\n2.0\n")
    (tmp_path / "krho").write_text("0.0\n1.2\n")
    output = tmp_path / "run.yaml"
    gkw_to_yaml(tmp_path, output)
    gkw = get("gkw")
    case = gkw.read_input(str(path))
    assert case.disable_per_ky_norm == (not per_mode)
    for source in (path, output):
        params = (gkparams_from_input_and_geometry(source, {}) if source == path
                  else gkparams_from_config(load_config(source)))
        assert params.disable_per_ky_norm == (not per_mode)
        assert params.naverage == 20
    gkw.write_input(case, str(path))
    assert gkw.read_input(str(path)).disable_per_ky_norm == (not per_mode)


def test_missing_species_and_missing_gradients_have_distinct_defaults():
    for blocks, gradient in (((), 1.0), (({},), 0.0)):
        arrays = species_arrays(blocks)
        np.testing.assert_array_equal(arrays["rlt"], [gradient])
        np.testing.assert_array_equal(arrays["rln"], [gradient])
        np.testing.assert_array_equal(arrays["uprim"], [0.0])


@pytest.mark.parametrize("adiabatic, extra_ion", [(True, False), (True, True), (False, True)])
def test_interop_preserves_collision_partners_or_rejects_export(tmp_path, adiabatic, extra_ion):
    from gyaradax import gkparams_from_config, load_config
    from gyaradax.interop import get

    deck = _minimal_species_input(adiabatic).replace("&CONTROL", "&CONTROL\n collisions=.true.")
    if adiabatic:
        deck = deck.replace("number_of_species = 2", "number_of_species = 1")
    if extra_ion:
        deck += "&SPECIES\n z=2., mass=3., temp=1., dens=0.1\n/\n"
    path = tmp_path / "input.dat"
    path.write_text(deck)
    direct = gkparams_from_input_and_geometry(path, {})
    case = get("gkw").read_input(str(path))
    output = str(tmp_path / "run.yaml")
    get("gyaradax").write_input(case, output)
    params = gkparams_from_config(load_config(output))
    assert params.collisions
    for name in ("mas", "signz", "tmp", "de", "vthrat"):
        key = "coll_bg_" + name
        np.testing.assert_array_equal(getattr(params, key), getattr(direct, key))
    case = get("gyaradax").read_input(output)
    if not extra_ion:
        get("gkw").write_input(case, str(path))
        reread = get("gkw").read_input(str(path))
        assert reread.collisions["background"] == case.collisions["background"]
        assert reread.adiabatic and reread.species == case.species
        return
    for name in ("gkw", "cgyro", "gene", "gx"):
        with pytest.raises(NotImplementedError, match="collision"):
            get(name).write_input(case)


@pytest.mark.parametrize("kind", ["alpha", "beta_prime"])
def test_miller_pressure_survives_conversion(tmp_path, kind):
    from gyaradax.core.params import load_config
    from gyaradax.geometry import geometry_spec_from_config, geometry_spec_from_input_dat
    from gyaradax.io.gkw import gkw_to_yaml

    deck = tmp_path / "input.dat"
    deck.write_text(
        f"&GEOM\n geom_type='miller', gradp_type='{kind}', gradp=-0.2\n/\n"
        "&SPCGENERAL\n betaprime_ref=-0.4\n/\n"
    )
    (tmp_path / "geom.dat").write_text("kthnorm\n2.0\n")
    (tmp_path / "krho").write_text("0.0\n1.2\n")
    output = tmp_path / "run.yaml"
    gkw_to_yaml(tmp_path, output)
    cfg = load_config(output)
    assert cfg.geometry.gradp_type == kind
    assert geometry_spec_from_input_dat(deck).model_params == geometry_spec_from_config(cfg).model_params
    assert geometry_spec_from_config(cfg).model_params["gradp"] == (-0.2 if kind == "alpha" else -0.4)
