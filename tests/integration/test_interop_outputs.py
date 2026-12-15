"""Readers of each code's integrated outputs on synthetic run directories, and deck details of the box."""

import math
from dataclasses import replace

import numpy as np
import pytest
from omegaconf import OmegaConf

import gyaradax.interop as interop
from gyaradax.interop import case_from_config
from gyaradax.interop.gene.input import as_bool
from gyaradax.io.gkw import parse_input_dat
from tests.support.interop import PHYSICS, SHAPED, _cfg, _same


def test_gene_writer_keeps_nexc_for_wide_boxes(tmp_path):
    c = case_from_config(_cfg(model="s-alpha", grid={"nperiod": 2, "ikxspace": 2}))
    path = tmp_path / "parameters"
    interop.get("gene").write_input(c, str(path))
    box = parse_input_dat(str(path))["box"]
    assert as_bool(box["adapt_lx"], True) is False and int(box["nexc"]) == 6


def test_gx_negative_shear_writes_signed_jtwist(tmp_path):
    c = case_from_config(
        _cfg(model="s-alpha", geometry={"shat": -0.8}, grid={"nperiod": 1, "ns": 24})
    )
    text = interop.get("gx").write_input(c)
    assert "jtwist = -1" in text
    assert interop.get("gx").read_input(_write(tmp_path / "t.in", text)).shat == -0.8


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return str(path)


def test_gyaradax_config_round_trip(tmp_path):
    code = interop.get("gyaradax")
    c = case_from_config(_cfg(adiabatic=False, **SHAPED))
    code.write_input(c, str(tmp_path / "config.yaml"), native={"solver": {"disp_par": 0.5}})
    back = code.read_input(str(tmp_path))
    _same(
        c,
        back,
        PHYSICS + ("ns", "nperiod", "nvpar", "nmu", "vpar_max", "nkx", "ikxspace", "dt", "n_steps"),
    )
    assert back.dissipation == {"disp_par": 0.5}


def test_gyaradax_read_output(tmp_path):
    c = case_from_config(_cfg(grid={"nky": 3}))
    OmegaConf.save(OmegaConf.create(interop.config_from_case(c)), str(tmp_path / "config.yaml"))
    t = np.array([0.4, 0.8])
    np.savez(tmp_path / "growth.npz", time=t, growth=np.array([[0.0, 0.1, 0.2], [0.0, 0.15, 0.25]]))
    np.savez(tmp_path / "fluxes.npz", time=t, fluxes=np.array([[0.1, 1.0, 0.0], [0.2, 2.0, 0.0]]))
    r = interop.get("gyaradax").read_output(str(tmp_path))
    assert r.units == "gkw" and r.gamma.shape == (2, 2) and r.heat_flux.shape == (2, 1)
    np.testing.assert_allclose(r.final()["gamma"], [0.15, 0.25])
    np.testing.assert_allclose(r.heat_flux[:, 0], [1.0, 2.0])


def test_gkw_read_output_multiplies_species_units(tmp_path):
    c = case_from_config(_cfg(adiabatic=False, grid={"nky": 3}))
    c = replace(
        c, species=tuple(s.__class__(s.z, s.mass, 2.0, s.dens, s.rlt, s.rln) for s in c.species)
    )
    interop.get("gkw").write_input(c, str(tmp_path / "input.dat"))
    t = np.array([[1.0], [2.0]])
    np.savetxt(tmp_path / "time.dat", t)
    np.savetxt(tmp_path / "growth.dat", [[0.0, 0.1, 0.2], [0.0, 0.11, 0.21]])
    np.savetxt(tmp_path / "frequencies.dat", [[0.0, 0.3, 0.4], [0.0, 0.31, 0.41]])
    np.savetxt(tmp_path / "fluxes.dat", [[1.0, 2.0, 0.0, 3.0, 4.0, 0.0]] * 2)
    r = interop.get("gkw").read_output(str(tmp_path))
    np.testing.assert_allclose(r.ky, c.ky)
    np.testing.assert_allclose(r.final()["omega"], [0.31, 0.41])
    # gkw fluxes are in each species' own temperature
    np.testing.assert_allclose(r.heat_flux[-1], [4.0, 8.0])
    assert r.species == ("ion1", "electron")


def test_gkw_read_output_uses_exported_collision_species_order(tmp_path):
    gkw = interop.get("gkw")
    case = case_from_config(
        _cfg(
            adiabatic=False,
            physics={"tmp": [2.0, 1.0]},
            collisions={"freq_override": True, "freq": 0.01},
        )
    )
    case = replace(case, species=case.species[::-1])
    gkw.write_input(case, str(tmp_path / "input.dat"))
    np.savetxt(tmp_path / "time.dat", [[1.0]])
    np.savetxt(tmp_path / "fluxes.dat", [[0.0, 10.0, 0.0, 0.0, 1.0, 0.0]])

    for supplied_case in (case, None):
        result = gkw.read_output(str(tmp_path), case=supplied_case)
        assert result.species == ("ion1", "electron")
        np.testing.assert_allclose(result.heat_flux, [[20.0, 1.0]])


def test_gene_read_output_to_gkw(tmp_path):
    gene = interop.get("gene")
    c = case_from_config(_cfg(model="s-alpha"))
    gene.write_input(c, str(tmp_path / "parameters"))
    rows = []
    for t, q in ((1.0, 2.0), (2.0, 3.0)):
        rows.append(f"{t}")
        rows.append(" ".join(str(x) for x in (0, 0, 0, 0, 0.5, 0.1, q, 0.2, 0.0, 0.0)))
    (tmp_path / "nrg.dat").write_text("\n".join(rows) + "\n")
    (tmp_path / "omega.dat").write_text("0.3 0.348 0.601\n")
    r = gene.read_output(str(tmp_path))
    g = r.to_gkw()
    ref = gene.reference(c)
    assert g.reference == interop.GKW and g.to_gkw() is g
    assert math.isclose(g.gamma[0, 0], 0.348 / math.sqrt(2.0), rel_tol=1e-12)
    assert math.isclose(g.time[-1], 2.0 * math.sqrt(2.0), rel_tol=1e-12)
    np.testing.assert_allclose(g.heat_flux[:, 0], np.array([2.2, 3.2]) * ref.heat_flux)
    np.testing.assert_allclose(g.ky, [0.3 * ref.binormal])


def test_cgyro_read_output_flips_frequency(tmp_path):
    cgyro = interop.get("cgyro")
    c = case_from_config(_cfg(adiabatic=False, **SHAPED))
    cgyro.write_input(c, str(tmp_path / "input.cgyro"))
    np.savetxt(tmp_path / "out.cgyro.time", [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    np.savetxt(tmp_path / "out.cgyro.freq", [[-0.2, 0.1], [-0.21, 0.12]])
    r = cgyro.read_output(str(tmp_path))
    g = r.to_gkw()
    ref = cgyro.reference(c)
    np.testing.assert_allclose(g.final()["gamma"], [0.12 * ref.rate])
    np.testing.assert_allclose(g.final()["omega"], [0.21 * ref.rate])
    np.testing.assert_allclose(g.ky, c.ky, rtol=1e-10)


@pytest.mark.optional
def test_gx_read_output(tmp_path):
    netCDF4 = pytest.importorskip("netCDF4")
    gx = interop.get("gx")
    c = case_from_config(_cfg(grid={"nky": 3}))
    gx.write_input(c, str(tmp_path / "t.in"))
    with netCDF4.Dataset(tmp_path / "t.out.nc", "w") as d:
        grids, diag = d.createGroup("Grids"), d.createGroup("Diagnostics")
        for grp in (grids, diag):
            grp.createDimension("time", 2)
            grp.createDimension("ky", 3)
        diag.createDimension("kx", 1)
        diag.createDimension("ri", 2)
        diag.createDimension("s", 1)
        grids.createVariable("time", "f8", ("time",))[:] = [10.0, 20.0]
        grids.createVariable("ky", "f8", ("ky",))[:] = np.r_[0.0, c.ky / gx.reference(c).binormal]
        om = np.zeros((2, 3, 1, 2))
        om[..., 1] = [[0.0], [0.05], [0.06]]
        diag.createVariable("omega_kxkyt", "f8", ("time", "ky", "kx", "ri"))[:] = om
        diag.createVariable("HeatFlux_st", "f8", ("time", "s"))[:] = [[1.0], [2.0]]
    r = gx.read_output(str(tmp_path))
    ref = gx.reference(c)
    g = r.to_gkw()
    np.testing.assert_allclose(g.final()["gamma"], np.array([0.05, 0.06]) * ref.rate)
    np.testing.assert_allclose(g.heat_flux[:, 0], np.array([1.0, 2.0]) * ref.heat_flux)
    np.testing.assert_allclose(g.ky, c.ky, rtol=1e-10)


def test_gyaradax_zonal_box_round_trip(tmp_path):
    code = interop.get("gyaradax")
    c = replace(case_from_config(_cfg(model="circ")), nkx=3, nky=1, krhomax=0.0, kxmax=0.2)
    code.write_input(c, str(tmp_path / "config.yaml"))
    back = code.read_input(str(tmp_path))
    _same(c, back, ("nkx", "nky", "krhomax", "kxmax"))
