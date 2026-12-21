"""GENE deck: ``parameters`` writer and reader, and the references of a deck.

Decks are written with L_ref = R_ref (``major_R = 1``), so lengths, gradients and B_ref
are GKW's. GENE's velocity is c_ref = sqrt(T_ref / m_ref) (doc/gene.tex, Normalizations),
hence rho_GENE = rho_ref / sqrt(2), t_GKW = sqrt(2) t_GENE and rate_GKW = rate_GENE / sqrt(2).
The binormal wavenumber is k_y = n / C_y: C_y = r / q for ``circular`` and ``s_alpha``
(geometry.F90) and C_y = d psi / dr = r b_u / q for ``miller`` (miller_geometry.F90, which
prints q / r d psi / dr as "B_unit/Bref conversion factor"), so kthrho = sqrt(2) kfac ky
(circular, s-alpha) and sqrt(2) kfac b_u ky (Miller). The flux-tube grid maps one to one:
``nz0 = ns`` over ``n_pol = 2 nperiod - 1`` poloidal turns, ``nx0 = nkx``, ``nexc = n_pol ikxspace``
(GENE's ``nexc`` is the kx shift over the whole z domain, ``lx = nexc / (n_pol shat kymin Cy q0 / x0)``),
``nv0 = nvpar``, ``nw0 = nmu``, ``lv = vpar_max`` (both in sqrt(2 T / m)), ``lw = vpar_max^2``;
the velocity grids themselves differ (GENE: equidistant v_par, Gauss-Laguerre mu).
"""

from __future__ import annotations

from dataclasses import replace

import math
import os
from typing import Any, Mapping

import numpy as np

from gyaradax.interop.case import COLLISION_TERM_DEFAULTS, ELECTRON_MASS_DEUTERIUM, Case, Species, surface
from gyaradax.interop.units import SQRT2, Reference
from gyaradax.io.gkw import as_bool as _gkw_bool
from gyaradax.io.gkw import as_float, parse_input_dat, species_blocks

GEOMETRY = {"circ": "circular", "s-alpha": "s_alpha", "miller": "miller", "slab": "slab"}
MILLER = {"kappa": "kappa", "delta": "delta", "square": "zeta", "skappa": "s_kappa", "sdelta": "s_delta",
          "ssquare": "s_zeta", "dRmil": "drR", "dZmil": "drZ"}


def reference(case: Case) -> Reference:
    """GENE references of a case written by :func:`deck_text` (L_ref = R_ref, B_ref = GKW's)."""
    s = surface(case)
    binormal = SQRT2 * s.kfac * (s.b_u if case.model == "miller" else 1.0)
    # gene nrg fluxes are <Gamma . grad x> with x = r (norm_flux_projection = F)
    return Reference("gene", length=1.0, velocity=1.0 / SQRT2, bfield=1.0, binormal=binormal)


def as_bool(value: Any, default: bool) -> bool:
    # gene writes .t. / .f.
    if isinstance(value, str) and value.strip().lower() in (".t.", ".f."):
        return value.strip().lower() == ".t."
    return _gkw_bool(value, default)


def _f(x: float) -> str:
    return f"{float(x):.12g}"


def _b(x: bool) -> str:
    return ".t." if x else ".f."


def _block(name: str, entries: Mapping[str, Any]) -> list[str]:
    lines = [f"&{name}"]
    for k, v in entries.items():
        if v is None:
            continue
        if isinstance(v, (bool, np.bool_)):
            v = _b(bool(v))
        elif isinstance(v, str):
            v = f"'{v}'"
        elif isinstance(v, (float, np.floating)):
            v = _f(v)
        lines.append(f"{k} = {v}")
    return lines + ["/", ""]


def unsupported(case: Case) -> list[str]:
    """What a GENE deck written by :func:`deck_text` cannot express."""
    bad = []
    if case.gradp:
        bad.append("explicit Miller gradp (only a shared beta_prime is mapped)")
    if case.model not in GEOMETRY:
        bad.append(f"geometry {case.model!r}")
    if case.model == "slab" and (case.shat != 0.0 or case.nperiod != 1):
        bad.append("slab with magnetic shear or multiple poloidal turns")
    if case.nky == 1 and (case.non_linear or case.nkx != 1):
        bad.append("pure zonal GENE decks require a single linear radial mode")
    if case.kxmax and case.nky != 1:
        bad.append("explicit kxmax is mapped only for a single zonal mode")
    if case.adiabatic:
        ion = case.species[0]
        # adiabatic_response_base.F90: electron temperature = first species, density = sum z n
        if not math.isclose(case.te_ad, ion.temp, rel_tol=1e-12):
            bad.append("adiabatic electrons with T_e != T of the first species")
        if not math.isclose(case.ne_ad, sum(s.z * s.dens for s in case.species), rel_tol=1e-12):
            bad.append("adiabatic electrons with n_e != sum z n")
    if case.collisions is not None and not case.collisions.get("freq_override", False):
        bad.append("collisions without freq_override (Coulomb-log references are not mapped)")
    if case.collisions is not None:
        if case.has_extra_collision_background:
            bad.append("explicit collision backgrounds")
        elif case.adiabatic and case.electron.mass != ELECTRON_MASS_DEUTERIUM:
            bad.append("nonstandard adiabatic electron collision mass")
        for key, default in COLLISION_TERM_DEFAULTS.items():
            if not case.collisions.get(key, default):
                bad.append(f"collisions with {key} disabled (GENE interop requires Landau with Xu-Rosenbluth conservation)")
    if case.model == "miller" and case.miller()["Zmil"] != 0.0:
        bad.append("Miller elevation Zmil (GENE major_Z) is not mapped")
    return bad


def deck_text(case: Case, native: Mapping[str, Mapping[str, Any]] | None = None, minor_r: float | None = None) -> str:
    """GENE ``parameters`` text of a supported case.

    Linear cases (``non_linear`` false) drop the ky = 0 row: ``nky0 = nky - 1`` with
    ``kymin`` the first nonzero mode. Dissipation is GENE's own (``hyp_z``, ``hyp_v``,
    defaults 0 and 0.2 here), gyaradax's ``disp_*`` are not mapped. Collisions use
    ``collision_op = 'landau'`` with ``coll = coll_freq / 2^1.5`` (doc/gene.tex key ``coll``).

    Args:
        case: The case.
        native: Raw GENE entries per namelist, applied last (resolution, ``hyp_z``, ``dt_max``, ...);
            ``species`` takes a list of dicts, one per species.
        minor_r: a / R_ref; ``2 eps`` (r / a = 0.5) by default. It only enters ``rhostar``-type
            outputs of a flux-tube run.

    Returns:
        The file text.
    """
    ref = reference(case)
    linear = not case.non_linear
    zonal = case.nky == 1
    box = {
        "n_spec": case.nsp,
        "nx0": case.nkx,
        "nky0": max(1, case.nky - int(linear)),
        "nz0": case.ns,
        "nv0": case.nvpar,
        "nw0": case.nmu,
        "kymin": 0.0 if zonal else float(case.ky[0] / ref.binormal),
        "lv": case.vpar_max,
        "lw": case.vpar_max**2,
        # adapt_lx true ignores nexc in linear runs (lx from nexc 1)
        "adapt_lx": False,
        "nexc": (2 * case.nperiod - 1) * case.ikxspace,
    }
    if zonal:
        kx = case.kxmax / ref.kperp
        box.update(ky0_ind=0, nexc=0, kx_center=kx)
        if kx > 0.0:
            box["lx"] = 2 * math.pi / kx
    general = {
        "nonlinear": case.non_linear,
        "comp_type": "IV",
        "timescheme": "RK4",
        "calc_dt": True,
        "dt_max": case.dt / ref.time,
        "timelim": 86000,
        "ntimesteps": 1000000000,
        "simtimelim": case.t_end / ref.time,
        "beta": case.beta if case.nlapar else 0.0,
        "bpar": case.nlbpar,
        "debye2": 0.0,
        "collision_op": "none" if case.collisions is None else "landau",
        "coll": 0.0 if case.collisions is None else float(case.collisions["freq"]) / 2**1.5,
        "hyp_z": 0.0,
        "hyp_v": 0.2,
        "init_cond": "alm" if linear else "ppj",
    }
    if case.collisions is not None:
        general["coll_cons_model"] = "xu_rosenbluth"
    in_out = {"diagdir": "./", "read_checkpoint": False, "write_checkpoint": False, "istep_nrg": 10,
              "istep_omega": 20 if linear else 0, "istep_field": 100, "istep_mom": 0, "istep_energy": 0,
              "istep_vsp": 0, "istep_schpt": 0, "write_std": True}
    geometry: dict[str, Any] = {
        "magn_geometry": GEOMETRY[case.model],
        "q0": abs(case.q),
        "shat": case.shat,
        "trpeps": case.eps,
        "major_R": 1.0,
        "minor_r": 2.0 * case.eps if minor_r is None else minor_r,
        "n_pol": 2 * case.nperiod - 1,
        "dpdx_term": "full_drift" if case.drift_gradp_type == "full_drift" else "gradB_eq_curv",
        "dpdx_pm": -case.betaprime,
        # gkw's toroidal angle is clockwise from above, so signb, signj are the clockwise signs of B_t, I_p
        "sign_Ip_CW": int(case.signJ),
        "sign_Bt_CW": int(case.signB),
    }
    if case.model == "slab":
        geometry = {"magn_geometry": "slab", "major_R": 1.0, "parscale": abs(case.q)}
    if case.model == "miller":
        m = case.miller()
        geometry.update({MILLER[k]: m[k] for k in MILLER})
        geometry["amhd"] = -case.q**2 * case.betaprime if case.gradp_type == "beta_prime" else 0.0
    elif case.model == "s-alpha":
        geometry["amhd"] = 0.0
    species = []
    for i, sp in enumerate(case.species):
        name = "electrons" if sp.z < 0 else ("ions" if i == 0 else f"ions{i + 1}")
        species.append({"name": name, "omn": sp.rln, "omt": sp.rlt, "mass": sp.mass, "temp": sp.temp,
                        "dens": sp.dens, "charge": sp.z})
    nml = {"parallelization": {"n_procs_s": -1, "n_procs_v": -1, "n_procs_w": -1, "n_procs_x": -1,
                               "n_procs_y": -1, "n_procs_z": -1},
           "box": box, "in_out": in_out, "general": general, "geometry": geometry}
    for name, entries in (native or {}).items():
        if name == "species":
            for i, e in enumerate(entries):
                species[i].update(e)
            continue
        nml.setdefault(name, {}).update(entries)
    lines: list[str] = []
    for name, entries in nml.items():
        lines += _block(name, entries)
    for sp in species:
        lines += _block("species", sp)
    lines += _block("units", {})
    return "\n".join(lines)


def parameters_unsupported(inp: Mapping[str, Any]) -> list[str]:
    """GENE features of a parsed ``parameters`` file without a :class:`Case` counterpart."""
    box, gen, geo = (inp.get(k, {}) for k in ("box", "general", "geometry"))
    bad = []
    if as_float(geo.get("major_r"), 1.0) != 1.0:
        bad.append("major_R != 1 (only L_ref = R is read)")
    if str(geo.get("magn_geometry", "")).strip("'\" ").lower() not in GEOMETRY.values():
        bad.append(f"magn_geometry {geo.get('magn_geometry')!r}")
    model = str(geo.get("magn_geometry", "")).strip("'\" ").lower()
    if model == "s_alpha" and as_float(geo.get("amhd"), 0.0) != 0.0:
        bad.append("s_alpha with amhd != 0 (gyaradax s-alpha has no alpha_MHD term)")
    if model == "miller" and as_float(geo.get("major_z"), 0.0) != 0.0:
        bad.append("Miller major_Z")
    dpdx = as_float(geo.get("dpdx_pm"), 0.0)
    if dpdx < 0.0 and dpdx != -1.0:
        bad.append(f"dpdx_pm = {dpdx} (only -1, from beta and gradients, or >= 0 is mapped)")
    for key in ("exbrate", "pfsrate"):
        if as_float(gen.get(key), 0.0) != 0.0:
            bad.append(f"{key} (flow shear)")
    for key in ("with_coriolis", "with_centrifugal"):
        if as_bool(gen.get(key, False), False):
            bad.append(f"{key} (rotation)")
    if as_float(box.get("kx_center"), 0.0) != 0.0 and not _single_zonal(box, gen):
        bad.append("kx_center (ballooning angle)")
    collision_op = str(gen.get("collision_op", "landau")).strip("'\" ").lower()
    if as_float(gen.get("coll"), 0.0) > 0.0 and collision_op != "none":
        if collision_op != "landau":
            bad.append(f"collision_op {collision_op!r} (only Landau is mapped)")
        elif str(gen.get("coll_cons_model", "")).strip("'\" ").lower() != "xu_rosenbluth":
            bad.append("coll_cons_model must be xu_rosenbluth for Landau collisions")
    if "n0_global" in box:
        bad.append("n0_global (twist phase)")
    return bad


def _single_zonal(box: Mapping[str, Any], general: Mapping[str, Any]) -> bool:
    return (
        not as_bool(general.get("nonlinear", False), False)
        and int(box.get("nky0", 1)) == 1
        and int(box.get("nx0", 1)) == 1
        and as_float(box.get("kymin"), 0.1) == 0.0
        and int(box.get("ky0_ind", 1)) == 0
    )


def read_parameters(path: str, name: str | None = None) -> Case:
    """:class:`Case` of a GENE ``parameters`` file with L_ref = R_ref (``major_R = 1``).

    Args:
        path: Path to ``parameters``.
        name: Run name; the directory name by default.

    Returns:
        The case.
    """
    inp = parse_input_dat(path)
    box, gen, geo = (inp.get(k, {}) for k in ("box", "general", "geometry"))
    bad = parameters_unsupported(inp)
    if bad:
        raise NotImplementedError(f"{path}: not mapped: " + "; ".join(bad))
    model = {v: k for k, v in GEOMETRY.items()}[str(geo.get("magn_geometry", "")).strip("'\" ").lower()]
    blocks = species_blocks(inp)
    nsp = int(box.get("n_spec", len(blocks)))
    species = tuple(
        Species(as_float(b.get("charge"), 1.0), as_float(b.get("mass"), 1.0), as_float(b.get("temp"), 1.0),
                as_float(b.get("dens"), 1.0), as_float(b.get("omt"), 0.0), as_float(b.get("omn"), 0.0))
        for b in blocks[:nsp]
    )
    adiabatic = not any(s.z < 0 for s in species)
    shape: dict[str, float] = {}
    gradp_type = None
    if model == "miller":
        shape = {k: as_float(geo.get(n.lower()), 1.0 if k == "kappa" else 0.0) for k, n in MILLER.items()}
        shape["Zmil"] = 0.0
    q = abs(as_float(geo.get("parscale" if model == "slab" else "q0"), 1.0))
    dpdx = as_float(geo.get("dpdx_pm"), 0.0)
    beta = as_float(gen.get("beta"), 0.0)
    # dpdx_pm = -1: gene takes beta sum n T (omn + omt)
    betaprime = -dpdx if dpdx != -1.0 else -beta * sum(s.dens * s.temp * (s.rln + s.rlt) for s in species)
    amhd = as_float(geo.get("amhd"), 0.0)
    if model == "miller" and amhd != 0.0:
        if not math.isclose(amhd, -q**2 * betaprime, rel_tol=1e-9, abs_tol=1e-14):
            raise NotImplementedError(f"{path}: Miller amhd = {amhd:g} differs from -q^2 betaprime")
        gradp_type = "beta_prime"
    linear = not as_bool(gen.get("nonlinear", False), False)
    nkyg = int(box.get("nky0", 1))
    zonal = _single_zonal(box, gen)
    nky = 1 if zonal else nkyg + int(linear)
    coll = as_float(gen.get("coll"), 0.0)
    collision_op = str(gen.get("collision_op", "landau")).strip("'\" ").lower()
    collisions = None
    if coll > 0 and collision_op == "landau":
        collisions = {
            "freq_override": True, "freq": coll * 2**1.5,
            **dict.fromkeys(COLLISION_TERM_DEFAULTS, True),
        }
    ion = species[0]
    base = Case(name=name or os.path.basename(os.path.dirname(os.path.abspath(path))), species=species,
                adiabatic=adiabatic, te_ad=ion.temp if adiabatic else 1.0,
                ne_ad=sum(s.z * s.dens for s in species) if adiabatic else 1.0, model=model,
                q=q, shat=as_float(geo.get("shat"), 0.0), eps=as_float(geo.get("trpeps"), 0.0), shape=shape,
                signB=float(int(geo.get("sign_bt_cw", 1))), signJ=float(int(geo.get("sign_ip_cw", 1))),
                beta=beta, betaprime=betaprime, gradp_type=gradp_type,
                drift_gradp_type="full_drift" if str(geo.get("dpdx_term", "full_drift")).strip("'\" ") == "full_drift" else "curv_only",
                nlapar=beta > 0, nlbpar=as_bool(gen.get("bpar", False), False), collisions=collisions,
                ns=int(box.get("nz0", 16)), nperiod=(int(geo.get("n_pol", 1)) + 1) // 2,
                nvpar=int(box.get("nv0", 32)), nmu=int(box.get("nw0", 8)), vpar_max=as_float(box.get("lv"), 3.0),
                nkx=int(box.get("nx0", 1)), nky=nky, krhomax=1.0,
                ikxspace=max(1, abs(int(box.get("nexc", 1))) // int(geo.get("n_pol", 1))),
                non_linear=not linear)
    ref = reference(base)
    kymin = as_float(box.get("kymin"), 0.1)
    t_end = as_float(gen.get("simtimelim"), 100.0) * ref.time
    dt = as_float(gen.get("dt_max"), t_end / base.n_steps / ref.time) * ref.time
    return replace(
        base,
        krhomax=kymin * ref.binormal * (nky - 1),
        kxmax=as_float(box.get("kx_center"), 0.0) * ref.kperp if zonal else 0.0,
        dt=dt,
        n_steps=max(1, int(round(t_end / dt))),
    )
