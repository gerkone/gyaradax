"""GX deck: TOML input writer and reader, and the references of a deck.

GX normalises lengths to L_ref (here the minor radius a, ``Rmaj = R / a``), velocities to
vt_ref = sqrt(T_ref / m_ref) (parameters.cu: ``vt = sqrt(temp / mass)``) and B to the
toroidal field at ``R_geo`` (``R_geo = Rmaj`` here, GKW's B_ref). So t_GKW = sqrt(2) t_GX / Rmaj
and rate_GKW = Rmaj rate_GX / sqrt(2). The binormal wavenumber follows GS2 (k_y = n q / (r b_u)
in rho_ref units for Miller, n q / r for s-alpha), hence kthrho = sqrt(2) b_u kfac ky_GX.
GX divides radial fluxes by the flux-surface average of abs(grad x) (geometry.cu, ``flux_fac``),
which ``flux_area`` multiplies back. Grid: ``ntheta = ns / (2 nperiod - 1)`` per poloidal
turn, ``nperiod`` and ``nky`` (ky = 0 included) as gyaradax, ``nkx`` de-aliased radial
modes, ``jtwist = sign(shat) (2 nperiod - 1) ikxspace`` (GX's twist_shift_geo_fac = 2 pi shat (2 nperiod - 1),
whose sign GX keeps for the link direction).
Velocity space is Hermite-Laguerre (``nhermite``, ``nlaguerre``), not a grid; the defaults
``nhermite = nvpar``, ``nlaguerre = nmu`` are only a starting point.
"""

from __future__ import annotations

from dataclasses import replace

import math
import os
from typing import Any, Mapping

import numpy as np

from gyaradax.interop.case import Case, Species, surface
from gyaradax.interop.units import SQRT2, Reference


def reference(case: Case, rhoc: float = 0.5) -> Reference:
    """GX references of a case written by :func:`write_input` with ``rhoc = r / a``."""
    s = surface(case)
    rmaj = rhoc / case.eps
    b_u = s.b_u if case.model == "miller" else 1.0
    return Reference("gx", length=1.0 / rmaj, velocity=1.0 / SQRT2, bfield=1.0,
                     binormal=SQRT2 * b_u * s.kfac, flux_area=s.grad_r)


def _toml(v: Any) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "true" if v else "false"
    if isinstance(v, str):
        return f'"{v}"'
    if isinstance(v, (list, tuple)):
        return "[ " + ", ".join(_toml(x) for x in v) + " ]"
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    return str(int(v))


def dumps(data: Mapping[str, Any]) -> str:
    """TOML text of a two-level dict (top-level scalars first, then tables)."""
    lines = [f"{k} = {_toml(v)}" for k, v in data.items() if not isinstance(v, Mapping)]
    for name, table in data.items():
        if isinstance(table, Mapping):
            lines += ["", f"[{name}]"] + [f" {k} = {_toml(v)}" for k, v in table.items() if v is not None]
    return "\n".join(lines) + "\n"


def unsupported(case: Case, rhoc: float = 0.5) -> list[str]:
    """What a GX deck written by :func:`deck_text` cannot express."""
    bad = []
    if case.gradp:
        bad.append("explicit Miller gradp (only a shared beta_prime is mapped)")
    if case.collisions is not None:
        bad.append("collisions (GX vnewk and its model are not mapped)")
    if case.nky == 1 or case.kxmax:
        bad.append("pure zonal or explicit radial mode (GX boxes use a nonzero ky and jtwist)")
    if case.model == "slab":
        bad.append("geometry slab (GX slab is not mapped)")
    if case.model == "circ":
        bad.append("geometry circ (GX has no Lapillonne model; gyaradax circ is not Miller kappa = 1)")
    if case.signB != 1.0 or case.signJ != 1.0:
        bad.append("signB or signJ != 1 (GX decks cannot set the orientation)")
    if case.betaprime != 0.0 and case.gradp_type != "beta_prime":
        bad.append("betaprime without gradp_type beta_prime (GX takes betaprim in the equilibrium too)")
    if case.betaprime != 0.0 and case.model == "s-alpha":
        bad.append("betaprime with s-alpha (GX s-alpha takes no pressure gradient here)")
    if case.ns % (2 * case.nperiod - 1):
        bad.append(f"ns = {case.ns} is not a multiple of 2 nperiod - 1 = {2 * case.nperiod - 1}")
    if case.model == "miller":
        m = case.miller()
        bad += [f"Miller {k} (GX miller has none)" for k in ("square", "ssquare", "Zmil", "dZmil") if m[k] != 0.0]
    if case.adiabatic and not math.isclose(case.ne_ad, sum(s.z * s.dens for s in case.species), rel_tol=1e-12):
        bad.append("Boltzmann electrons with n_e != sum z n")
    if case.adiabatic and (case.nlapar or case.nlbpar):
        bad.append("Boltzmann electrons with A_par or B_par")
    return bad


def deck_text(case: Case, native: Mapping[str, Mapping[str, Any]] | None = None, rhoc: float = 0.5) -> str:
    """GX input (TOML) of a supported case.

    Args:
        case: The case.
        native: Raw GX entries per table, applied last (``Dimensions.nhermite``, ``Dissipation``, ...).
        rhoc: r / a of the flux surface; sets ``Rmaj = rhoc / eps`` and so L_ref = a.

    Returns:
        The TOML text.
    """
    ref = reference(case, rhoc)
    rmaj = rhoc / case.eps
    nturn = 2 * case.nperiod - 1
    ky1 = float(case.ky[0] / ref.binormal)
    geometry: dict[str, Any] = {"geo_option": "miller" if case.model == "miller" else "s-alpha"}
    if case.model == "miller":
        m = case.miller()
        geometry.update(rhoc=rhoc, Rmaj=rmaj, R_geo=rmaj, qinp=abs(case.q), shat=case.shat, shift=m["dRmil"],
                        akappa=m["kappa"], akappri=m["skappa"] * m["kappa"] / rhoc, tri=m["delta"],
                        tripri=m["sdelta"] * math.sqrt(1.0 - m["delta"] ** 2) / rhoc,
                        betaprim=case.betaprime / rmaj)
    else:
        geometry.update(eps=case.eps, Rmaj=rmaj, qinp=abs(case.q), shat=case.shat, shift=0.0)
    data: dict[str, Any] = {
        "debug": False,
        "Dimensions": {"ntheta": case.ns // nturn, "nperiod": case.nperiod, "nky": case.nky, "nkx": case.nkx,
                       "nhermite": case.nvpar, "nlaguerre": case.nmu, "nspecies": case.nsp},
        "Domain": {"y0": 1.0 / ky1, "jtwist": int(math.copysign(nturn * case.ikxspace, case.shat)), "boundary": "linked"},
        "Physics": {"beta": case.beta if (case.nlapar or case.nlbpar) else 0.0, "nonlinear_mode": case.non_linear,
                    "fphi": 1.0, "fapar": 1.0 if case.nlapar else 0.0, "fbpar": 1.0 if case.nlbpar else 0.0},
        "Time": {"t_max": case.t_end / ref.time, "dt": case.dt / ref.time, "scheme": "rk4"},
        "Initialization": {"gaussian_init": not case.non_linear, "init_field": "density", "init_amp": 1.0e-10},
        "Geometry": geometry,
        "species": {"z": [s.z for s in case.species], "mass": [s.mass for s in case.species],
                    "dens": [s.dens for s in case.species], "temp": [s.temp for s in case.species],
                    "tprim": [s.rlt / rmaj for s in case.species], "fprim": [s.rln / rmaj for s in case.species],
                    "vnewk": [0.0 for _ in case.species],
                    "type": ["electron" if s.z < 0 else "ion" for s in case.species]},
        "Boltzmann": {"add_Boltzmann_species": case.adiabatic, "Boltzmann_type": "electrons",
                      "tau_fac": 1.0 / case.te_ad if case.adiabatic else 1.0},
        "Dissipation": {"closure_model": "none", "hypercollisions": True},
        "Diagnostics": {"nwrite": 100, "omega": not case.non_linear, "fluxes": True, "fields": False,
                        "moments": False, "free_energy": False},
    }
    for name, entries in (native or {}).items():
        data.setdefault(name, {}).update(entries)
    return dumps(data)


def input_unsupported(d: Mapping[str, Any]) -> list[str]:
    """GX features of a parsed input without a :class:`Case` counterpart."""
    dim, dom, phys, geo, spc = (d.get(k, {}) for k in ("Dimensions", "Domain", "Physics", "Geometry", "species"))
    boltz = d.get("Boltzmann", {})
    bad = []
    if any(float(v) != 0.0 for v in spc.get("vnewk", [])):
        bad.append("collisions (vnewk) are not mapped")
    opt = geo.get("geo_option", "miller")
    rmaj = float(geo.get("Rmaj", 1.0))
    if opt not in ("miller", "s-alpha"):
        bad.append(f"geo_option {opt!r}")
    if opt == "miller" and abs(float(geo.get("R_geo", rmaj)) - rmaj) > 1e-12 * rmaj:
        bad.append("R_geo != Rmaj (B_ref elsewhere than at R)")
    if opt == "s-alpha" and float(geo.get("betaprim", 0.0)) != 0.0:
        bad.append("s-alpha with betaprim (gyaradax s-alpha has no alpha_MHD term)")
    if float(phys.get("g_exb", 0.0)) != 0.0 or bool(phys.get("ExBshear", False)):
        bad.append("ExB shear (g_exb)")
    if bool(boltz.get("add_Boltzmann_species", False)) and str(boltz.get("Boltzmann_type", "electrons")) != "electrons":
        bad.append(f"Boltzmann_type {boltz.get('Boltzmann_type')!r} (only Boltzmann electrons are mapped)")
    nperiod = int(dim.get("nperiod", 1))
    nturn = 2 * nperiod - 1
    jtwist = abs(int(dom.get("jtwist", max(1, round(2 * math.pi * abs(float(geo.get("shat", 0.8))) * nturn)))))
    if dom.get("boundary", "linked") == "linked" and jtwist % nturn:
        bad.append(f"jtwist {jtwist} is not a multiple of 2 nperiod - 1 = {nturn}")
    if dom.get("boundary", "linked") != "linked":
        bad.append(f"boundary {dom.get('boundary')!r} (only linked is mapped)")
    return bad


def read_input(path: str, name: str | None = None) -> Case:
    """:class:`Case` of a GX input (TOML) with ``R_geo = Rmaj``.

    Args:
        path: Path to the ``.in`` file.
        name: Run name; the file stem by default.

    Returns:
        The case.
    """
    import tomllib

    with open(path, "rb") as f:
        d = tomllib.load(f)
    dim, dom, phys, tim, geo, spc = (d.get(k, {}) for k in ("Dimensions", "Domain", "Physics", "Time", "Geometry", "species"))
    boltz = d.get("Boltzmann", {})
    bad = input_unsupported(d)
    if bad:
        raise NotImplementedError(f"{path}: not mapped: " + "; ".join(bad))
    opt = geo.get("geo_option", "miller")
    rmaj = float(geo.get("Rmaj", 1.0))
    if opt == "miller":
        rhoc = float(geo.get("rhoc", 0.5))
        eps = rhoc / rmaj
        kappa = float(geo.get("akappa", 1.0))
        delta = float(geo.get("tri", 0.0))
        shape = {"kappa": kappa, "delta": delta, "square": 0.0, "skappa": float(geo.get("akappri", 0.0)) * rhoc / kappa,
                 "sdelta": float(geo.get("tripri", 0.0)) * rhoc / math.sqrt(1.0 - delta**2), "ssquare": 0.0,
                 "Zmil": 0.0, "dRmil": float(geo.get("shift", 0.0)), "dZmil": 0.0}
        model = "miller"
        betaprime = float(geo.get("betaprim", 0.0)) * rmaj
    else:
        eps = float(geo.get("eps", 0.167))
        rhoc = eps * rmaj
        shape, model, betaprime = {}, "s-alpha", 0.0
    nsp = int(dim.get("nspecies", 1))
    species = tuple(
        Species(float(spc["z"][i]), float(spc["mass"][i]), float(spc["temp"][i]), float(spc["dens"][i]),
                float(spc["tprim"][i]) * rmaj, float(spc["fprim"][i]) * rmaj)
        for i in range(nsp)
    )
    adiabatic = bool(boltz.get("add_Boltzmann_species", False))
    nperiod = int(dim.get("nperiod", 1))
    nturn = 2 * nperiod - 1
    beta = float(phys.get("beta", 0.0))
    # gx takes either the de-aliased mode counts or the real-space sizes (parameters.cu)
    nky = int(dim["nky"]) if "nky" in dim else 1 + (int(dim.get("ny", 4)) - 1) // 3
    nkx = int(dim["nkx"]) if "nkx" in dim else 1 + 2 * ((int(dim.get("nx", 1)) - 1) // 3)
    jtwist = abs(int(dom.get("jtwist", max(1, round(2 * math.pi * abs(float(geo.get("shat", 0.8))) * nturn)))))
    base = Case(name=name or os.path.splitext(os.path.basename(path))[0], species=species, adiabatic=adiabatic,
                te_ad=1.0 / float(boltz.get("tau_fac", 1.0)) if adiabatic else 1.0,
                ne_ad=sum(s.z * s.dens for s in species) if adiabatic else 1.0, model=model,
                q=float(geo.get("qinp", 1.4)), shat=float(geo.get("shat", 0.8)), eps=eps, shape=shape,
                beta=beta, betaprime=betaprime, gradp_type="beta_prime" if model == "miller" else None,
                nlapar=beta > 0 and float(phys.get("fapar", 1.0)) > 0, nlbpar=beta > 0 and float(phys.get("fbpar", 1.0)) > 0,
                ns=int(dim.get("ntheta", 32)) * nturn, nperiod=nperiod, nvpar=int(dim.get("nhermite", 32)),
                nmu=int(dim.get("nlaguerre", 8)), nkx=nkx, nky=nky, krhomax=1.0,
                ikxspace=jtwist // nturn, non_linear=bool(phys.get("nonlinear_mode", False)))
    ref = reference(base, rhoc)
    t_max = float(tim.get("t_max", 100.0)) * ref.time
    dt = float(tim.get("dt", 0.05)) * ref.time
    return replace(base, krhomax=(nky - 1) / float(dom.get("y0", 10.0)) * ref.binormal, dt=dt,
                      n_steps=max(1, int(round(t_max / dt))))


def input_rhoc(path: str) -> float:
    """r / a of a GX input: ``rhoc`` for Miller, ``eps * Rmaj`` for s-alpha."""
    import tomllib

    with open(path, "rb") as f:
        geo = tomllib.load(f).get("Geometry", {})
    if geo.get("geo_option", "miller") == "miller":
        return float(geo.get("rhoc", 0.5))
    return float(geo.get("eps", 0.167)) * float(geo.get("Rmaj", 1.0))
