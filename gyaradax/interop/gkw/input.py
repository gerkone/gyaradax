"""GKW deck: ``input.dat`` writer and reader.

gyaradax uses GKW's normalisation and names, so the units are the identity and the
grid maps one to one (gyaradax is a GKW mode box). The writer always writes a mode box
(``mode_box = .true.``); the reader also takes single-mode inputs (``mode_box = .false.``,
``kthrho``), which become ``nky = 2`` with ``krhomax = kthrho``.
"""

from __future__ import annotations

import itertools
import math
import os
from typing import Any, Mapping

import numpy as np

from gyaradax.geometry.spec import GRADP_TYPES
from gyaradax.interop.case import ELECTRON_MASS_DEUTERIUM, Case, Species
from gyaradax.io.gkw import as_bool, as_float, parse_input_dat, resolve_betaprime, species_blocks

GEOM_TYPES = {"circ": "circ", "s-alpha": "s-alpha", "miller": "miller"}
MILLER_NAMES = {"kappa": "kappa", "delta": "delta", "square": "square", "skappa": "skappa", "sdelta": "sdelta",
                "ssquare": "ssquare", "Zmil": "zmil", "dRmil": "drmil", "dZmil": "dzmil"}
COLLISION_NAMES = {"freq_override": "freq_override", "freq": "coll_freq", "rref": "rref", "nref": "nref",
                   "tref": "tref", "pitch_angle": "pitch_angle", "en_scatter": "en_scatter",
                   "friction": "friction_coll", "mass_conserve": "mass_conserve",
                   "mom_conservation": "mom_conservation", "ene_conservation": "ene_conservation"}


def _fmt(v: Any) -> str:
    if isinstance(v, (bool, np.bool_)):
        return ".true." if v else ".false."
    if isinstance(v, str):
        return f"'{v}'"
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    return str(int(v))


def namelist(name: str, entries: Mapping[str, Any]) -> str:
    body = "\n".join(f" {k} = {_fmt(v)}" for k, v in entries.items() if v is not None)
    return f"&{name}\n{body}\n/\n"


def decomposition(nsp: int, ns: int, nmu: int, nvpar: int, max_ranks: int, *, collisions: bool) -> dict[str, int]:
    """Largest MPI decomposition with at most ``max_ranks`` ranks and at least 4 points per rank on s and vpar.

    Args:
        nsp: Kinetic species.
        ns, nmu, nvpar: Grid sizes.
        max_ranks: Upper bound on the rank count.
        collisions: Whether the collision stencil needs two mu points per rank.

    Returns:
        ``n_procs_*`` entries of ``&gridsize`` (``n_procs_sp`` only for several species).
    """

    def divisors(n):
        return [d for d in range(1, n + 1) if n % d == 0]

    best = None
    for ps, pm, pv in itertools.product(divisors(ns), divisors(nmu), divisors(nvpar)):
        if ns // ps < 4 or nvpar // pv < 4 or (collisions and pm > 1 and nmu // pm < 2):
            continue
        n = ps * pm * pv * nsp
        key = (n, pm, ps)
        if n <= max_ranks and (best is None or key > best[0]):
            best = (key, ps, pm, pv)
    if best is None:
        raise ValueError(f"no GKW decomposition fits in {max_ranks} ranks")
    _, ps, pm, pv = best
    out = {"n_procs_s": ps, "n_procs_mu": pm, "n_procs_vpar": pv}
    if nsp > 1:
        out["n_procs_sp"] = nsp
    return out


def unsupported(case: Case, max_ranks: int = 32) -> list[str]:
    """What a GKW ``input.dat`` written by :func:`deck_text` cannot express."""
    bad = []
    if case.model not in GEOM_TYPES:
        bad.append(f"geometry {case.model!r}")
    if case.nky == 1:
        bad.append("pure zonal case (the GKW mode box uses a nonzero ky to define radial spacing)")
    if case.kxmax:
        bad.append("explicit kxmax (GKW mode boxes use shear and ikxspace)")
    if any(case.dissipation.get(key, 0) for key in ("disp_par_conserve", "disp_par_conserve_kycut")):
        bad.append("disp_par_conserve or disp_par_conserve_kycut (no GKW mapping)")
    if case.dissipation.get("idisp", 2) not in (1, 2):
        bad.append("idisp outside 1 and 2 (GKW negative values change the derivative order)")
    if case.collisions and case.collisions.get("freq_override"):
        first_ion = next((sp for sp in case.species if sp.z > 0), None)
        if first_ion is None or first_ion.z != 1.0:
            bad.append("GKW freq_override requires a singly charged reference ion")
    return bad


def deck_species(case: Case) -> tuple[Species, ...]:
    """Kinetic species in GKW export order, with the collision reference first."""
    species = case.species
    if not (case.collisions and case.collisions.get("freq_override")):
        return species
    for i, sp in enumerate(species):
        if sp.z > 0:
            return (sp, *species[:i], *species[i + 1:])
    raise ValueError(f"{case.name}: GKW freq_override requires a reference ion")


def deck_text(case: Case, native: Mapping[str, Mapping[str, Any]] | None = None, max_ranks: int = 32) -> str:
    """GKW ``input.dat`` text of a case (a mode box).

    Args:
        case: The case.
        native: Namelist entries added last, ``{namelist: {key: value}}`` (e.g. diagnostics).
        max_ranks: Upper bound on the MPI ranks of the decomposition.

    Returns:
        The ``input.dat`` text.
    """
    nx = 2 * ((case.nkx - 1) // 2) + 1
    ntime = max(1, math.ceil(case.n_steps / case.naverage))
    diss = dict(case.dissipation)
    control = {
        "silent": True,
        "order_of_the_scheme": "fourth_order",
        "parallel_boundary_conditions": "open",
        "read_file": False,
        "non_linear": case.non_linear,
        "zonal_adiabatic": case.adiabatic,
        "method": "EXP",
        "meth": 2,
        "dtim": case.dt,
        "ntime": ntime,
        "naverage": case.naverage,
        "nlapar": case.nlapar,
        "nlbpar": case.nlbpar,
        "collisions": case.collisions is not None,
        "disp_par": diss.get("disp_par", 1.0),
        "disp_vp": diss.get("disp_vp", 0.2),
        "disp_x": diss.get("disp_x", 0.1),
        "disp_y": diss.get("disp_y", 0.1),
        "io_format": "ascii",
        "io_legacy": True,
        "normalized": not case.non_linear,
    }
    if not case.non_linear:
        control["normalize_per_toroidal_mode"] = True
    gridsize = {
        "nx": nx,
        "n_s_grid": case.ns,
        "n_mu_grid": case.nmu,
        "n_vpar_grid": case.nvpar,
        "nmod": case.nky,
        "nperiod": case.nperiod,
        "number_of_species": case.nsp,
        "vpmax": case.vpar_max,
        # gyaradax's mu grid ends at v_perp = vpar_max, gkw's at sqrt(2 mumax) (velocitygrid.f90)
        "mumax": case.vpar_max**2 / 2,
        **decomposition(case.nsp, case.ns, case.nmu, case.nvpar, max_ranks, collisions=case.collisions is not None),
    }
    mode = {"mode_box": True, "krhomax": case.krhomax, "ikxspace": case.ikxspace}
    geom = {"geom_type": GEOM_TYPES[case.model], "q": case.q, "shat": case.shat, "eps": case.eps,
            "signb": int(case.signB), "signj": int(case.signJ)}
    if case.model == "miller":
        geom.update({MILLER_NAMES[k]: v for k, v in case.miller().items()})
        if case.gradp_type is not None:
            geom["gradp_type"] = case.gradp_type
        if case.gradp_type != "beta_prime":
            # gkw requires gradp for an unshifted equilibrium
            geom["gradp"] = 0.0 if case.gradp is None else case.gradp
    spc = {"beta_type": "ref", "beta_ref": case.beta, "betaprime_type": "ref", "betaprime_ref": case.betaprime,
           "adiabatic_electrons": case.adiabatic, "finit": "cosine2", "amp_init": 1.0e-4}
    if case.drift_gradp_type != "full_drift":
        spc["drift_gradp_type"] = case.drift_gradp_type
    sections = {
        "control": control, "gridsize": gridsize, "mode": mode,
        "geom": geom, "spcgeneral": spc,
    }
    if "idisp" in diss:
        sections["linear_term_switches"] = {"idisp": int(diss["idisp"])}
    species = [
        {"mass": sp.mass, "z": sp.z, "temp": sp.temp, "dens": sp.dens,
         "rlt": sp.rlt, "rln": sp.rln, "uprim": 0.0}
        for sp in deck_species(case)
    ]
    if case.adiabatic:
        # gkw reads the adiabatic electron after the kinetic species
        ion = case.species[0]
        rln = sum(s.z * s.dens * s.rln for s in case.species) / sum(
            s.z * s.dens for s in case.species
        )
        species.append({"mass": ELECTRON_MASS_DEUTERIUM, "z": -1.0, "temp": case.te_ad,
                        "dens": case.ne_ad, "rlt": ion.rlt, "rln": rln, "uprim": 0.0})
    if case.collisions is not None:
        coll = {COLLISION_NAMES[k]: v for k, v in case.collisions.items() if k in COLLISION_NAMES}
        coll.setdefault("freq_override", False)
        sections["collisions"] = coll
    sections["rotation"] = {"vcor": 0.0, "shear_rate": 0.0}
    sections["diagnostic"] = {"lcalc_freq": True, "lcalc_fluxes": True}
    for name, entries in (native or {}).items():
        sections.setdefault(name, {}).update(entries)
    # gkw reads the species blocks immediately after spcgeneral
    text = ""
    for name, entries in sections.items():
        text += namelist(name, entries)
        if name == "spcgeneral":
            text += "".join(namelist("species", sp) for sp in species)
    return text


def _str(v: Any, default: str) -> str:
    return str(v if v is not None else default).strip().strip("'\"").lower()


def read_input(path: str, name: str | None = None) -> Case:
    """:class:`Case` of a GKW ``input.dat``.

    Args:
        path: Path to ``input.dat``.
        name: Run name; the directory name by default.

    Returns:
        The case.
    """
    inp = parse_input_dat(path)
    ctrl, grid, mode, geo, spc = (inp.get(k, {}) for k in ("control", "gridsize", "mode", "geom", "spcgeneral"))
    rot = inp.get("rotation", {})
    linear = inp.get("linear_term_switches", {})
    bad = [f"rotation {k} != 0" for k in ("vcor", "shear_rate") if as_float(rot.get(k), 0.0) != 0.0]
    bad += [f"species {i + 1} uprim != 0 (toroidal flow gradient)" for i, b in enumerate(species_blocks(inp)) if as_float(b.get("uprim"), 0.0) != 0.0]
    if _str(ctrl.get("method"), "exp") != "exp" or int(ctrl.get("meth", 2)) != 2:
        bad.append("time integrator other than EXP with meth = 2 (RK4)")
    if int(linear.get("idisp", 2)) not in (1, 2):
        bad.append("idisp outside 1 and 2 (GKW negative values change the derivative order)")
    if bad:
        raise NotImplementedError(f"{path}: not mapped: " + "; ".join(bad))
    nsp = int(grid.get("number_of_species", 1))
    adiabatic = as_bool(spc.get("adiabatic_electrons", grid.get("adiabatic_electrons", False)), False)
    blocks = species_blocks(inp)
    species = tuple(
        Species(*(as_float(b.get(k), d) for k, d in (("z", 1.0), ("mass", 1.0), ("temp", 1.0), ("dens", 1.0), ("rlt", 0.0), ("rln", 0.0))))
        for b in blocks[:nsp]
    )
    te_ad = ne_ad = 1.0
    if adiabatic:
        ele = blocks[nsp] if len(blocks) > nsp else {}
        te_ad = as_float(ele.get("temp"), species[0].temp)
        ne_ad = as_float(ele.get("dens"), species[0].z * species[0].dens)
    vpmax = as_float(grid.get("vpmax"), 3.0)
    if not math.isclose(as_float(grid.get("mumax"), 4.5), vpmax**2 / 2, rel_tol=1e-9):
        raise NotImplementedError(f"{path}: gyaradax takes mumax = vpmax^2 / 2, got mumax {grid.get('mumax', 4.5)}")
    model = _str(geo.get("geom_type"), "s-alpha")
    if model not in GEOM_TYPES:
        raise NotImplementedError(f"{path}: geom_type {model!r} is not mapped")
    shape = {}
    gradp_type = gradp = None
    if model == "miller":
        shape = {k: as_float(geo.get(n), 1.0 if k == "kappa" else 0.0) for k, n in MILLER_NAMES.items()}
        gp = _str(geo.get("gradp_type"), "alpha_mhd")
        if gp not in GRADP_TYPES:
            raise NotImplementedError(f"{path}: gradp_type {gp!r} is not mapped")
        value = as_float(geo.get("gradp"), 0.0)
        if "gradp_type" in geo or value != 0.0:
            gradp_type = gp
            if gp != "beta_prime":
                gradp = value
    if as_bool(mode.get("mode_box", False), False):
        nky = int(grid.get("nmod", 2))
        krhomax = as_float(mode.get("krhomax"), 1.4)
        ikxspace = int(mode.get("ikxspace", 5))
    else:
        if int(grid.get("nmod", 1)) != 1:
            raise NotImplementedError(f"{path}: mode_box false with nmod > 1")
        krhomax = as_float(mode.get("kthrho"), 0.3)
        nky, ikxspace = 2, 1
        if as_float(mode.get("chin"), 0.0) != 0.0:
            raise NotImplementedError(f"{path}: chin (ballooning angle) has no gyaradax counterpart")
    collisions = None
    if as_bool(ctrl.get("collisions", False), False):
        coll = inp.get("collisions", {})
        names = {v: k for k, v in COLLISION_NAMES.items()}
        collisions = {}
        for gk, ck in names.items():
            if gk in coll:
                numeric = ck in ("freq", "rref", "nref", "tref")
                collisions[ck] = float(coll[gk]) if numeric else as_bool(coll[gk], False)
    ntime = int(ctrl.get("ntime", 100))
    naverage = int(ctrl.get("naverage", 100))
    diss = {k: as_float(ctrl.get(k), d) for k, d in (("disp_par", 1.0), ("disp_vp", 0.2), ("disp_x", 0.0), ("disp_y", 0.0))}
    if "idisp" in linear:
        diss["idisp"] = int(linear["idisp"])
    beta = as_float(spc.get("beta_ref", spc.get("beta")), 0.0)
    return Case(
        name=name or os.path.basename(os.path.dirname(os.path.abspath(path))),
        species=species,
        adiabatic=adiabatic,
        te_ad=te_ad,
        ne_ad=ne_ad,
        model=model,
        q=as_float(geo.get("q"), 2.0),
        shat=as_float(geo.get("shat"), 1.0),
        eps=as_float(geo.get("eps"), 0.16666),
        shape=shape,
        signB=as_float(geo.get("signb"), 1.0),
        signJ=as_float(geo.get("signj"), 1.0),
        beta=beta,
        betaprime=resolve_betaprime(inp),
        gradp_type=gradp_type,
        gradp=gradp,
        drift_gradp_type=_str(spc.get("drift_gradp_type"), "full_drift"),
        nlapar=as_bool(ctrl.get("nlapar", True), True),
        nlbpar=as_bool(ctrl.get("nlbpar", False), False),
        collisions=collisions,
        ns=int(grid.get("n_s_grid", 16)),
        nperiod=int(grid.get("nperiod", 1)),
        nvpar=int(grid.get("n_vpar_grid", 32)),
        nmu=int(grid.get("n_mu_grid", 8)),
        vpar_max=vpmax,
        nkx=int(grid.get("nx", 1)),
        nky=nky,
        krhomax=krhomax,
        ikxspace=ikxspace,
        dt=as_float(ctrl.get("dtim"), 0.01),
        n_steps=ntime * naverage,
        naverage=naverage,
        non_linear=as_bool(ctrl.get("non_linear", False), False),
        dissipation=diss,
    )
