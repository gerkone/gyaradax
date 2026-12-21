"""CGYRO deck: ``input.cgyro`` reader (with CGYRO's defaults), :class:`Case` of a deck, and the deck of a case.

The reader resolves ``input.cgyro.gen`` (or ``input.cgyro`` on top of CGYRO's defaults) into a
:class:`CgyroDeck`. The reader and writer use the same :class:`Reference` factors: a = R_ref / RMAJ with RMIN = r / a (0.5 by default),
CGYRO's T_norm, m_norm, n_norm = gyaradax's references, c_s = v_th,ref / sqrt(2), B_unit = b_u B_ref,
KY = kthrho / (sqrt(2) b_u kfac), BETAE_UNIT = beta n_e T_e / b_u^2 and beta_* = -betaprime / (RMAJ b_u^2).
Grids: ``N_THETA = ns / (2 nperiod - 1)``, ``N_RADIAL = max(2, nkx (2 nperiod - 1) - 1)`` (CGYRO's even Fourier grid), ``BOX_SIZE = ikxspace``, ``N_XI = nvpar / 2``,
``N_ENERGY = nmu``, ``E_MAX = vpar_max^2``; read back, ``ns = N_THETA``, ``nperiod = 1``,
``nkx = N_RADIAL + 1``, ``nvpar = 2 N_XI``, ``nmu = N_ENERGY`` and ``vpar_max = sqrt(E_MAX)``
(a starting point, not a converged grid). Velocity grids are CGYRO's own (Legendre in xi, polynomial
in energy), so only the counts carry over. Features without a :class:`Case` counterpart raise.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace
from typing import Any, Mapping

from gyaradax.interop.case import COLLISION_TERM_DEFAULTS, Case, Species as CaseSpecies, surface
from gyaradax.interop.units import SQRT2, Reference


# cgyro/bin/cgyro_parse.py defaults (gacode 925525eb), "*" marks a vector over 11 species
_DEFAULTS_TABLE = """
N_ENERGY 8  N_XI 16  N_THETA 24  N_RADIAL 4  N_TOROIDAL 1  N_FIELD 1
E_MAX 8.0  ALPHA_POLY 0.0  E_FIX 2  DELTA_T_METHOD 0  DELTA_T 0.01  ERROR_TOL 6e-5
MAX_TIME 100.0  PRINT_STEP 100  RESTART_STEP 10  RESTART_PRESERVATION_MODE 3  MPIIO_STRIPE_FACTOR 0
MPIIO_SMALL_STRIPE_FACTOR 0  FREQ_TOL 0.001  UP_RADIAL 1.0  UP_THETA 1.0  UP_ALPHA 0.0  NUP_RADIAL 3
NUP_THETA 3  NUP_ALPHA 3  N_WAVE 2  CONSTANT_STREAM_FLAG 1  EXPLICIT_TRAP_FLAG 0  KY 0.3  BOX_SIZE 1
IPCCW -1.0  BTCCW -1.0  SILENT_FLAG 0  PROFILE_MODEL 1  EQUILIBRIUM_MODEL 2  COLLISION_MODEL 4
COLLISION_MOM_RESTORE 1  COLLISION_ENE_RESTORE 1  COLLISION_ENE_DIFFUSION 1  COLLISION_KPERP 1
COLLISION_FIELD_MODEL 1  COLLISION_ION_MODEL 0  COLLISION_PRECISION_MODE 0  COLLISION_TEST_MODE 0
COLLISION_FIELD_MAX_L -2  COLLISION_TEST_MAX_L -2  Z_EFF 1.0  Z_EFF_METHOD 2  ZF_TEST_MODE 0
NONLINEAR_FLAG 0  AE_FLAG 0  TEMP_AE 1.0  DENS_AE 1.0  MASS_AE 0.0002724486  DLNTDR_AE 1.0
DLNNDR_AE 1.0  LAMBDA_STAR 0.0  H_PRINT_FLAG 0  MOMENT_PRINT_FLAG 0  GFLUX_PRINT_FLAG 0
FIELD_PRINT_FLAG 0  AMP0 0.0  AMP 0.1  GAMMA_E 0.0  GAMMA_P 0.0  MACH 0.0  ROTATION_MODEL 1
TOROIDALS_PER_PROC 1  MPI_RANK_ORDER 2  VELOCITY_ORDER 1  HIPREC_FLAG 0  UDSYMMETRY_FLAG 0
SHEAR_METHOD 2  GLOBAL_FLAG 0  N_GLOBAL 4  NU_GLOBAL 15.0  THETA_PLOT 1  GPU_BIGMEM_FLAG 1
UPWIND_SINGLE_FLAG 0  NL_SINGLE_FLAG 0  PX0 0.0  EXCH_FLAG 0  RES_WEIGHT_POWER 1.0  SCALE_INDEX 0
SCALE_STREAM 1.0  SCALE_TRAP 1.0  SCALE_DRIFT 1.0  RMIN 0.5  RMAJ 3.0  Q 2.0  S 1.0  SHIFT 0.0
KAPPA 1.0  S_KAPPA 0.0  DELTA 0.0  S_DELTA 0.0  ZETA 0.0  S_ZETA 0.0  ZMAG 0.0  DZMAG 0.0
SHAPE_SIN3 0.0  SHAPE_S_SIN3 0.0  SHAPE_SIN4 0.0  SHAPE_S_SIN4 0.0  SHAPE_SIN5 0.0  SHAPE_S_SIN5 0.0
SHAPE_SIN6 0.0  SHAPE_S_SIN6 0.0  SHAPE_COS0 0.0  SHAPE_S_COS0 0.0  SHAPE_COS1 0.0  SHAPE_S_COS1 0.0
SHAPE_COS2 0.0  SHAPE_S_COS2 0.0  SHAPE_COS3 0.0  SHAPE_S_COS3 0.0  SHAPE_COS4 0.0  SHAPE_S_COS4 0.0
SHAPE_COS5 0.0  SHAPE_S_COS5 0.0  SHAPE_COS6 0.0  SHAPE_S_COS6 0.0  BETAE_UNIT 0.0  N_SPECIES 1
NU_EE 0.1  Z* 1.0  MASS* 1.0  DENS* 0.0  TEMP* 1.0  DLNNDR* 1.0  DLNTDR* 1.0  SDLNNDR* 0.0
SDLNTDR* 0.0  SBETA 0.0  DLNNDR_SCALE* 1.0  DLNTDR_SCALE* 1.0  QUASINEUTRAL_FLAG 1
LAMBDA_STAR_SCALE 0.0  GAMMA_E_SCALE 1.0  GAMMA_P_SCALE 1.0  MACH_SCALE 1.0  BETA_STAR_SCALE 1.0
BETAE_UNIT_SCALE 1.0  NU_EE_SCALE 1.0  ZF_SCALE 1.0  SBETA_CONST_FLAG 0  SBETA_H 0.0
"""

_MAX_SPECIES = 11
_SHAPE_KEYS = tuple(f"SHAPE_{a}{n}" for a in ("SIN", "S_SIN") for n in range(3, 7)) + tuple(
    f"SHAPE_{a}{n}" for a in ("COS", "S_COS") for n in range(7)
)


FULL_COLLISION_DECK = {
    "COLLISION_MODEL": 4,
    "COLLISION_MOM_RESTORE": 1,
    "COLLISION_ENE_RESTORE": 1,
    "COLLISION_ENE_DIFFUSION": 1,
    "COLLISION_KPERP": 1,
    "COLLISION_FIELD_MODEL": 1,
    "COLLISION_ION_MODEL": 0,
}


def _defaults() -> dict[str, float]:
    tokens = _DEFAULTS_TABLE.split()
    out: dict[str, float] = {}
    for key, val in zip(tokens[0::2], tokens[1::2]):
        if key.endswith("*"):
            out.update({f"{key[:-1]}_{i}": float(val) for i in range(1, _MAX_SPECIES + 1)})
        else:
            out[key] = float(val)
    return out


CGYRO_DEFAULTS: Mapping[str, float] = _defaults()


# input.cgyro.gen holds one "value label" pair per line
def read_input_gen(path: str) -> dict[str, float]:
    out: dict[str, float] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                out[parts[1]] = float(parts[0])
    return out


def read_input_cgyro(path: str) -> dict[str, float]:
    """Parse ``input.cgyro`` (``KEY=VALUE``, ``#`` comments) on top of CGYRO's defaults.

    Args:
        path: Path to ``input.cgyro``.

    Returns:
        Every input key with its resolved value, as CGYRO's parser would write it.
    """
    out = dict(CGYRO_DEFAULTS)
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            if key not in out:
                raise ValueError(f"{path}: unknown CGYRO parameter {key}")
            out[key] = float(val.strip())
    return out


@dataclass(frozen=True)
class Species:
    """One CGYRO species, in CGYRO's normalisation (n_norm, T_norm, m_norm, a)."""

    z: float
    mass: float
    dens: float
    temp: float
    dlnndr: float
    dlntdr: float


@dataclass(frozen=True)
class CgyroDeck:
    """Resolved CGYRO input of one run directory.

    ``params`` holds every key under its CGYRO name. ``species`` are the kinetic
    species in CGYRO order; ``electron`` is the adiabatic electron (``AE_FLAG``)
    or the first species with negative charge, as ``cgyro_make_profiles``.
    """

    path: str
    params: Mapping[str, float]
    species: tuple[Species, ...]
    electron: Species
    adiabatic_electrons: bool

    def __getitem__(self, key: str) -> float:
        return self.params[key]

    def as_int(self, key: str) -> int:
        return int(round(self.params[key]))

    @property
    def eps(self) -> float:
        return self["RMIN"] / self["RMAJ"]

    @property
    def nonlinear(self) -> bool:
        return self.as_int("NONLINEAR_FLAG") > 0

    @property
    def beta_star(self) -> float:
        # cgyro_make_profiles set_betastar, local branch
        ele = self.electron
        acc = sum(
            sp.dens * sp.temp / (ele.dens * ele.temp) * (sp.dlnndr + sp.dlntdr)
            for sp in self.species
        )
        if self.adiabatic_electrons:
            acc += ele.dlnndr + ele.dlntdr
        return acc * self["BETAE_UNIT"] * self["BETA_STAR_SCALE"]

    def miller(self) -> dict[str, float]:
        """gyaradax Miller parameters (lengths in R_ref = RMAJ a, the flux-surface centre)."""
        # udsymmetry_flag zeroes the up-down asymmetric terms (cgyro_make_profiles)
        updown = 0.0 if self.as_int("UDSYMMETRY_FLAG") == 1 else 1.0
        return {
            "kappa": self["KAPPA"],
            "delta": self["DELTA"],
            "square": 0.0,
            "skappa": self["S_KAPPA"],
            # geo.f90 has s_delta / cos(asin(delta)) where miller.py has sdelta
            "sdelta": self["S_DELTA"] / math.sqrt(1.0 - self["DELTA"] ** 2),
            "ssquare": 0.0,
            "Zmil": updown * self["ZMAG"] / self["RMAJ"],
            "dRmil": self["SHIFT"],
            "dZmil": updown * self["DZMAG"],
        }


def load_deck(run_dir: str) -> CgyroDeck:
    """Read a CGYRO run directory.

    Args:
        run_dir: Directory with ``input.cgyro.gen`` or ``input.cgyro``.

    Returns:
        The resolved deck.
    """
    gen = os.path.join(run_dir, "input.cgyro.gen")
    if os.path.exists(gen):
        params = dict(CGYRO_DEFAULTS)
        params.update(read_input_gen(gen))
    else:
        params = read_input_cgyro(os.path.join(run_dir, "input.cgyro"))
    nsp = int(round(params["N_SPECIES"]))
    species = tuple(
        Species(*(params[f"{k}_{i}"] for k in ("Z", "MASS", "DENS", "TEMP", "DLNNDR", "DLNTDR")))
        for i in range(1, nsp + 1)
    )
    # n_species == 1 forces adiabatic electrons (cgyro_make_profiles)
    adiabatic = nsp == 1 or int(round(params["AE_FLAG"])) == 1
    if adiabatic:
        k = ("MASS_AE", "DENS_AE", "TEMP_AE", "DLNNDR_AE", "DLNTDR_AE")
        electron = Species(-1.0, *(params[x] for x in k))
    else:
        electrons = [sp for sp in species if sp.z < 0]
        if not electrons:
            raise ValueError(f"{run_dir}: no electron species")
        electron = electrons[0]
    return CgyroDeck(os.path.abspath(run_dir), params, species, electron, adiabatic)


def deck_unsupported(deck: CgyroDeck) -> list[str]:
    """CGYRO features of a deck without a :class:`Case` counterpart."""
    p = deck.params
    checks = {
        "PROFILE_MODEL != 1 (experimental profiles)": p["PROFILE_MODEL"] != 1,
        "EQUILIBRIUM_MODEL != 2 (only Miller is mapped)": p["EQUILIBRIUM_MODEL"] != 2,
        "ZETA or S_ZETA (MXH squareness differs from Miller square)": p["ZETA"] != 0 or p["S_ZETA"] != 0,
        "MXH SHAPE_* harmonics": any(p[k] != 0 for k in _SHAPE_KEYS),
        "BTCCW or IPCCW other than +-1": abs(p["BTCCW"]) != 1 or abs(p["IPCCW"]) != 1,
        "rotation (GAMMA_E, GAMMA_P, MACH)": any(p[k] != 0 for k in ("GAMMA_E", "GAMMA_P", "MACH")),
        "GLOBAL_FLAG (profile shear)": p["GLOBAL_FLAG"] != 0,
        "LAMBDA_STAR (Debye length)": p["LAMBDA_STAR"] != 0,
        "PX0 (kx shift)": p["PX0"] != 0,
        "ZF_TEST_MODE outside a single linear radial mode": p["ZF_TEST_MODE"] not in (0, 1)
        or (p["ZF_TEST_MODE"] == 1 and (deck.nonlinear or deck.as_int("N_RADIAL") != 1
                                      or deck.as_int("N_TOROIDAL") != 1 or p["S"] == 0.0)),
        "COLLISION_TEST_MODE": p["COLLISION_TEST_MODE"] != 0,
        "SCALE_INDEX (scaled GK terms)": p["SCALE_INDEX"] != 0,
        "N_TOROIDAL == 1 with NONLINEAR_FLAG": deck.as_int("N_TOROIDAL") == 1 and deck.nonlinear,
        "SDLNNDR or SDLNTDR (profile shear)": any(p[f"{k}_{i}"] != 0 for k in ("SDLNNDR", "SDLNTDR") for i in range(1, len(deck.species) + 1)),
        "adiabatic electrons with N_FIELD > 1": deck.adiabatic_electrons and deck.as_int("N_FIELD") > 1,
    }
    if p["NU_EE"] > 0:
        for key, value in FULL_COLLISION_DECK.items():
            checks[f"{key} must be {value} for the full CGYRO Sugama model"] = p[key] != value
    return [k for k, v in checks.items() if v]


def check_supported(deck: CgyroDeck) -> None:
    """Raise NotImplementedError listing every item of :func:`deck_unsupported`."""
    bad = deck_unsupported(deck)
    if bad:
        raise NotImplementedError(f"{deck.path}: not mapped: " + "; ".join(bad))


def _electron_collision_scale(mass: float, temp: float, density: float) -> float:
    return density / (math.sqrt(mass) * temp**1.5)


def case_from_deck(
    deck: CgyroDeck,
    *,
    ns: int | None = None,
    nvpar: int | None = None,
    nmu: int | None = None,
    vpar_max: float | None = None,
    nkx: int | None = None,
    name: str | None = None,
) -> Case:
    """:class:`Case` of a CGYRO deck.

    References: gyaradax T_ref, m_ref, n_ref are CGYRO's T_norm, m_norm, n_norm, so species
    temperatures, masses and densities are TEMP, MASS, DENS; R_ref = RMAJ a and B_ref = B_unit / b_u.
    CGYRO's beta_* becomes ``betaprime`` with ``gradp_type = beta_prime``, so the Miller
    equilibrium and the curvature drift use the same pressure gradient. NU_EE is
    converted to the reference collision prefactor before species factors are applied.

    Args:
        deck: The CGYRO deck.
        ns, nvpar, nmu, vpar_max, nkx: Resolution overrides (defaults in the module docstring).
        name: Run name; the directory name by default.

    Returns:
        The case.
    """
    check_supported(deck)
    rmaj = deck["RMAJ"]
    zonal = deck.as_int("ZF_TEST_MODE") == 1
    n_tor, n_rad = deck.as_int("N_TOROIDAL"), deck.as_int("N_RADIAL")
    nonlinear = deck.nonlinear
    nfield = deck.as_int("N_FIELD")
    # linear with one toroidal mode: the n = 1 mode plus an empty ky = 0 row
    nky = 1 if zonal else max(2, n_tor)
    nkx = int(nkx if nkx is not None else (1 if zonal else n_rad + 1))
    if nkx % 2 == 0:
        raise ValueError(f"nkx = {nkx} is even; gyaradax builds nkx - 1 modes from it")
    species = tuple(CaseSpecies(s.z, s.mass, s.temp, s.dens, s.dlntdr * rmaj, s.dlnndr * rmaj) for s in deck.species)
    ele = deck.electron
    base = Case(
        name=name or os.path.basename(os.path.normpath(deck.path)),
        species=species,
        adiabatic=deck.adiabatic_electrons,
        te_ad=ele.temp if deck.adiabatic_electrons else 1.0,
        ne_ad=ele.dens if deck.adiabatic_electrons else 1.0,
        model="miller",
        q=abs(deck["Q"]),
        shat=deck["S"],
        eps=deck.eps,
        shape=deck.miller(),
        signB=-float(deck["BTCCW"]),
        signJ=-float(deck["IPCCW"]),
        nlapar=nfield >= 2,
        nlbpar=nfield >= 3,
        ns=int(ns if ns is not None else deck.as_int("N_THETA")),
        nperiod=1,
        nvpar=int(nvpar if nvpar is not None else 2 * deck.as_int("N_XI")),
        nmu=int(nmu if nmu is not None else deck.as_int("N_ENERGY")),
        vpar_max=float(vpar_max if vpar_max is not None else math.sqrt(deck["E_MAX"])),
        nkx=nkx,
        nky=nky,
        ikxspace=deck.as_int("BOX_SIZE"),
        n_steps=int(math.ceil(deck["MAX_TIME"] / deck["DELTA_T"] - 1e-9)),
        non_linear=nonlinear,
        adaptive_dt=nonlinear,
        naverage=deck.as_int("PRINT_STEP"),
    )
    ref = reference(base, deck["RMIN"])
    collisions = None
    if deck["NU_EE"] > 0.0:
        collision_scale = _electron_collision_scale(ele.mass, ele.temp, ele.dens)
        collisions = {
            "freq_override": True, "freq": deck["NU_EE"] * ref.rate / collision_scale,
            **dict.fromkeys(COLLISION_TERM_DEFAULTS, True),
        }
    return replace(
        base,
        beta=deck["BETAE_UNIT"] * ref.bfield**2 / (ele.dens * ele.temp),
        betaprime=-deck.beta_star * rmaj * ref.bfield**2,
        gradp_type="beta_prime",
        collisions=collisions,
        krhomax=(nky - 1) * deck["KY"] * ref.binormal,
        kxmax=2 * math.pi * abs(base.shat) * deck["KY"] * ref.kperp / base.ikxspace if zonal else 0.0,
        dt=deck["DELTA_T"] * ref.time,
    )


def reference(case: Case, rmin: float = 0.5) -> Reference:
    """CGYRO references of a case written by :func:`deck_keys` with ``RMIN = rmin``."""
    s = surface(case)
    rmaj = rmin / case.eps
    return Reference("cgyro", length=1.0 / rmaj, velocity=1.0 / SQRT2, bfield=s.b_u, binormal=SQRT2 * s.b_u * s.kfac, frequency_sign=-1.0)


def unsupported(case: Case) -> list[str]:
    """What a CGYRO deck written by :func:`deck_keys` cannot express."""
    bad = []
    if case.gradp:
        bad.append("explicit Miller gradp (only a shared beta_prime is mapped)")
    if case.model != "miller":
        bad.append(f"geometry {case.model!r}: CGYRO decks are written for Miller only (gyaradax circ is not Miller kappa = 1)")
    if case.nky == 1 and (
        case.non_linear or case.nkx != 1 or case.nperiod != 1 or case.shat == 0 or case.kxmax <= 0
    ):
        bad.append("CGYRO ZF_TEST_MODE needs one linear radial mode, nonzero shear and kx > 0")
    if case.kxmax and case.nky != 1:
        bad.append("explicit kxmax is mapped only for a single zonal mode")
    if case.nlbpar and not case.nlapar:
        bad.append("B_par without A_par (CGYRO N_FIELD 3 includes A_par)")
    if case.model == "miller":
        m = case.miller()
        if m["square"] != 0.0 or m["ssquare"] != 0.0:
            bad.append("Miller square (CGYRO ZETA, MXH squareness, differs)")
    if case.ns % (2 * case.nperiod - 1):
        bad.append(f"ns = {case.ns} is not a multiple of 2 nperiod - 1 = {2 * case.nperiod - 1}")
    if case.betaprime != 0.0 and case.gradp_type != "beta_prime":
        bad.append("betaprime without gradp_type beta_prime (CGYRO takes beta_* in the equilibrium too)")
    if case.betaprime != 0.0:
        if case.beta == 0.0:
            bad.append("betaprime != 0 with beta = 0 (CGYRO beta_* needs BETAE_UNIT)")
        if _pressure_gradient(case) == 0.0:
            bad.append("betaprime != 0 with zero total pressure gradient (CGYRO beta_* scales the gradients)")
    if case.collisions is not None and not case.collisions.get("freq_override", False):
        bad.append("collisions without freq_override (Coulomb-log references are not mapped)")
    if case.collisions is not None:
        if case.has_extra_collision_background:
            bad.append("explicit collision backgrounds")
        for key, default in COLLISION_TERM_DEFAULTS.items():
            if not case.collisions.get(key, default):
                bad.append(f"collisions with {key} disabled (CGYRO interop requires the full Sugama model)")
    if case.adiabatic and (case.nlapar or case.nlbpar):
        bad.append("adiabatic electrons with A_par or B_par")
    return bad


def _pressure_gradient(case: Case) -> float:
    return sum(sp.dens * sp.temp * (sp.rln + sp.rlt) for sp in case.species)


def deck_keys(case: Case, rmin: float = 0.5, native: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """CGYRO input keys of a supported case.

    Args:
        case: The case.
        rmin: r / a of the flux surface (``RMIN``); ``RMAJ = rmin / eps``.
        native: Raw CGYRO keys, applied last (resolution, ``DELTA_T``, ``FREQ_TOL``, ...).

    Returns:
        Ordered dict of CGYRO keys.
    """
    m = case.miller()
    rmaj = rmin / case.eps
    ref = reference(case, rmin)
    nturn = 2 * case.nperiod - 1
    linear = not case.non_linear
    zonal = case.nky == 1
    d: dict[str, Any] = {
        "N_ENERGY": case.nmu,
        "E_MAX": case.vpar_max**2,
        "N_XI": case.nvpar // 2,
        "N_THETA": case.ns // nturn,
        "N_RADIAL": max(2, case.nkx * nturn - 1),
        "BOX_SIZE": case.ikxspace,
        # one toroidal mode for a single linear ky, else n = 0 .. nky - 1 as gyaradax
        "N_TOROIDAL": 1 if linear and case.nky == 2 else case.nky,
        "TOROIDALS_PER_PROC": 1 if linear and case.nky == 2 else case.nky,
        "KY": 0.0 if zonal else float(case.ky[0] / ref.binormal),
        "NONLINEAR_FLAG": 0 if linear else 1,
        "N_FIELD": 1 + int(case.nlapar) + int(case.nlbpar),
        "DELTA_T": case.dt / ref.time,
        "MAX_TIME": case.t_end / ref.time,
        "PRINT_STEP": case.naverage,
        "EQUILIBRIUM_MODEL": 2,
        "RMIN": rmin,
        "RMAJ": rmaj,
        "Q": abs(case.q),
        "S": case.shat,
        "SHIFT": m["dRmil"],
        "KAPPA": m["kappa"],
        "S_KAPPA": m["skappa"],
        "DELTA": m["delta"],
        # geo.f90 has s_delta / cos(asin(delta)) where gyaradax has sdelta
        "S_DELTA": m["sdelta"] * math.sqrt(1.0 - m["delta"] ** 2),
        "ZMAG": m["Zmil"] * rmaj,
        "DZMAG": m["dZmil"],
        # gkw's toroidal angle is clockwise from above, cgyro's counter-clockwise
        "IPCCW": -int(case.signJ),
        "BTCCW": -int(case.signB),
    }
    if zonal:
        # the zonal test uses ky as the box scale: k_r(px=1) = 2 pi |s| ky / box_size
        d["KY"] = case.kxmax / ref.kperp * case.ikxspace / (2 * math.pi * abs(case.shat))
        d.update(ZF_TEST_MODE=1, N_RADIAL=1)
    ele = case.electron
    d["N_SPECIES"] = case.nsp
    for i, sp in enumerate(case.species, start=1):
        d.update({f"Z_{i}": sp.z, f"MASS_{i}": sp.mass, f"DENS_{i}": sp.dens, f"TEMP_{i}": sp.temp,
                  f"DLNTDR_{i}": sp.rlt / rmaj, f"DLNNDR_{i}": sp.rln / rmaj})  # fmt: skip
    if case.adiabatic:
        # adiabatic electron gradients enter only beta_* (cgyro_make_profiles); betaprime carries it here
        d.update({"AE_FLAG": 1, "MASS_AE": ele.mass, "TEMP_AE": case.te_ad, "DENS_AE": case.ne_ad, "DLNNDR_AE": 0.0, "DLNTDR_AE": 0.0})
    betae_unit = case.beta * ele.dens * ele.temp / ref.bfield**2
    d["BETAE_UNIT"] = betae_unit
    pressure_gradient = _pressure_gradient(case)
    if betae_unit != 0.0 and pressure_gradient != 0.0:
        d["BETA_STAR_SCALE"] = -case.betaprime / (case.beta * pressure_gradient)
    if case.collisions is None:
        d["NU_EE"] = 0.0
    else:
        collision_scale = _electron_collision_scale(ele.mass, ele.temp, ele.dens)
        d["NU_EE"] = float(case.collisions["freq"]) * collision_scale / ref.rate
        d.update(FULL_COLLISION_DECK)
    d.update(dict(native or {}))
    return d


def deck_text(case: Case, rmin: float = 0.5, native: Mapping[str, Any] | None = None) -> str:
    return "".join(f"{k}={v}\n" for k, v in deck_keys(case, rmin, native).items())
