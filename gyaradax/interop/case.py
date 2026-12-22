"""Code-neutral description of a flux-tube case, in gyaradax (GKW) units.

:class:`Case` holds the physics and the resolution of one run with GKW's names and
normalisation: lengths in R_ref, velocities in v_th,ref = sqrt(2 T_ref / m_ref), time in
R_ref / v_th,ref, wavenumbers in 1 / rho_ref with rho_ref = m_ref v_th,ref / (e B_ref) and
B_ref the toroidal field at R_ref. Every code module reads and writes its own input through
it, and :func:`case_from_config` / :func:`config_from_case` connect it to a gyaradax YAML
config.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from gyaradax.geometry.spec import MILLER_KEYS, miller_gradp_from_config, section_get

GEOMETRY_MODELS = ("circ", "s-alpha", "miller", "slab")
DISSIPATION_KEYS = (
    "disp_par", "sbp_disp", "disp_vp", "disp_x", "disp_y", "idisp", "disp_par_conserve", "disp_par_conserve_kycut",
)
ELECTRON_MASS_DEUTERIUM = 2.724486e-4
COLLISION_TERM_DEFAULTS = {
    "pitch_angle": True, "en_scatter": True, "friction": True,
    "mass_conserve": False, "mom_conservation": False, "ene_conservation": False,
}
COLLISION_KEYS = (
    "freq_override",
    "freq",
    "rref",
    "nref",
    "tref",
    *COLLISION_TERM_DEFAULTS,
)


@dataclass(frozen=True)
class Species:
    """One kinetic species: charge, mass, temperature and density over the reference, R/L_T, R/L_n."""

    z: float
    mass: float
    temp: float
    dens: float
    rlt: float
    rln: float


@dataclass(frozen=True)
class Case:
    """A flux-tube case in GKW units.

    Attributes:
        name: Run name.
        species: Kinetic species in input order.
        adiabatic: Adiabatic electrons.
        te_ad: Adiabatic electron temperature over T_ref.
        ne_ad: Adiabatic electron density over n_ref.
        model: ``circ``, ``s-alpha``, ``miller`` or ``slab``. For slab, q sets the parallel scale in R_ref.
        q: Safety factor.
        shat: Magnetic shear.
        eps: r / R_ref.
        shape: Miller shape in gyaradax names (``kappa``, ``delta``, ...).
        signB: Sign of the toroidal field (GKW ``signb``).
        signJ: Sign of the plasma current (GKW ``signj``).
        beta: Reference beta, 2 mu0 n_ref T_ref / B_ref^2.
        betaprime: d beta / d psi with psi = r / R_ref (GKW ``betaprime_ref``).
        gradp_type: Miller pressure-gradient convention. ``beta_prime`` uses ``betaprime``.
        gradp: Explicit Miller pressure gradient in the units that ``gradp_type`` selects.
        drift_gradp_type: ``full_drift`` or ``curv_only``.
        nlapar: Evolve A_par.
        nlbpar: Evolve B_par.
        collisions: gyaradax ``collisions`` section, None when collisionless.
        ns, nperiod, nvpar, nmu, vpar_max, nkx, nky, krhomax, ikxspace: gyaradax grid.
        kxmax: Explicit radial wavenumber in 1 / rho_ref. For a symmetric box, its largest kx.
        dt: Time step.
        n_steps: Number of steps.
        naverage: Steps per output window.
        non_linear: Nonlinear run.
        disable_per_ky_norm: Leave linear amplitudes unscaled.
        adaptive_dt: CFL-adaptive time step.
        dissipation: gyaradax dissipation keys present in the config.
    """

    name: str
    species: tuple[Species, ...]
    adiabatic: bool
    te_ad: float
    ne_ad: float
    model: str
    q: float
    shat: float
    eps: float
    shape: Mapping[str, float] = field(default_factory=dict)
    signB: float = 1.0
    signJ: float = 1.0
    beta: float = 0.0
    betaprime: float = 0.0
    gradp_type: str | None = None
    gradp: float | None = None
    drift_gradp_type: str = "full_drift"
    nlapar: bool = False
    nlbpar: bool = False
    collisions: Mapping[str, Any] | None = None
    ns: int = 16
    nperiod: int = 1
    nvpar: int = 32
    nmu: int = 8
    vpar_max: float = 3.0
    nkx: int = 1
    nky: int = 2
    krhomax: float = 0.3
    ikxspace: int = 1
    kxmax: float = 0.0
    dt: float = 0.01
    n_steps: int = 1000
    naverage: int = 40
    non_linear: bool = False
    disable_per_ky_norm: bool = False
    adaptive_dt: bool = False
    dissipation: Mapping[str, float] = field(default_factory=dict)

    @property
    def nsp(self) -> int:
        return len(self.species)

    @property
    def ky(self) -> np.ndarray:
        # gkw kthrho of the nonzero binormal modes
        return self.krhomax / max(1, self.nky - 1) * np.arange(1, self.nky)

    @property
    def t_end(self) -> float:
        return self.dt * self.n_steps

    def _adiabatic_collision_mass(self) -> float | None:
        """Match the kinetic species and one adiabatic electron in the collision list."""
        if not self.adiabatic or not self.collisions:
            return None
        bg = self.collisions.get("background")
        keys = ("signz", "mas", "tmp", "de")
        if not bg or set(bg) != set(keys) or any(len(bg[k]) != self.nsp + 1 for k in keys):
            return None
        partners = list(zip(*(bg[k] for k in keys)))
        for sp in self.species:
            row = (sp.z, sp.mass, sp.temp, sp.dens)
            if row not in partners:
                return None
            partners.remove(row)
        z, mass, temp, dens = partners[0]
        if (z, temp, dens) == (-1.0, self.te_ad, self.ne_ad):
            return mass
        return None

    @property
    def has_extra_collision_background(self) -> bool:
        return (
            self.collisions is not None
            and "background" in self.collisions
            and self._adiabatic_collision_mass() is None
        )

    @property
    def electron(self) -> Species:
        """The electron species: the adiabatic one, or the first kinetic species with z < 0."""
        if self.adiabatic:
            mass = self._adiabatic_collision_mass()
            if mass is None:
                mass = ELECTRON_MASS_DEUTERIUM
            return Species(-1.0, mass, self.te_ad, self.ne_ad, 0.0, 0.0)
        for sp in self.species:
            if sp.z < 0:
                return sp
        raise ValueError(f"{self.name}: no electron species")

    def miller(self) -> dict[str, float]:
        """Full Miller shape with gyaradax defaults filled in."""
        out = {k: 0.0 for k in MILLER_KEYS}
        out["kappa"] = 1.0
        out.update({k: float(v) for k, v in self.shape.items()})
        return out


def _as_list(v: Any, n: int | None = None) -> list[float]:
    if v is None:
        return []
    if isinstance(v, (list, tuple, np.ndarray)) or (hasattr(v, "__iter__") and not isinstance(v, str)):
        out = [float(x) for x in v]
    else:
        out = [float(v)]
    if n is not None and len(out) == 1 and n > 1:
        out = out * n
    return out


def case_from_config(config: Any, name: str | None = None) -> Case:
    """:class:`Case` of a gyaradax config (dict or OmegaConf).

    Missing keys take the defaults of :func:`gyaradax.core.params.gkparams_from_config`
    and :func:`gyaradax.geometry.spec.geometry_spec_from_config`.

    Args:
        config: gyaradax run config.
        name: Run name; ``run.name`` by default.

    Returns:
        The case.
    """
    run, sol, phys, geo, grid = (section_get(config, k, {}) or {} for k in ("run", "solver", "physics", "geometry", "grid"))
    rotation = section_get(config, "rotation", {})
    for section, key in ((phys, "vcor"), (phys, "uprim"), (phys, "shear_rate"),
                         (rotation, "vcor"), (rotation, "uprim"), (rotation, "shear_rate")):
        if any(_as_list(section_get(section, key))):
            raise NotImplementedError(f"{key} (rotation or flow shear) is outside the interop case model")
    adiabatic = bool(section_get(grid, "adiabatic_electrons", True))
    keys = ("signz", "mas", "tmp", "de", "rlt", "rln")
    defaults = {"signz": 1.0, "mas": 1.0, "tmp": 1.0, "de": 1.0, "rlt": 1.0, "rln": 1.0}
    raw = {k: _as_list(section_get(phys, k, defaults[k])) for k in keys}
    nsp = max(len(v) for v in raw.values())
    vals = {k: _as_list(v, nsp) for k, v in raw.items()}
    species = tuple(Species(*(vals[k][i] for k in keys)) for i in range(nsp))
    if adiabatic and nsp != 1:
        raise ValueError("adiabatic electrons take exactly one kinetic species")
    ion = species[0]
    te_ad = float(section_get(phys, "tmp_e", ion.temp)) if adiabatic else 1.0
    ne_ad = float(section_get(phys, "de_e", ion.z * ion.dens)) if adiabatic else 1.0
    model = str(section_get(geo, "geometry_model", "circ"))
    if model not in GEOMETRY_MODELS:
        raise ValueError(f"geometry_model {model!r} is not one of {GEOMETRY_MODELS}")
    shape = {k: float(section_get(geo, k)) for k in MILLER_KEYS if section_get(geo, k) is not None} if model == "miller" else {}
    gradp_type = gradp = None
    if model == "miller":
        pressure = miller_gradp_from_config(geo, phys)
        if pressure:
            gradp_type = str(section_get(geo, "gradp_type")).strip().lower()
            if gradp_type != "beta_prime":
                gradp = pressure["gradp"]
    coll = section_get(config, "collisions", None)
    collisions = None
    if coll is not None and bool(section_get(coll, "enabled", True)):
        collisions = {k: section_get(coll, k) for k in COLLISION_KEYS if section_get(coll, k) is not None}
        background = section_get(coll, "background")
        if background is not None:
            collisions["background"] = {k: list(v) for k, v in background.items()}
    diss = {k: float(section_get(sol, k)) for k in DISSIPATION_KEYS if section_get(sol, k) is not None}
    return Case(
        name=name or str(section_get(run, "name", "case")),
        species=species,
        adiabatic=adiabatic,
        te_ad=te_ad,
        ne_ad=ne_ad,
        model=model,
        q=float(section_get(geo, "q", 1.0)),
        shat=float(section_get(geo, "shat", 0.0)),
        eps=float(section_get(geo, "eps", 0.0)),
        shape=shape,
        signB=float(section_get(geo, "signB", 1.0)),
        signJ=float(section_get(geo, "signJ", 1.0)),
        beta=float(section_get(phys, "beta", 0.0)),
        betaprime=float(section_get(phys, "betaprime", 0.0)),
        gradp_type=gradp_type,
        gradp=gradp,
        drift_gradp_type=str(section_get(phys, "drift_gradp_type", "full_drift")),
        nlapar=bool(section_get(sol, "nlapar", False)),
        nlbpar=bool(section_get(sol, "nlbpar", False)),
        collisions=collisions,
        ns=int(section_get(grid, "ns", 16)),
        nperiod=int(section_get(grid, "nperiod", 1)),
        nvpar=int(section_get(grid, "nvpar", 32)),
        nmu=int(section_get(grid, "nmu", 8)),
        vpar_max=float(section_get(grid, "vpar_max", 3.0)),
        nkx=int(section_get(grid, "nkx", 1)),
        nky=int(section_get(grid, "nky", 2)),
        krhomax=float(section_get(grid, "krhomax", 1.4)),
        ikxspace=int(section_get(grid, "ikxspace", 5)),
        kxmax=float(section_get(geo, "kxmax", 0.0)),
        dt=float(section_get(sol, "dt", 0.01)),
        n_steps=int(section_get(sol, "n_steps", 1000)),
        naverage=int(section_get(sol, "naverage", 40)),
        non_linear=bool(section_get(sol, "non_linear", False)),
        disable_per_ky_norm=bool(section_get(sol, "disable_per_ky_norm", False)),
        adaptive_dt=bool(section_get(sol, "adaptive_dt", False)),
        dissipation=diss,
    )


def config_from_case(case: Case) -> dict[str, Any]:
    """gyaradax config dict of a :class:`Case`.

    Adiabatic electrons write ``physics.tmp_e`` / ``physics.de_e`` only when they differ
    from gyaradax's defaults (``tmp`` and ``signz * de`` of the ion).

    Args:
        case: The case.

    Returns:
        Config dict for :func:`gyaradax.core.params.gkparams_from_config`.
    """
    sp = case.species
    phys: dict[str, Any] = {}
    for key, attr in (("rlt", "rlt"), ("rln", "rln"), ("mas", "mass"), ("tmp", "temp"), ("de", "dens"), ("signz", "z")):
        vals = [float(getattr(s, attr)) for s in sp]
        phys[key] = vals[0] if len(vals) == 1 else vals
    phys.update(beta=case.beta, betaprime=case.betaprime)
    if case.drift_gradp_type != "full_drift":
        phys["drift_gradp_type"] = case.drift_gradp_type
    if case.adiabatic:
        ion = sp[0]
        if not math.isclose(case.te_ad, ion.temp, rel_tol=1e-12):
            phys["tmp_e"] = case.te_ad
        if not math.isclose(case.ne_ad, ion.z * ion.dens, rel_tol=1e-12):
            phys["de_e"] = case.ne_ad
    geometry: dict[str, Any] = {
        "geometry_model": case.model,
        "q": case.q,
        "shat": case.shat,
        "eps": case.eps,
        "signB": case.signB,
        "signJ": case.signJ,
    }
    if case.kxmax:
        geometry["kxmax"] = case.kxmax
    if case.model == "miller":
        geometry.update(case.miller())
        if case.gradp_type is not None:
            geometry["gradp_type"] = case.gradp_type
        if case.gradp is not None:
            geometry["gradp"] = case.gradp
    solver: dict[str, Any] = {
        "dt": case.dt,
        "n_steps": case.n_steps,
        "naverage": case.naverage,
        "non_linear": case.non_linear,
        "disable_per_ky_norm": case.disable_per_ky_norm,
        "adaptive_dt": case.adaptive_dt,
        "nlapar": case.nlapar,
        "nlbpar": case.nlbpar,
        **dict(case.dissipation),
    }
    if "disp_par" in case.dissipation:
        solver["parallel_closure"] = "native"  # the only stencil disp_par applies to
    grid = {
        "nvpar": case.nvpar,
        "nmu": case.nmu,
        "ns": case.ns,
        "nkx": case.nkx,
        "nky": case.nky,
        "adiabatic_electrons": case.adiabatic,
        "vpar_max": case.vpar_max,
        "nperiod": case.nperiod,
        "krhomax": case.krhomax,
        "ikxspace": case.ikxspace,
    }
    out: dict[str, Any] = {"run": {"name": case.name}, "solver": solver, "physics": phys, "geometry": geometry, "grid": grid}
    if case.collisions is not None:
        out["collisions"] = dict(case.collisions)
    return out


@dataclass(frozen=True)
class Surface:
    """Flux-surface factors of a case from gyaradax's own geometry.

    Attributes:
        b_u: B_unit / B_ref with B_unit = (q / r) d psi_pol / dr (1 for s-alpha).
        kthnorm: gyaradax binormal normalisation, sqrt(g^zeta zeta) at theta = 0.
        kfac: kthrho / (k_y rho_ref) with k_y = n q / r, i.e. 2 pi eps kthnorm / q.
        grad_r: Flux-surface average of abs(grad r) (R_ref units, 1 for circles).
    """

    b_u: float
    kthnorm: float
    kfac: float
    grad_r: float


def surface(case: Case, ns: int = 128) -> Surface:
    """:class:`Surface` of a case, from :func:`gyaradax.geometry.geom.compute_geometry`.

    Args:
        case: The case.
        ns: Points along the field line for the flux-surface average.

    Returns:
        The surface factors.
    """
    if case.model == "slab":
        return Surface(b_u=1.0, kthnorm=1.0, kfac=1.0, grad_r=1.0)

    import jax.numpy as jnp

    from gyaradax.geometry import get_geometry_model
    from gyaradax.geometry.geom import compute_geometry

    params = case.miller() if case.model == "miller" else {}
    if case.model == "miller":
        geometry = {"gradp_type": case.gradp_type, "gradp": case.gradp}
        params.update(miller_gradp_from_config(geometry, {"betaprime": case.betaprime}))
    g = compute_geometry(
        geom_type=case.model,
        q=case.q,
        shat=case.shat,
        eps=case.eps,
        ns=ns,
        nkx=1,
        nky=2,
        nvpar=4,
        nmu=1,
        krhomax=0.1,
        ikxspace=1,
        nperiod=1,
        signB=case.signB,
        signJ=case.signJ,
        **params,
    )
    cg = get_geometry_model(case.model).continuous_geometry(
        sgrid=jnp.zeros(1),
        q=case.q,
        shat=case.shat,
        eps=case.eps,
        nperiod=1,
        signB=1.0,
        signJ=1.0,
        model_params=params,
    )
    kthnorm = float(g["kthnorm"])
    b_u = abs(case.q) * float(cg["dpfdpsi"]) / case.eps
    ints = np.asarray(g["ints"], dtype=float)
    grad_r = float(np.sum(ints * np.sqrt(np.asarray(g["little_g"], dtype=float)[:, 2])) / np.sum(ints))
    return Surface(b_u=b_u, kthnorm=kthnorm, kfac=2.0 * math.pi * case.eps * kthnorm / abs(case.q), grad_r=grad_r)
