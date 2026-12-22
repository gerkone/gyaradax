"""Run parameters: the :class:`GKParams` pytree and its builders from YAML and GKW input."""

from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import IntEnum, StrEnum
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf

from gyaradax.core.config import (
    SBP,
    Backend,
    DissipationProjection,
    DriftGradPType,
    Execution,
    InitialCondition,
    Integration,
    LinearArithmetic,
    Native,
    Numerics,
    ParallelClosure,
    Physics,
    SBPDamping,
    SBPOrigin,
    parallel_scheme,
)
from gyaradax.io.gkw import (
    ParsedInput,
    parse_input_dat,
    runtime_params,
    species_arrays,
    species_scalars,
    split_species,
)


NATIVE_DISP = 1.0
SBP_DISP = 0.1


class _ConfigViews:
    """Derived values live outside vars(), dataclass fields and JAX leaves."""

    __slots__ = ("physics", "numerics", "integration", "execution")
    physics: Physics
    numerics: Numerics
    integration: Integration
    execution: Execution


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class GKParams(_ConfigViews):
    """Physical parameters and solver controls of a gyrokinetic run.

    The flat fields are the input and serialization schema. The immutable
    ``physics``, ``numerics``, ``integration`` and ``execution`` views share their
    values and normalize solver choices to enums. Replace fields on GKParams
    with ``dataclasses.replace`` to rebuild and validate all four views.

    A frozen dataclass registered as a JAX pytree. The fields in ``_STATIC_FIELDS``
    are static (pytree auxiliary data), so changing them retraces. These are the
    flags, strings, timestep, dissipation and scalar species values. The other
    fields are leaves and can be differentiated, e.g. the gradients ``rlt`` and
    ``rln`` and ``beta``. The geometry scalars ``shat``, ``q`` and ``eps`` are
    informational: the solver reads them from the geometry dict, so differentiate
    through :func:`~gyaradax.geometry.geom.compute_geometry` instead.
    Species fields (``rlt``, ``rln``, ``mas``, ``tmp``, ``de``, ``signz``,
    ``vthrat``) are scalars for one species or arrays of length ``nsp``.
    Field names follow the GKW namelists (``control``, ``gridsize``,
    ``species``, ``geom``, ``collisions``, ``rotation``).

    Attributes:
        dt: Time step (``dtim``); with ``adaptive_dt`` the starting value and the upper bound.
        naverage: Steps per normalisation / growth-rate window.
        disp_par: Parallel (s) hyper-dissipation of the native stencil, 1.0 if unset. An error with SBP.
        sbp_disp: Parallel (s) damping strength of the SBP closure, 0.1 if unset. An error with native.
        disp_vp: Parallel-velocity dissipation coefficient.
        disp_x: Radial (kx) hyper-dissipation coefficient.
        disp_y: Binormal (ky) hyper-dissipation coefficient.
        idisp: Dissipation scaling, 1 for local speed and 2 for RMS speed.
        disp_par_conserve: Conservative parallel dissipation. 0 off, 1 removes
            the Ampere current moment from the dissipated part, 2 also the
            Poisson moment, 3 removes one ``|vpar|``-weighted moment (as CGYRO).
        disp_par_conserve_kycut: Apply the conservative projection only to modes
            with ``0 < krho * kthnorm <= kycut``; ``<= 0`` applies it to every ky.
        drive_scale: Scale of the gradient drive (V). Native also scales curvature (VIII, XI).
        norm_eps: Floor of the per-ky mode amplitude in the normalisation.
        non_linear: Include the ExB nonlinearity (Term III).
        disable_per_ky_norm: Skip the per-ky amplitude renormalisation of linear runs.
        finit: Initial condition (``cosine2``, ``cosine``, ``cosine3``, ``sine``,
            ``noise``, ``gnoise``, ``zonal``), see :func:`gyaradax.solver.initialization.init_f`.
        amp_init: Initial amplitude.
        adiabatic_electrons: Adiabatic (Boltzmann) electrons instead of a kinetic species.
        adaptive_dt: Adapt dt every step from the CFL estimate (nonlinear runs).
        fac_dtim_est: Safety factor of the linear CFL estimate (GKW ``fac_dtim_est``).
        fac_dtim_nl: Nonlinear CFL factor (GKW ``fac_dtim_nl``).
        mixed_precision: Run the nonlinear FFTs in FP32 (fields and linear terms stay FP64).
        parallel_closure: Parallel orbit and damping ("sbp_4_2_linked" by default, or "native").
        sbp_damping: SBP volume form ("curvature" by default, or "upwind"), scaled by sbp_disp.
        sbp_origin: Fourier origin evolution of the SBP closure ("constrained" if unset, or "frozen").
        backend: ``"cuda"`` (default), ``"jax"`` or ``"auto"``.
        fused_linear: Fuse the native CUDA stencil with RK4 or local collisions
            with the SBP volume sweep.
        fused_bracket: Use cuFFT callbacks for the mixed-precision CUDA bracket.
            The default packs and unpacks explicitly. FP64 always uses callbacks.
        linear_arith: ``"fp64"`` or ``"ds"`` (double-single electrostatic linear RHS, CUDA).
        vcor: Rigid toroidal rotation ``Rref * Omega / vthref`` (Coriolis drift).
        uprim: Toroidal velocity gradient per species.
        nlapar: Evolve the parallel vector potential A_par.
        nlbpar: Evolve the parallel magnetic perturbation B_par.
        beta: Reference plasma beta ``2 mu0 n_ref T_ref / B_ref^2``.
        betaprime: Pressure-gradient correction of the curvature drift (GKW
            ``betaprime_ref``; negative for a peaked profile).
        drift_gradp_type: ``"full_drift"`` (vpar^2 term on the full drift) or
            ``"curv_only"`` (vpar^2 + B mu), as GKW ``drift_gradp_type``.
        collisions: Enable the linearised Fokker-Planck operator.
        coll_pitch_angle: Pitch-angle scattering.
        coll_en_scatter: Energy scattering.
        coll_friction: Friction.
        coll_freq: Collision frequency, used with ``coll_freq_override``.
        coll_freq_override: Use ``coll_freq`` instead of the Coulomb-log frequency.
        coll_mass_conserve: Enforce particle conservation.
        coll_rref: Reference major radius for the Coulomb log [m].
        coll_tref: Reference temperature for the Coulomb log [keV].
        coll_nref: Reference density for the Coulomb log [1e19 m^-3].
        coll_bg_mas: Masses of the collision backgrounds (kinetic and adiabatic species).
        coll_bg_signz: Charges of the collision backgrounds.
        coll_bg_tmp: Temperatures of the collision backgrounds.
        coll_bg_de: Densities of the collision backgrounds.
        coll_bg_vthrat: Thermal-velocity ratios of the collision backgrounds.
        coll_mom_conservation: Momentum conservation correction (Xu).
        coll_ene_conservation: Energy conservation correction (Xu).
        rlt: Normalised temperature gradient R/L_T.
        rln: Normalised density gradient R/L_n.
        mas: Mass, in reference masses.
        tmp: Temperature, in reference temperatures.
        de: Density, in reference densities.
        signz: Charge number.
        vthrat: Thermal-velocity ratio ``sqrt(tmp / mas)``.
        tmp_e: Temperature of the adiabatic electrons; ``None`` takes ``tmp``.
        de_e: Density of the adiabatic electrons; ``None`` takes ``signz * de``.
        shat: Magnetic shear.
        q: Safety factor.
        eps: Inverse aspect ratio r/R.
        signB: Sign of the magnetic field in the momentum flux.
        kxmax: Radial wavenumber that sets the nonlinear CFL length of a run with one kx mode.
        kymax: Binormal wavenumber (internal units) that sets the nonlinear CFL length of a run with one ky mode.
        n_gpus_sp: Devices on the species axis.
        n_gpus_vp: Devices on the vpar axis.
        n_gpus_mu: Devices on the mu axis.
    """

    dt: float = 0.01
    naverage: int = 40
    disp_par: float | None = None
    sbp_disp: float | None = None
    disp_vp: float = 0.2
    disp_x: float = 0.1
    disp_y: float = 0.1
    idisp: int = 2
    disp_par_conserve: int = 0
    disp_par_conserve_kycut: float = 0.0
    drive_scale: float = 1.0
    norm_eps: float = 1.0e-14
    non_linear: bool = False
    disable_per_ky_norm: bool = False
    finit: str = "cosine2"
    amp_init: float = 1.0e-4
    adiabatic_electrons: bool = True
    adaptive_dt: bool = False
    fac_dtim_est: float = 0.95
    fac_dtim_nl: float = 1.0
    mixed_precision: bool = True
    backend: str = "cuda"
    fused_linear: bool = False
    fused_bracket: bool = False
    linear_arith: str = "fp64"

    # rotation: centrifugal terms are not implemented
    vcor: float = 0.0
    uprim: Any = 0.0

    nlapar: bool = False
    nlbpar: bool = False
    beta: float = 0.0
    betaprime: float = 0.0
    drift_gradp_type: str = "full_drift"

    collisions: bool = False
    coll_pitch_angle: bool = True
    coll_en_scatter: bool = True
    coll_friction: bool = True
    coll_freq: float = 0.0
    coll_freq_override: bool = False
    coll_mass_conserve: bool = False
    coll_rref: float = 1.0
    coll_tref: float = 1.0
    coll_nref: float = 1.0
    coll_bg_mas: Any = None
    coll_bg_signz: Any = None
    coll_bg_tmp: Any = None
    coll_bg_de: Any = None
    coll_bg_vthrat: Any = None
    coll_mom_conservation: bool = False
    coll_ene_conservation: bool = False

    rlt: float = 1.0
    rln: float = 1.0
    mas: float = 1.0
    tmp: float = 1.0
    de: float = 1.0
    signz: float = 1.0
    vthrat: float = 1.0
    tmp_e: Any = None
    de_e: Any = None

    shat: float = 0.0
    q: float = 1.0
    eps: float = 0.0
    signB: float = 1.0

    kxmax: float = 1.0
    kymax: float = 1.0

    n_gpus_sp: int = 1
    n_gpus_vp: int = 1
    n_gpus_mu: int = 1

    parallel_closure: str = "sbp_4_2_linked"
    sbp_damping: str = "curvature"
    sbp_origin: str | None = None

    def _choice[E: StrEnum | IntEnum](self, enum: type[E], name: str) -> E:
        value = getattr(self, name)
        try:
            choice = enum(value)
        except ValueError:
            raise ValueError(f"Unknown {name} {value!r}") from None
        # serialize enum values for the external schema
        if type(value) is not type(choice.value):
            object.__setattr__(self, name, choice.value)
        return choice

    def _set_view(self, name: str, group: type, **normalized: Any) -> None:
        values = {f.name: getattr(self, f.name) for f in fields(group) if f.name not in normalized}
        object.__setattr__(self, name, group(**values, **normalized))

    def __post_init__(self):
        # normalize static controls only
        if self.idisp not in (1, 2):
            raise ValueError("idisp must be 1 or 2. Negative GKW values change the derivative order")
        self._set_view(
            "execution",
            Execution,
            backend=self._choice(Backend, "backend"),
            linear_arith=self._choice(LinearArithmetic, "linear_arith"),
        )
        self._set_view("integration", Integration, finit=self._choice(InitialCondition, "finit"))
        self._set_view(
            "physics",
            Physics,
            drift_gradp_type=self._choice(DriftGradPType, "drift_gradp_type"),
        )
        closure = self._choice(ParallelClosure, "parallel_closure")
        if self.sbp_origin is not None:
            origin = self._choice(SBPOrigin, "sbp_origin")
        else:
            native = closure is ParallelClosure.NATIVE
            origin = SBPOrigin.FROZEN if native else SBPOrigin.CONSTRAINED
        scheme = parallel_scheme(closure, self._choice(SBPDamping, "sbp_damping"), origin)
        self._set_view(
            "numerics",
            Numerics,
            parallel=scheme,
            parallel_disp=self._parallel_disp(scheme),
            disp_par_conserve=self._choice(DissipationProjection, "disp_par_conserve"),
        )

        physics = self.physics
        if self.constrained_origin:
            if physics.nlbpar and not physics.nlapar:
                raise ValueError("sbp_origin='constrained' with nlbpar requires nlapar. Set nlapar or sbp_origin='frozen'")
            if physics.nlapar and physics.adiabatic_electrons:
                raise ValueError("sbp_origin='constrained' with nlapar requires kinetic electrons. Set sbp_origin='frozen'")

    def _parallel_disp(self, scheme: Native | SBP) -> float:
        """Damping strength of the closure. The native and SBP operators scale it differently."""
        if isinstance(scheme, SBP):
            if self.disp_par is not None:
                raise ValueError(
                    "disp_par sets the native stencil only. Set sbp_disp for an SBP closure, "
                    "or parallel_closure='native'"
                )
            return SBP_DISP if self.sbp_disp is None else self.sbp_disp
        if self.sbp_disp is not None:
            raise ValueError("sbp_disp requires an SBP closure. Set disp_par for the native stencil")
        return NATIVE_DISP if self.disp_par is None else self.disp_par

    @property
    def constrained_origin(self) -> bool:
        scheme = self.numerics.parallel
        return isinstance(scheme, SBP) and scheme.origin is SBPOrigin.CONSTRAINED

    def validate_origin_grid(self, ns):
        if (
            self.constrained_origin
            and not self.adiabatic_electrons
            and not self.nlapar
            and ns % 2 == 0
        ):
            raise ValueError(f"kinetic sbp_origin='constrained' requires odd ns, got {ns}. Use {ns + 1}")

    # stored as pytree auxiliary data, not leaves
    _STATIC_FIELDS = frozenset(
        {
            "finit",
            "adiabatic_electrons",
            "non_linear",
            "disable_per_ky_norm",
            "adaptive_dt",
            "mixed_precision",
            "backend",
            "parallel_closure",
            "sbp_damping",
            "sbp_origin",
            "fused_linear",
            "fused_bracket",
            "linear_arith",
            "nlapar",
            "nlbpar",
            "collisions",
            "coll_pitch_angle",
            "coll_en_scatter",
            "coll_friction",
            "coll_freq",
            "coll_freq_override",
            "coll_mass_conserve",
            "coll_mom_conservation",
            "coll_ene_conservation",
            "coll_rref",
            "coll_tref",
            "coll_nref",
            "coll_bg_mas",
            "coll_bg_signz",
            "coll_bg_tmp",
            "coll_bg_de",
            "coll_bg_vthrat",
            "n_gpus_sp",
            "n_gpus_vp",
            "n_gpus_mu",
            "dt",
            "naverage",
            "disp_par",
            "sbp_disp",
            "disp_vp",
            "disp_x",
            "disp_y",
            "idisp",
            "disp_par_conserve",
            "disp_par_conserve_kycut",
            "drive_scale",
            "norm_eps",
            "fac_dtim_est",
            "fac_dtim_nl",
            "amp_init",
            "kxmax",
            "kymax",
            "mas",
            "tmp",
            "de",
            "signz",
            "vthrat",
            "vcor",
            "uprim",
            "betaprime",
            "drift_gradp_type",
        }
    )

    def tree_flatten(self):
        aux = {}
        leaves = []
        leaf_keys = []
        for k, v in vars(self).items():
            # arrays must be leaves (aux entries need to be hashable)
            if k in self._STATIC_FIELDS and not hasattr(v, "shape"):
                aux[k] = v
            else:
                leaves.append(v)
                leaf_keys.append(k)
        aux["_leaf_keys"] = tuple(leaf_keys)
        return leaves, aux

    @classmethod
    def tree_unflatten(cls, aux, leaves):
        leaf_keys = aux["_leaf_keys"]
        kwargs = {k: v for k, v in aux.items() if k != "_leaf_keys"}
        kwargs.update(zip(leaf_keys, leaves))
        return cls(**kwargs)


_SPECIES = ("uprim", "rlt", "rln", "mas", "tmp", "de", "signz", "vthrat")
_GEOMETRY = ("shat", "q", "eps", "signB", "kxmax", "kymax")
_SHARDING = ("n_gpus_sp", "n_gpus_vp", "n_gpus_mu")
_COLLISIONS = (
    "coll_pitch_angle",
    "coll_en_scatter",
    "coll_friction",
    "coll_freq",
    "coll_freq_override",
    "coll_mass_conserve",
    "coll_mom_conservation",
    "coll_ene_conservation",
    "coll_rref",
    "coll_tref",
    "coll_nref",
)
_CONTROLS = (
    "idisp",
    "naverage",
    "disable_per_ky_norm",
    "disp_par",
    "sbp_disp",
    "disp_vp",
    "disp_x",
    "disp_y",
    "non_linear",
    "finit",
    "amp_init",
    "fac_dtim_est",
    "fac_dtim_nl",
    "parallel_closure",
    "sbp_damping",
    "sbp_origin",
    "backend",
    "fused_linear",
    "fused_bracket",
    "linear_arith",
    "nlapar",
    "nlbpar",
)
_PHYSICS = ("vcor", "beta", "betaprime", "drift_gradp_type")


def _scalars(source, names, *, prefix=""):
    """Read present controls using the aggregate's scalar types and defaults."""
    result = {}
    for name in names:
        key = name.removeprefix(prefix)
        if key in source:
            value = source[key]
            if name == "idisp" or (name in _SPECIES and hasattr(value, "__len__")) or isinstance(value, jax.Array):
                result[name] = value
            elif name in ("disp_par", "sbp_disp"):
                result[name] = float(value)
            elif name == "sbp_origin":
                result[name] = str(value)
            else:
                result[name] = type(getattr(GKParams, name))(value)
    return result


def gkparams_from_runtime(runtime: dict[str, Any], **overrides: Any) -> GKParams:
    """GKParams from a dict of GKW-style runtime controls (as from ``runtime_params``).

    GKW's ``disp_par`` belongs to its own stencil and is read only with
    ``parallel_closure="native"``. SBP runs take ``sbp_disp`` or its default.

    Args:
        runtime: GKW names (``dtim``, ``naverage``, ``non_linear``, ``nl_dtim_est``, ...)
            and species and geometry scalars.
        overrides: Parameter overrides, applied last.

    Returns:
        GKParams.
    """
    names = (
        *_CONTROLS,
        *_PHYSICS,
        *_SHARDING,
        *_COLLISIONS,
        *_GEOMETRY,
        *_SPECIES,
        "collisions",
        "adiabatic_electrons",
    )
    values = _scalars(runtime, names)
    closure = overrides.get("parallel_closure", values.get("parallel_closure", GKParams.parallel_closure))
    if closure != ParallelClosure.NATIVE:
        values.pop("disp_par", None)
    values["dt"] = float(runtime.get("dtim", GKParams.dt))
    for key in ("tmp_e", "de_e", "coll_bg_mas", "coll_bg_signz", "coll_bg_tmp", "coll_bg_de", "coll_bg_vthrat"):
        if key in runtime:
            values[key] = runtime[key]
    values.update(overrides)
    if "adaptive_dt" not in values:
        values["adaptive_dt"] = values.get("non_linear", False) and bool(runtime.get("nl_dtim_est", True))
    return GKParams(**values)


def gkparams_from_input_and_geometry(
    input_dat_path: str | ParsedInput, geometry: dict[str, Any], **overrides: Any
) -> GKParams:
    """Build GKParams from a GKW ``input.dat`` and a computed geometry dict.

    Geometry scalars come from ``geometry``. Adiabatic runs keep
    only the ion species; every species block becomes a collision background.

    Args:
        input_dat_path: GKW namelist or path to ``input.dat``.
        geometry: Geometry dict, e.g. from :func:`gyaradax.geometry.compute_geometry_from_input`.
        overrides: Parameter overrides.

    Returns:
        GKParams.
    """
    inp = input_dat_path if isinstance(input_dat_path, Mapping) else parse_input_dat(input_dat_path)
    runtime = runtime_params(inp)

    scalars: dict[str, Any] = {
        key: float(np.asarray(geometry[key]).reshape(-1)[0]) for key in _GEOMETRY if key in geometry
    }
    adiabatic = overrides.get("adiabatic_electrons", runtime["adiabatic_electrons"])
    targets, electron, blocks = split_species(inp, adiabatic)
    if adiabatic and len(targets) > 1:
        raise NotImplementedError("The adiabatic solver supports exactly one kinetic ion")
    if targets:
        arrays = species_arrays(blocks)
        for key in ("mas", "tmp", "de", "signz", "vthrat"):
            scalars["coll_bg_" + key] = arrays[key]
        for key, source in (("tmp_e", "temp"), ("de_e", "dens")):
            if source in electron:
                scalars[key] = float(electron[source])
        evolved = arrays if len(targets) == len(blocks) else species_arrays(targets)
        scalars.update(species_scalars(evolved))
    return gkparams_from_runtime(scalars | runtime, **overrides)


def load_config(config_path: str) -> Any:
    return OmegaConf.load(config_path)


def gkparams_from_config(config: Any, **overrides: Any) -> GKParams:
    """Build GKParams from a YAML run configuration.

    Reads the ``solver``, ``physics``, ``geometry``, ``grid``, ``sharding`` and
    ``collisions`` sections.

    Args:
        config: Config from :func:`load_config`.
        overrides: Parameter overrides, applied last.

    Returns:
        GKParams.
    """
    solver = config.solver
    physics = getattr(config, "physics", {})
    geometry_cfg = getattr(config, "geometry", {})
    # separate YAML and GKW defaults for nonlinear CFL and adaptive stepping
    solver_names = (
        *_CONTROLS,
        "dt",
        "disp_par_conserve",
        "disp_par_conserve_kycut",
        "drive_scale",
        "adaptive_dt",
        "mixed_precision",
    )
    params_dict: dict[str, Any] = {"fac_dtim_nl": 0.95} | _scalars(solver, solver_names)
    params_dict.update(_scalars(config.grid, ("adiabatic_electrons",)))
    params_dict.update(_scalars(geometry_cfg, _GEOMETRY))
    params_dict.update(_scalars(physics, _PHYSICS))
    params_dict.update(_scalars(getattr(config, "sharding", None) or {}, _SHARDING))

    collisions = getattr(config, "collisions", None)
    if collisions is not None:
        params_dict["collisions"] = bool(collisions.get("enabled", True))
        params_dict.update(_scalars(collisions, _COLLISIONS, prefix="coll_"))
        if params_dict["collisions"]:
            if "background" in collisions:
                background = collisions["background"]
                keys = ("mas", "signz", "tmp", "de")
                if set(background) != set(keys):
                    raise ValueError("collisions.background requires mas, signz, tmp and de")
                columns = {key: np.asarray(background[key], dtype=float) for key in keys}
                mass, charge, temp, density = columns.values()
                if not mass.size or any(v.ndim != 1 or v.shape != mass.shape for v in columns.values()):
                    raise ValueError("collisions.background requires nonempty arrays of equal length")
                if (not np.isfinite(list(columns.values())).all() or np.any(charge == 0)
                        or any(np.any(v <= 0) for v in (mass, temp, density))):
                    raise ValueError("Invalid collision background species")
                columns["vthrat"] = np.sqrt(temp / mass)
                params_dict.update({f"coll_bg_{key}": col for key, col in columns.items()})
            override = params_dict.get("coll_freq_override", GKParams.coll_freq_override)
            frequency = params_dict.get("coll_freq", GKParams.coll_freq)
            if override and frequency <= 0.0:
                raise ValueError("collisions: freq_override: true needs freq > 0")
            if not override and frequency > 0.0:
                raise ValueError("collisions: freq is used only with freq_override: true")
            if any(params_dict.get(k, 1.0) <= 0 for k in ("coll_rref", "coll_nref", "coll_tref")):
                raise ValueError("collisions: rref, nref and tref must be positive")

    for key in (*_SPECIES, "tmp_e", "de_e"):
        if key in physics:
            value = physics[key]
            if hasattr(value, "__iter__") and not isinstance(value, str):
                if key not in _SPECIES:
                    raise ValueError(f"physics.{key} takes one value for all species")
                value = jnp.array([float(x) for x in value])
            else:
                value = float(value)
            params_dict[key] = value
    if "vthrat" not in physics and "tmp" in physics and "mas" in physics:
        params_dict["vthrat"] = np.sqrt(
            np.asarray(params_dict["tmp"]) / np.asarray(params_dict["mas"])
        )

    return GKParams(**(params_dict | overrides))
