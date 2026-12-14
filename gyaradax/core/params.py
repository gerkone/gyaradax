"""Run parameters: the :class:`GKParams` pytree and its builders from YAML and GKW input."""

import math
import os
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
    Numerics,
    ParallelClosure,
    Physics,
    SBPDamping,
    SBPOrigin,
    parallel_scheme,
)
from gyaradax.core.jax_config import enable_x64
from gyaradax.io.gkw import (
    as_int,
    load_runtime_params,
    load_scalars,
    parse_input_dat,
    species_blocks,
)

enable_x64()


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
    ``rln`` and ``beta``. The geometry scalars (``shat``, ``q``, ``eps``, ...) are
    informational: the solver reads them from the geometry dict, so differentiate
    through :func:`~gyaradax.geometry.geom.compute_geometry` instead.
    Species fields (``rlt``, ``rln``, ``mas``, ``tmp``, ``de``, ``signz``,
    ``vthrat``) are scalars for one species or arrays of length ``nsp``.
    Field names follow the GKW namelists (``control``, ``gridsize``,
    ``species``, ``geom``, ``collisions``, ``rotation``).

    Attributes:
        dt: Time step (``dtim``); with ``adaptive_dt`` the starting value and the upper bound.
        naverage: Steps per normalisation / growth-rate window.
        disp_par: Parallel (s) hyper-dissipation coefficient.
        disp_vp: Parallel-velocity dissipation coefficient.
        disp_x: Radial (kx) hyper-dissipation coefficient.
        disp_y: Binormal (ky) hyper-dissipation coefficient.
        idisp: Dissipation scaling, as GKW ``idisp`` (1 / -1: abs(vpar), 2: rms velocity).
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
        parallel_closure: Parallel orbit and damping ("native", "sbp_4_1", "sbp_4_2" or "sbp_4_2_linked").
        sbp_damping: SBP volume form ("curvature" or "upwind"), scaled by disp_par.
        sbp_origin: Fourier origin evolution ("frozen" or "constrained").
        backend: ``"jax"``, ``"cuda"`` or ``"auto"``.
        use_z2z: Z2Z instead of R2C FFTs in the JAX bracket (ignored by CUDA).
        fused_linear: CUDA: one fused electrostatic linear kernel (with
            collisions, RK4 stage updates and field moments).
        fused_bracket: CUDA: pack and unpack the mixed-precision v6 bracket
            inside the cuFFT callbacks.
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
        kthnorm: Binormal wavenumber normalisation.
        Rref: Reference major radius (normalised).
        d2X: Radial derivative normalisation of the geometry.
        signB: Sign of the magnetic field.
        dvp: Parallel-velocity grid spacing.
        sgr_dist: Parallel (s) grid spacing.
        kxmax: Largest radial wavenumber (internal units); fallback when the geometry has none.
        kymax: Largest binormal wavenumber (internal units); fallback when the geometry has none.
        dgrid: Grid density normalisation of the Maxwellian.
        tgrid: Grid temperature normalisation.
        n_gpus_sp: Devices on the species axis.
        n_gpus_vp: Devices on the vpar axis.
        n_gpus_mu: Devices on the mu axis.
    """

    dt: float = 0.01
    naverage: int = 40
    disp_par: float = 1.0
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
    backend: str = "jax"
    use_z2z: bool = False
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
    kthnorm: float = 1.0
    Rref: float = 1.0
    d2X: float = 1.0
    signB: float = 1.0

    dvp: float = 1.0
    sgr_dist: float = 1.0
    kxmax: float = 1.0
    kymax: float = 1.0
    dgrid: float = 1.0
    tgrid: float = 1.0

    n_gpus_sp: int = 1
    n_gpus_vp: int = 1
    n_gpus_mu: int = 1

    parallel_closure: str = "native"
    sbp_damping: str = "curvature"
    sbp_origin: str = "frozen"

    def _choice[E: StrEnum | IntEnum](self, enum: type[E], name: str) -> E:
        value = getattr(self, name)
        try:
            choice = enum(value)
        except ValueError:
            raise ValueError(f"Unknown {name} {value!r}") from None
        # OmegaConf serializes enum names, while the external schema uses values.
        if type(value) is not type(choice.value):
            object.__setattr__(self, name, choice.value)
        return choice

    def _set_view(self, name: str, group: type, **normalized: Any) -> None:
        values = {f.name: getattr(self, f.name) for f in fields(group) if f.name not in normalized}
        object.__setattr__(self, name, group(**values, **normalized))

    def __post_init__(self):
        # Normalize static controls without coercing any traced physics values.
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
        scheme = parallel_scheme(
            self._choice(ParallelClosure, "parallel_closure"),
            self._choice(SBPDamping, "sbp_damping"),
            self._choice(SBPOrigin, "sbp_origin"),
        )
        self._set_view(
            "numerics",
            Numerics,
            parallel=scheme,
            disp_par_conserve=self._choice(DissipationProjection, "disp_par_conserve"),
        )

        physics, execution = self.physics, self.execution
        if self.constrained_origin:
            if physics.nlbpar and not physics.nlapar:
                raise ValueError("sbp_origin with nlbpar requires nlapar")
            if physics.nlapar and physics.adiabatic_electrons:
                raise ValueError("sbp_origin with nlapar requires kinetic electrons")
        if isinstance(self.numerics.parallel, SBP) and (
            execution.n_gpus_sp * execution.n_gpus_vp * execution.n_gpus_mu > 1
        ):
            raise NotImplementedError("SBP parallel closure does not support a multi-GPU mesh")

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
            raise ValueError("kinetic sbp_origin='constrained' requires odd ns")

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
            "use_z2z",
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
            "dvp",
            "sgr_dist",
            "kxmax",
            "kymax",
            "mas",
            "tmp",
            "de",
            "signz",
            "vthrat",
            "dgrid",
            "tgrid",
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


_SPECIES = ("rlt", "rln", "mas", "tmp", "de", "signz", "vthrat")
_GEOMETRY = (
    "shat",
    "q",
    "eps",
    "kthnorm",
    "Rref",
    "d2X",
    "signB",
    "dvp",
    "sgr_dist",
    "kxmax",
    "kymax",
)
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
    "naverage",
    "disp_par",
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
_PHYSICS = ("beta", "betaprime", "drift_gradp_type")


def _scalars(source, names, *, prefix=""):
    """Read present controls using the aggregate's scalar types and defaults."""
    result = {}
    for name in names:
        key = name.removeprefix(prefix)
        if key in source:
            value = source[key]
            if (name in _SPECIES and hasattr(value, "__len__")) or isinstance(value, jax.Array):
                result[name] = value
            else:
                result[name] = type(getattr(GKParams, name))(value)
    return result


def gkparams_from_runtime(runtime: dict[str, Any], **overrides: Any) -> GKParams:
    """GKParams from a dict of GKW-style runtime controls (as from ``load_scalars``).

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
        "dgrid",
        "tgrid",
    )
    values = _scalars(runtime, names)
    values["dt"] = float(runtime.get("dtim", GKParams.dt))
    values["adaptive_dt"] = values.get("non_linear", False) and bool(
        runtime.get("nl_dtim_est", True)
    )
    for key in ("coll_bg_mas", "coll_bg_signz", "coll_bg_tmp", "coll_bg_de", "coll_bg_vthrat"):
        if key in runtime:
            values[key] = runtime[key]
    return GKParams(**(values | overrides))


def gkparams_from_input_dat(input_dat_path: str, **overrides: Any) -> GKParams:
    """Load all runtime, physics, and geometry scalars from a GKW run directory.

    Args:
        input_dat_path: Path to the GKW input.dat file.
        overrides: Manual parameter overrides.

    Returns:
        Configured GKParams instance.
    """
    directory = os.path.dirname(input_dat_path)
    scalars = load_scalars(directory)
    return gkparams_from_runtime(scalars, **overrides)


def gkparams_from_input_and_geometry(
    input_dat_path: str, geometry: dict[str, Any], **overrides: Any
) -> GKParams:
    """Build GKParams from a GKW ``input.dat`` and a computed geometry dict.

    Unlike :func:`gkparams_from_input_dat` this needs no ``geom.dat`` or other
    GKW output: the geometry scalars come from ``geometry``. Adiabatic runs keep
    only the ion species; every species block becomes a collision background.

    Args:
        input_dat_path: Path to the GKW ``input.dat``.
        geometry: Geometry dict, e.g. from :func:`gyaradax.geometry.compute_geometry_from_input`.
        overrides: Parameter overrides.

    Returns:
        GKParams.
    """
    runtime = load_runtime_params(input_dat_path)
    inp = parse_input_dat(input_dat_path)

    scalars: dict[str, Any] = {
        key: float(np.asarray(geometry[key]).reshape(-1)[0]) for key in _GEOMETRY if key in geometry
    }
    # The first num_sp blocks are targets. All blocks contribute to collisions.
    num_sp = as_int(inp.get("gridsize", {}).get("number_of_species", 1), 1)
    blocks = species_blocks(inp)
    if blocks[:num_sp]:
        background = {
            key: np.array([float(sp.get(source, 1.0)) for sp in blocks])
            for key, source in (("mas", "mass"), ("tmp", "temp"), ("de", "dens"), ("signz", "z"))
        }
        background["vthrat"] = np.sqrt(background["tmp"] / background["mas"])
        scalars.update({f"coll_bg_{key}": values for key, values in background.items()})
        targets = {key: values[:num_sp] for key, values in background.items()}
        for key in ("rlt", "rln"):
            targets[key] = np.array([float(sp.get(key, 0.0)) for sp in blocks[:num_sp]])
        ions = targets["signz"] > 0
        if runtime["adiabatic_electrons"] and ions.any():
            targets = {key: values[ions] for key, values in targets.items()}
        scalars.update(
            {
                key: float(values[0]) if len(values) == 1 else values
                for key, values in targets.items()
            }
        )
    return gkparams_from_runtime(scalars | runtime | overrides)


def load_config(config_path: str) -> Any:
    return OmegaConf.load(config_path)


def gkparams_from_config(config: Any, **overrides: Any) -> GKParams:
    """Build GKParams from a YAML run configuration.

    Reads the ``solver``, ``physics``, ``geometry``, ``grid``, ``sharding`` and
    ``collisions`` sections. Grid spacings (``sgr_dist``, ``dvp``) and the
    largest wavenumbers (``kxmax``, ``kymax``) are derived from ``grid`` when the
    config does not set them.

    Args:
        config: Config from :func:`load_config`.
        overrides: Parameter overrides, applied last.

    Returns:
        GKParams.
    """
    solver = config.solver
    physics = getattr(config, "physics", {})
    geometry_cfg = getattr(config, "geometry", {})
    grid_cfg = config.grid
    # YAML and GKW intentionally differ in their nonlinear CFL and adaptive defaults.
    solver_names = (
        *_CONTROLS,
        "dt",
        "idisp",
        "disp_par_conserve",
        "disp_par_conserve_kycut",
        "drive_scale",
        "adaptive_dt",
        "mixed_precision",
        "use_z2z",
        "disable_per_ky_norm",
    )
    params_dict: dict[str, Any] = {"fac_dtim_nl": 0.95} | _scalars(solver, solver_names)
    params_dict.update(_scalars(grid_cfg, ("adiabatic_electrons",)))
    params_dict.update(_scalars(geometry_cfg, _GEOMETRY))
    params_dict.update(_scalars(physics, _PHYSICS))
    params_dict.update(_scalars(getattr(config, "sharding", None) or {}, _SHARDING))

    collisions = getattr(config, "collisions", None)
    if collisions is not None:
        params_dict["collisions"] = bool(collisions.get("enabled", True))
        params_dict.update(_scalars(collisions, _COLLISIONS, prefix="coll_"))
        if params_dict["collisions"]:
            override = params_dict.get("coll_freq_override", GKParams.coll_freq_override)
            frequency = params_dict.get("coll_freq", GKParams.coll_freq)
            if override and frequency <= 0.0:
                raise ValueError("collisions: freq_override: true needs freq > 0")
            if not override and frequency > 0.0:
                raise ValueError("collisions: freq is used only with freq_override: true")
            if any(params_dict.get(k, 1.0) <= 0 for k in ("coll_rref", "coll_nref", "coll_tref")):
                raise ValueError("collisions: rref, nref and tref must be positive")

    for key in (*_SPECIES, "dgrid", "tgrid", "tmp_e", "de_e"):
        if key in physics:
            value = physics[key]
            if hasattr(value, "__iter__") and not isinstance(value, str):
                # dgrid and tgrid are scalar even when given as per-species lists.
                value = jnp.array([float(x) for x in value]) if key in _SPECIES else float(value[0])
            else:
                value = float(value)
            params_dict[key] = value
    if "vthrat" not in physics and "tmp" in physics and "mas" in physics:
        params_dict["vthrat"] = np.sqrt(
            np.asarray(params_dict["tmp"]) / np.asarray(params_dict["mas"])
        )

    # derive sgr_dist/dvp from grid params when missing (matches compute_geometry).
    # Without these, the parallel stencil divides by sgr_dist=1.0 instead of 1/ns,
    # making terms I and VII ~ns times too weak. Same applies to dvp/kxmax/kymax.
    if "sgr_dist" not in params_dict:
        ns = int(getattr(grid_cfg, "ns", 16))
        nperiod = int(getattr(grid_cfg, "nperiod", 1))
        if ns > 1:
            params_dict["sgr_dist"] = (2.0 * nperiod - 1.0) / ns
    if "dvp" not in params_dict:
        nvpar = int(getattr(grid_cfg, "nvpar", 32))
        vpar_max = float(getattr(grid_cfg, "vpar_max", 3.0))
        if nvpar > 0:
            params_dict["dvp"] = 2.0 * vpar_max / nvpar

    # derive kxmax/kymax from grid params (internal units: krho/kthnorm and kxrh).
    # Fallback is GKParams default 1.0.
    nkx = int(getattr(grid_cfg, "nkx", 1))
    nky = int(getattr(grid_cfg, "nky", 1))
    krhomax = float(getattr(grid_cfg, "krhomax", 0.0))
    q = float(getattr(geometry_cfg, "q", 1.0))
    shat = float(getattr(geometry_cfg, "shat", 0.0))
    eps = float(getattr(geometry_cfg, "eps", 0.1))
    ikxspace = int(getattr(grid_cfg, "ikxspace", 5))
    geom_type = str(getattr(geometry_cfg, "geometry_model", "s-alpha"))
    match geom_type:
        case "s-alpha":
            kthnorm = q / (2.0 * math.pi * eps)
        case "circ":
            # Lapillonne normalization for circular geometry.
            kthnorm = (1.0 / (2.0 * math.pi * (1.0 + eps))) * math.sqrt(
                1.0 + (1.0 - eps**2) * (q / max(eps, 1e-12)) ** 2
            )
        case _:
            kthnorm = 1.0
    if "kymax" not in params_dict and krhomax > 0 and nky > 1:
        params_dict["kymax"] = krhomax / kthnorm
    if (
        "kxmax" not in params_dict
        and nkx > 1
        and krhomax > 0
        and nky > 1
        and abs(shat) > 1e-12
        and abs(eps) > 1e-12
    ):
        ky_min_internal = krhomax / max(nky - 1, 1) / kthnorm
        kxspace = abs(q * shat * ky_min_internal / (eps * max(ikxspace, 1)))
        params_dict["kxmax"] = (nkx - 1) // 2 * kxspace

    return GKParams(**(params_dict | overrides))
