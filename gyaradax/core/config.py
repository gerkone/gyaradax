"""Immutable, typed views of a GKParams run, independent of JAX and I/O."""

from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from jax.typing import ArrayLike


class Backend(StrEnum):
    JAX = "jax"
    CUDA = "cuda"
    AUTO = "auto"


class LinearArithmetic(StrEnum):
    FP64 = "fp64"
    DS = "ds"


class InitialCondition(StrEnum):
    COSINE = "cosine"
    COSINE2 = "cosine2"
    COSINE3 = "cosine3"
    SINE = "sine"
    NOISE = "noise"
    GNOISE = "gnoise"
    ZONAL = "zonal"


class DissipationProjection(IntEnum):
    NONE = 0
    CURRENT = 1
    DENSITY_CURRENT = 2
    ABS_VELOCITY = 3


class DriftGradPType(StrEnum):
    FULL_DRIFT = "full_drift"
    CURV_ONLY = "curv_only"


class ParallelClosure(StrEnum):
    NATIVE = "native"
    SBP_4_2_LINKED = "sbp_4_2_linked"


class SBPDamping(StrEnum):
    CURVATURE = "curvature"
    UPWIND = "upwind"


class SBPOrigin(StrEnum):
    FROZEN = "frozen"
    CONSTRAINED = "constrained"


@dataclass(frozen=True, slots=True)
class Native:
    closure: ClassVar[ParallelClosure] = ParallelClosure.NATIVE


@dataclass(frozen=True, slots=True)
class SBP:
    closure: ClassVar[ParallelClosure] = ParallelClosure.SBP_4_2_LINKED
    damping: SBPDamping
    origin: SBPOrigin


def parallel_scheme(
    closure: ParallelClosure, damping: SBPDamping, origin: SBPOrigin
) -> Native | SBP:
    match closure:
        case ParallelClosure.NATIVE:
            if damping != SBPDamping.CURVATURE:
                raise ValueError("sbp_damping='upwind' requires an SBP closure")
            if origin != SBPOrigin.FROZEN:
                raise ValueError("sbp_origin='constrained' requires an SBP closure")
            return Native()
        case ParallelClosure.SBP_4_2_LINKED:
            return SBP(damping, origin)


@dataclass(frozen=True, slots=True)
class Execution:
    backend: Backend
    linear_arith: LinearArithmetic
    mixed_precision: bool
    fused_linear: bool
    fused_bracket: bool
    n_gpus_sp: int
    n_gpus_vp: int
    n_gpus_mu: int


@dataclass(frozen=True, slots=True)
class Integration:
    dt: float
    naverage: int
    norm_eps: float
    disable_per_ky_norm: bool
    finit: InitialCondition
    amp_init: float
    adaptive_dt: bool
    fac_dtim_est: float
    fac_dtim_nl: float


@dataclass(frozen=True, slots=True)
class Numerics:
    parallel: Native | SBP
    parallel_disp: float  # disp_par or sbp_disp, whichever belongs to the closure
    disp_vp: float
    disp_x: float
    disp_y: float
    idisp: int
    disp_par_conserve: DissipationProjection
    disp_par_conserve_kycut: float
    kxmax: float
    kymax: float


@dataclass(frozen=True, slots=True)
class Physics:
    signB: float
    drive_scale: float
    non_linear: bool
    adiabatic_electrons: bool
    vcor: "ArrayLike"
    uprim: "ArrayLike"
    nlapar: bool
    nlbpar: bool
    beta: "ArrayLike"
    betaprime: "ArrayLike"
    drift_gradp_type: DriftGradPType
    collisions: bool
    coll_pitch_angle: bool
    coll_en_scatter: bool
    coll_friction: bool
    coll_freq: float
    coll_freq_override: bool
    coll_mass_conserve: bool
    coll_rref: float
    coll_tref: float
    coll_nref: float
    coll_bg_mas: "ArrayLike | None"
    coll_bg_signz: "ArrayLike | None"
    coll_bg_tmp: "ArrayLike | None"
    coll_bg_de: "ArrayLike | None"
    coll_bg_vthrat: "ArrayLike | None"
    coll_mom_conservation: bool
    coll_ene_conservation: bool
    rlt: "ArrayLike"
    rln: "ArrayLike"
    mas: "ArrayLike"
    tmp: "ArrayLike"
    de: "ArrayLike"
    signz: "ArrayLike"
    vthrat: "ArrayLike"
    tmp_e: "ArrayLike | None"
    de_e: "ArrayLike | None"
