"""Typed solver pytrees. Only explicit topology and grid metadata are static."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import jax
from jax import Array
import jax.numpy as jnp

if TYPE_CHECKING:
    from gyaradax.core.sbp import SBPCoefficients
    from gyaradax.backends.cuda.tables import ElectrostaticTables


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class GridCoefficients:
    kx_b: Array
    ky_b: Array
    hyper: Array
    vpmax: Array
    vthrat_max: Array
    dvp: float = field(metadata={"static": True})
    sgr_dist: float = field(metadata={"static": True})
    ixzero: int = field(metadata={"static": True})
    iyzero: int = field(metadata={"static": True})


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class SpectralCoefficients:
    mrad: int = field(metadata={"static": True})
    mphi: int = field(metadata={"static": True})
    mphiw3: int = field(metadata={"static": True})
    fft_scale: Array
    lxinv: Array
    lyinv: Array
    jind: Array
    kx2d: Array
    ky2d: Array
    dum_s: Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class SpeciesCoefficients:
    """Every kinetic leaf has a leading species axis, suitable for vmap."""

    bessel: Array
    fmaxwl: Array
    drift_x: Array
    drift_y: Array
    upar: Array
    utrap: Array
    abs_dum2_par: Array
    abs_dum2_vp: Array
    tmp0: Array
    signz0: Array
    dmaxwel_fm_ek: Array | None = None
    drive_per_ky: Array | None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class Projection:
    s_disp_par_tab: Array
    dproj_w0: Array
    dproj_w1: Array
    dproj_e0: Array
    dproj_e1: Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class StreamingTables:
    s_upar_tab: Array
    s_t7_tab: Array
    projection: Projection | None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class NativeCoefficients:
    par_stencil_class: Array
    s_shift: Array
    kx_shift: Array
    valid_shift: Array
    streaming: StreamingTables


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class CollisionCoefficients:
    stencil: Array
    self_stencil: Array | None = None
    mom_factor: Array | None = None
    ene_factor: Array | None = None
    vpar_weight: Array | None = None
    vsq_weight: Array | None = None

    @property
    def weights(self):
        return self.mom_factor, self.ene_factor, self.vpar_weight, self.vsq_weight


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class FieldCoefficients:
    """Native fields contract full velocity weights, SBP fields contract mu after vp."""

    field_vp: Array | None = None
    phi_weight: Array | None = None
    phi_mu_weight: Array | None = None
    phi_diag: Array | None = None
    phi_corr_weight: Array | None = None
    phi_tmp: Array | None = None
    phi_de: Array | None = None
    phi_tmp_e: Array | None = None
    phi_de_e: Array | None = None
    phi_signz: Array | None = None
    phi_gamma: Array | None = None
    phi_has_zonal: Array | None = None
    phi_ixzero: Array | None = None
    phi_iyzero: Array | None = None
    bpar_weight: Array | None = None
    bpar_mu_weight: Array | None = None
    bpar_chi_factor: Array | None = None
    apar_weight: Array | None = None
    apar_v_weight: Array | None = None
    apar_gyro_weight: Array | None = None
    apar_diag: Array | None = None
    apar_g2f_correction: Array | None = None
    apar_chi_factor: Array | None = None
    apar_chi_vfac: Array | None = None
    g2f_factor: Array | None = None
    g2f_vfac: Array | None = None
    kperp_sq: Array | None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class GeometryTensors:
    """Broadcast quadrature and field data for one species."""

    krho: Array
    ints: Array
    intmu: Array
    intvp: Array
    vpgr: Array
    mugr: Array
    bn: Array
    ffun: Array
    efun: Array
    rfun: Array
    bt_frac: Array
    parseval: Array
    mas: Array
    tmp: Array
    de: Array
    d2X: Array
    signz: Array
    signB: Array
    tmp_e: Array
    de_e: Array
    bessel: Array
    gamma: Array
    has_zonal: Array
    ixzero: Array
    iyzero: Array
    zonal_weights: Array | None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class GKPre:
    """Prepared coefficients for a grid. No backend handles or traced data in metadata."""

    grid: GridCoefficients
    spectral: SpectralCoefficients
    species: SpeciesCoefficients
    fields: FieldCoefficients
    native: NativeCoefficients | None = None
    sbp: SBPCoefficients[Array] | None = None
    collisions: CollisionCoefficients | None = None
    ds: ElectrostaticTables | None = None
    geom_tensors: GeometryTensors | None = None
    linear_dt_limit: Array | None = None

    @property
    def origin(self):
        return self.sbp.origin if self.sbp is not None else None


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class GKState:
    """Time-stepping state carried between blocks.

    Attributes:
        time: Simulation time.
        step: Step counter.
        accumulated_norm_factor: Product of the per-ky renormalisation factors of linear runs.
        window_start_amp: Per-ky mode amplitude at the start of the growth-rate window.
        window_elapsed: Time accumulated since the last growth-rate window ended.
        last_growth_rate: Per-ky growth rate over the current window so far, updated every step.
    """

    time: jnp.ndarray
    step: jnp.ndarray
    accumulated_norm_factor: jnp.ndarray
    window_start_amp: jnp.ndarray
    window_elapsed: jnp.ndarray
    last_growth_rate: jnp.ndarray

    def tree_flatten(self) -> tuple[tuple[jnp.ndarray, ...], None]:
        return tuple(vars(self).values()), None

    @classmethod
    def tree_unflatten(cls, aux_data: None, leaves: tuple[jnp.ndarray, ...]) -> "GKState":
        return cls(*leaves)
