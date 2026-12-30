"""Static SBP scheme choices and array coefficients for parallel transport."""

from dataclasses import dataclass, field

import jax
import numpy as np
from jax import Array

from gyaradax.core.config import SBPDamping


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class CurvatureFactors[T: (np.ndarray, Array)]:
    """Reduced field metric and scalar stencil on regular Fourier modes."""

    profile: T  # (vpar, profile)
    from_moments: T  # (species, profile, moment)
    lift: T  # (profile, vpar)
    basis: T  # (species, profile, mu, field, s, kx, ky)
    root: T  # (field, field, s, kx, ky)
    inverse: T
    taps: T  # (neighbour, s, kx, ky)
    shared_rows: T | None  # parallel weights with one halo row at each end
    surface: T | None  # (field, s, kx, ky)
    surface_root: T | None  # (kx, ky)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class UpwindFactors[T: (np.ndarray, Array)]:
    """Zolotarev poles, even and odd modes, and their velocity Gram tables."""

    paired: bool = field(metadata={"static": True})
    coef_e: T
    lam_e: T
    one_plus_e: T
    omega: T
    phi_e_d2: T
    phi_e_sd: T
    ge_tab: T
    gbe_tab: T
    coef_o: T | None = None
    lam_o: T | None = None
    one_plus_o: T | None = None
    phi_o_d2: T | None = None
    phi_o_sd: T | None = None
    go_tab: T | None = None
    gbo_tab: T | None = None
    xeo_tab: T | None = None
    xee_tab: T | None = None
    geo_tab: T | None = None
    xoo_tab: T | None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class OriginFactors:
    """Energy metric, field constraints and collision factors of the Fourier origin."""

    fm: Array
    mass: Array
    current: Array
    velocity_first: Array
    velocity_second: Array
    edge: Array
    s: Array
    surface: Array
    charge: Array
    u: Array
    charge_direction: Array
    charge_norm: Array
    charge_inverse: Array
    parallel_weight: Array
    curvature_weight: Array | None = None
    row_charge_norm: Array | None = None
    row_coupling: Array | None = None
    row_shift: Array | None = None
    velocity_weight: Array
    ix: Array
    iy: Array
    present: Array
    zeta: Array | None = None
    pressure: Array | None = None
    kappa: Array | None = None
    coupling: Array | None = None
    landau: Array | None = None
    collision_mass_ratio: Array | None = None
    current_dual: Array | None = None
    sigma: Array | None = None
    integration: tuple[Array, ...] | None = None
    landau_current: Array | None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True, kw_only=True)
class SBPStencil[T: (np.ndarray, Array)]:
    """Common derivative on s blocks with reciprocal links on (kx, ky)."""

    norm: T  # (s, 1, 1)
    minus: T  # (kx, ky)
    plus: T  # (kx, ky)
    trace: T  # boundary nodes, inwards from either end
    columns: T  # (tap, s)
    weights: T  # (tap, s, 1, 1)
    link_matrix: T  # (two-sided row, two-sided column)
    link_pairs: T  # (3, link) for receiving kx, previous kx, ky
    link_slot: T  # (side, kx, ky)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, kw_only=True)
class SBPCoefficients[T: (np.ndarray, Array)](SBPStencil[T]):
    """Transport tables with trailing (vpar, mu, s, kx, ky) axes.

    Host assembly uses NumPy. After device placement the leaves are JAX arrays.
    Kinetic runs prepend species. Separable factors keep singleton axes.
    Face tables instead start with the compact open-face index. Only the
    damping choice is static under JIT, and absent tables have no leaves.
    """

    damping: SBPDamping = field(metadata={"static": True})
    active: T  # (kx, ky)
    mass: T
    maxwell: T
    velocity: T
    amplitude: T

    # field inverse and surface correction after vpar contraction
    inverse_rows: T | None = None  # leading field axis
    average: T | None = None  # (s, 1, 1)
    zonal_lift: T | None = None  # (s, kx, ky)
    faces: T | None = None  # (face, 3) for side, kx, ky
    face_slot: T | None = None  # (side, kx, ky)
    ky_face_indices: T | None = None  # (ky, padded face)
    mu_basis: T | None = None  # (face, species, mu, rank)
    face_even_odd: T | None = None  # (face, parity, row, column)
    face_correction: T | None = None  # (face, row, column)

    # trapping, streaming and the orbit adjoint
    skew_lift: T | None = None
    skew_taps: T | None = None  # leading velocity tap axis
    stream_gradient: T | None = None
    stream_v: T | None = None
    z_response: T | None = None
    paired_vp: T | None = None
    t_open: T | None = None
    t_link: T | None = None
    inv_metric: T | None = None
    face_scale: T | None = None
    inv_mu: T | None = None
    velocity_envelope: T | None = None
    correction_row: T | None = None  # (s,)
    sat_source: T | None = None
    sat_lift: T | None = None
    field_taps: T | None = None  # leading spatial tap axis
    stream_sum: T | None = None
    stream_taps: T | None = None  # leading spatial tap axis

    # curvature or upwind volume dissipation
    projected: CurvatureFactors[T] | None = None
    curvature_rows: T | None = None  # s includes one halo on either side
    speed_v: T | None = None
    volume_basis: T | None = None  # (species, mu, rank, s, kx, ky)
    volume_upwind: UpwindFactors[T] | None = None

    # compact skin moments and constrained Fourier origin
    skin_q: T | None = None
    skin_t: T | None = None
    skin_damping: T | None = None
    skin_conserved: T | None = None  # leading (momentum, energy) axis
    origin: OriginFactors | None = None
