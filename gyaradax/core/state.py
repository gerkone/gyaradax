"""Pytree containers: precomputed coefficients (:class:`GKPre`) and the run state (:class:`GKState`)."""

from collections.abc import ItemsView, KeysView
from typing import Any, Protocol
from dataclasses import dataclass, field

import jax
from jax import Array
import jax.numpy as jnp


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
    phi_ints: Array | None = None
    phi_has_zonal: Array | None = None
    phi_ixzero: Array | None = None
    phi_iyzero: Array | None = None
    bpar_weight: Array | None = None
    bpar_mu_weight: Array | None = None
    bpar_chi_factor: Array | None = None
    apar_weight: Array | None = None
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


class Precompute(Protocol):
    """Read-only mapping interface shared by :class:`GKPre` and plain dicts.

    Values are heterogeneous: JAX arrays, nested dicts and static metadata
    (``nl_m*``, ``ixzero``, ``iyzero``, ``nsp``).
    """

    def __contains__(self, key: object) -> bool: ...

    def __getitem__(self, key: str) -> Any: ...

    def get(self, key: str, default: Any = None) -> Any: ...

    def items(self) -> ItemsView[str, Any]: ...

    def keys(self) -> KeysView[str]: ...


@jax.tree_util.register_pytree_node_class
class GKPre:
    """Precomputed coefficients, as returned by :func:`gyaradax.operators.precompute.linear_precompute`.

    A dict-like pytree: arrays (also inside nested dicts) are leaves, while
    FFT sizes (``nl_m*``), ``ixzero``, ``iyzero``, ``nsp`` and other non-array
    values are static auxiliary data, so they stay Python ints under ``jit``.
    """

    def __init__(self, items: dict[str, Any]) -> None:
        self._items: dict[str, Any] = items

    def tree_flatten(self) -> tuple[tuple[Any, ...], dict[str, Any]]:
        leaves = []
        leaf_keys = []
        aux = {}
        for k, v in self._items.items():
            if k.startswith("nl_m") or k in ("ixzero", "iyzero", "nsp"):
                aux[k] = v
            elif isinstance(v, dict):
                # flatten dict values into leaves so traced arrays stay out of aux
                for dk, dv in sorted(v.items()):
                    leaves.append(dv)
                    leaf_keys.append(f"{k}.{dk}")
            elif hasattr(v, "shape") and hasattr(v, "dtype"):
                # jax arrays AND abstract ShapeDtypeStruct (jax.eval_shape)
                leaves.append(v)
                leaf_keys.append(k)
            else:
                aux[k] = v
        return tuple(leaves), {"leaf_keys": tuple(leaf_keys), "aux": aux}

    @classmethod
    def tree_unflatten(cls, metadata: dict[str, Any], leaves: tuple[Any, ...]) -> "GKPre":
        items: dict[str, Any] = {}
        for key, val in zip(metadata["leaf_keys"], leaves):
            if "." in key:
                parent, child = key.split(".", 1)
                if parent not in items:
                    items[parent] = {}
                items[parent][child] = val
            else:
                items[key] = val
        items.update(metadata["aux"])
        return cls(items)

    def __contains__(self, key: object) -> bool:
        return key in self._items

    def __getitem__(self, key: str) -> Any:
        return self._items[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._items.get(key, default)

    def items(self) -> ItemsView[str, Any]:
        return self._items.items()

    def keys(self) -> KeysView[str]:
        return self._items.keys()


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class GKState:
    """Time-stepping state carried between blocks.

    Attributes:
        time: Simulation time.
        step: Step counter.
        accumulated_norm_factor: Product of the per-ky renormalisation factors of linear runs.
        window_start_amp: Per-ky mode amplitude at the start of the growth-rate window.
        last_growth_rate: Per-ky growth rate over the current window so far, updated every step.
    """

    time: jnp.ndarray
    step: jnp.ndarray
    accumulated_norm_factor: jnp.ndarray
    window_start_amp: jnp.ndarray
    last_growth_rate: jnp.ndarray

    def tree_flatten(self) -> tuple[tuple[jnp.ndarray, ...], None]:
        return tuple(vars(self).values()), None

    @classmethod
    def tree_unflatten(cls, aux_data: None, leaves: tuple[jnp.ndarray, ...]) -> "GKState":
        return cls(*leaves)
