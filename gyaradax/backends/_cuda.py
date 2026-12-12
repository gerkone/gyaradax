"""CUDA backend for solver operations using custom FFI kernels.

Provides fused stencil application and nonlinear bracket kernels
from cuda_kernels/. Falls back gracefully if the shared library
is not compiled.
"""

import ctypes
import functools
import logging
import math
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import ffi
from jax.sharding import PartitionSpec

import gyaradax.operators.stencils as stencils
import gyaradax.sharding as sharding
from gyaradax.backends._sbp_cuda import sbp_linear_rhs
from gyaradax.backends.ops import SolverOps, warn_once
from gyaradax.core.state import GKPre
from gyaradax.operators.collisions import (
    CONSERVATION_KEYS,
    collision_term,
    collisions_on,
    conservation_correction,
)
from gyaradax.operators.fields import g_to_f
from gyaradax.operators.precompute import build_jind, prime_factors_smallereq_than

log = logging.getLogger(__name__)

_CUDA_KERNELS_DIR = Path(__file__).parent / "cuda_kernels"
LIB_PATH = _CUDA_KERNELS_DIR / "libgyaradax_cuda.so"
_ffi_registered = False
# set when the library carries the cuFFTDx (v6) bracket; GYARADAX_BRACKET=v5 forces the v5 pipeline
_has_bracket_v6 = False
_has_linear_es = False
_has_collision_rhs = False
_has_linear_ds = False
_has_sbp = False


# kernel-side fallbacks (e.g. a cuFFT callback the plan-time probe found skipped) report here
_WARN_HOOK = ctypes.CFUNCTYPE(None, ctypes.c_char_p)(lambda msg: warn_once(log, msg.decode()))


def _cuda_zero_mode_index(pre: GKPre, key: str, size: int) -> np.int32:
    idx = int(pre[key])
    if not 0 <= idx < size:
        raise ValueError(f"{key}={idx} out of bounds for size {size}")
    return np.int32(idx)


def _register_ffi():
    global _ffi_registered, _has_bracket_v6, _has_linear_es, _has_collision_rhs, _has_linear_ds
    global _has_sbp
    if _ffi_registered:
        return True

    if not LIB_PATH.exists():
        return False

    try:
        _lib = ctypes.cdll.LoadLibrary(str(LIB_PATH))
    except (OSError, AttributeError) as exc:
        log.warning("CUDA library failed to load: %s", exc)
        return False

    targets = {
        # Nonlinear bracket kernels (production variants)
        "cufft_graph_bracket_true_fp32_ffi": _lib.cufft_graph_bracket_true_fp32_ffi,
        "cufft_graph_bracket_fp64_ffi": _lib.cufft_graph_bracket_fp64_ffi,
        "linear_rhs_fused_ffi": _lib.linear_rhs_fused_ffi,
        "field_moments_ffi": _lib.field_moments_ffi,
    }

    for name in ("cufft_bracket_v6_fp32_ffi", "cufft_bracket_v6_fp64_ffi"):
        if hasattr(_lib, name):
            targets[name] = getattr(_lib, name)
    _has_bracket_v6 = "cufft_bracket_v6_fp32_ffi" in targets
    for name in (
        "bracket_plane_ffi",
        "sbp_linear_rhs_ffi",
        "linear_rhs_es_ffi",
        "linear_rhs_es_rk_ffi",
        "collision_rhs_ffi",
        "linear_rhs_ds_ffi",
        "linear_rhs_ds_rk_ffi",
    ):
        if hasattr(_lib, name):
            targets[name] = getattr(_lib, name)
    _has_sbp = "sbp_linear_rhs_ffi" in targets
    _has_linear_es = "linear_rhs_es_rk_ffi" in targets
    _has_collision_rhs = "collision_rhs_ffi" in targets
    _has_linear_ds = "linear_rhs_ds_rk_ffi" in targets

    for name, symbol in targets.items():
        try:
            ffi.register_ffi_target(name, ffi.pycapsule(symbol), platform="CUDA")
        except (AttributeError, RuntimeError):
            pass
    if hasattr(_lib, "gyaradax_set_warn_hook"):
        _lib.gyaradax_set_warn_hook(_WARN_HOOK)

    _ffi_registered = True
    return True


def is_available():
    """Check if CUDA FFI kernels are compiled and a GPU is present."""
    if not LIB_PATH.exists():
        return False
    try:
        return bool(jax.devices("cuda"))
    except RuntimeError:
        return False


# parallel-stencil taps summed by linear_rhs_fused.cu
PAR_TAP_LO, PAR_TAP_HI = 2, 7
_PAR_TABLES = ("s_upar_tab", "s_t7_tab", "s_disp_par_tab")

# mesh axes of the leading dims of the linear_rhs_es / linear_rhs_ds table arguments (phi .. coll)
_ES_TABLE_AXES = (
    (),
    ("sp", "mu"),
    ("sp", "vp"),
    ("sp", "vp", "mu"),
    (),
    (),
    ("sp", "mu"),
    ("sp", "vp", "mu"),
    ("sp", "vp", "mu"),
    ("sp", "vp", "mu"),
    ("sp", "vp", "mu"),
    (),
    (),
    (),
    ("sp", None, "vp", "mu"),
)


def _vel_axes(df) -> Tuple[str, ...]:
    return ("sp", "vp", "mu") if df.ndim == 6 else ("vp", "mu")


def _assert_dead_taps_zero(pre: GKPre) -> None:
    """Raise if a parallel-stencil table is nonzero outside the taps the kernel sums."""
    dead = [i for i in range(9) if not PAR_TAP_LO <= i < PAR_TAP_HI]
    for key in _PAR_TABLES:
        # AOT lowering rebuilds the ops pytree with metadata-only leaves.
        if key not in pre or isinstance(pre[key], (jax.stages.ArgInfo, jax.ShapeDtypeStruct)):
            continue
        try:
            tab = np.asarray(pre[key])
        except (jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError,
                TypeError):
            continue                      # tracer under jit
        if tab.shape[-1] != 9:
            raise ValueError(f"{key} has {tab.shape[-1]} taps, kernel assumes 9")
        bad = [i for i in dead if np.abs(tab[..., i]).max() != 0.0]
        if bad:
            raise ValueError(
                f"{key} is nonzero at taps {bad}, which the CUDA linear kernel "
                f"does not sum (it covers {PAR_TAP_LO}..{PAR_TAP_HI - 1}). "
                "A wider parallel stencil needs PAR_TAP_LO/HI widened in "
                "kernels/linear_rhs_fused.cu and this guard updated.")


def _bracket_mrad(native: int, nkx: int, ixzero: int, strides: Tuple[int, int], fp64: bool) -> int:
    """Padded kx size of the v6 bracket: the smallest alias-free 7-smooth single-kernel length.

    Retained modes -kn..kp alias below m_min = max(2 kp + kn, 2 kn + kp) + 1, and every size from
    there up gives the same retained product. A plan that needs no workspace is a single kernel;
    larger prime factors get single but slow kernels. GYARADAX_BRACKET_MRAD=native|auto|N overrides
    the choice; native is kept when no candidate up to it qualifies or the probe is missing.
    """
    kn, kp = ixzero, nkx - 1 - ixzero
    m_min = max(2 * kp + kn, 2 * kn + kp) + 1
    choice = os.environ.get("GYARADAX_BRACKET_MRAD", "auto")
    if choice == "native":
        return native
    if choice != "auto":
        m = int(choice)
        if m < m_min:
            raise ValueError(f"GYARADAX_BRACKET_MRAD={m} aliases: the kx product needs {m_min}")
        return m
    return _single_kernel_mrad(native, m_min, strides, fp64)


def _probe(name: str, restype, argtypes):
    fn = getattr(ctypes.cdll.LoadLibrary(str(LIB_PATH)), name, None)
    if fn is not None:
        fn.restype, fn.argtypes = restype, argtypes
    return fn


@functools.lru_cache(maxsize=None)
def _device_sm() -> int:
    major, minor = str(jax.devices("cuda")[0].compute_capability).split(".")
    return 100 * int(major) + 10 * int(minor)


@functools.lru_cache(maxsize=None)
def v6_build(fp64: bool, sm: Optional[int] = None) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """SM values (e.g. 900) of the v6 bracket build and its row FFT sizes on SM sm (this GPU)."""
    archs_fn = _probe("gyaradax_bracket_v6_archs", ctypes.c_int, (ctypes.c_void_p, ctypes.c_int))
    sizes_fn = _probe(
        "gyaradax_bracket_v6_sizes",
        ctypes.c_int,
        (ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int),
    )
    if archs_fn is None or sizes_fn is None:
        return (), ()
    buf = (ctypes.c_int * 4096)()
    archs = tuple(buf[: archs_fn(buf, len(buf))])
    sizes = tuple(buf[: sizes_fn(_device_sm() if sm is None else sm, int(fp64), buf, len(buf))])
    return archs, sizes


@functools.lru_cache(maxsize=None)
def plane_mrad(nkx: int) -> int:
    """Return the padded X length, or zero when the plane does not fit this GPU/build."""
    probe = _probe("gyaradax_bracket_plane_mrad", ctypes.c_int, (ctypes.c_int,))
    if probe is None:
        return 0
    return probe(nkx)


@functools.lru_cache(maxsize=None)
def _v6_row_size(fp64: bool, mphi: int, nky: int, b_df: int, nsp: int, b_inner: int):
    """Row FFT length of the v6 bracket for these planes, or (None, why v5 runs instead).

    The native length mphi is kept when built; otherwise the smallest built length >= 3 nky - 2,
    which keeps the ky product alias-free like any length from there up.
    """
    if not _has_bracket_v6:
        return None, "library built without cuFFTDx (pip install nvidia-mathdx, then rebuild)"
    sm = _device_sm()
    archs, sizes = v6_build(fp64, sm)
    if not archs:
        return None, "the CUDA library predates the v6 size list (rebuild it)"
    if sm not in archs:
        built = ", ".join(str(a // 10) for a in archs)
        return None, f"not built for SM {sm // 10} (built: {built}; extend GPU_ARCHITECTURES)"
    m = mphi if mphi in sizes else min((s for s in sizes if s >= 3 * nky - 2), default=None)
    if m is None:
        return None, (
            f"no row FFT size >= {3 * nky - 2} for nky {nky} (largest built "
            f"{max(sizes, default=0)}; rebuild with BRACKET_V6_NKY_MAX >= {nky})"
        )
    probe = _probe("gyaradax_bracket_v6_supported", ctypes.c_int, (ctypes.c_int,) * 6)
    if probe is None or not probe(int(fp64), m, b_df, nky, nsp, b_inner):
        return None, f"{b_df} df planes per device, v6 needs an even number"
    if m != mphi:
        log.info("bracket: ky FFT size %d instead of %d (v6 row kernels)", m, mphi)
    return m, None


def _bracket_v6_row_size(fp64: bool, mphi: int, nky: int, b_df: int, nsp: int, b_inner: int):
    """Row FFT length of the v6 bracket, or None for v5 (GYARADAX_BRACKET=v5, or with a warning)."""
    if os.environ.get("GYARADAX_BRACKET", "auto") == "v5":
        return None
    m, reason = _v6_row_size(fp64, mphi, nky, b_df, nsp, b_inner)
    if reason is not None:
        warn_once(log, f"the bracket runs v5 instead of v6: {reason}")
    return m


@functools.lru_cache(maxsize=None)
def _single_kernel_mrad(native: int, m_min: int, strides: Tuple[int, int], fp64: bool) -> int:
    probe = _probe(
        "gyaradax_fft_workspace", ctypes.c_longlong, (ctypes.c_int, ctypes.c_longlong, ctypes.c_int)
    )
    if probe is None:
        return native
    for m in range(m_min, native + 1):
        if prime_factors_smallereq_than(m, 7) and all(probe(m, s, int(fp64)) == 0 for s in strides):
            if m != native:
                log.info("bracket: kx FFT size %d instead of %d (single cuFFT kernel)", m, native)
            return m
    return native


@jax.tree_util.register_pytree_node_class
class CUDAOps(SolverOps):
    """CUDA implementation of the solver operations, with fused FFI kernels.

    The linear RHS, the field moments and the bracket (cuFFT and cuFFTDx) run as
    custom kernels. The bracket is Z2Z only; ``use_z2z=True`` is ignored with a
    warning. Not differentiable.
    """

    def __init__(
        self,
        pre: GKPre,
        use_z2z: bool = False,
        mixed_precision: bool = True,
        mesh=None,
        fused_bracket: bool = False,
    ):
        if "sbp" in pre:
            if pre["sbp"]["trace"].shape != (4,):
                raise NotImplementedError("sbp_4_1 requires the JAX backend")
            if mesh is not None:
                raise NotImplementedError("SBP parallel closure does not support a multi-GPU mesh")
        _register_ffi()
        if "sbp" in pre and not _has_sbp:
            raise RuntimeError("Rebuild libgyaradax_cuda.so to enable sbp_4_2")
        if use_z2z:
            log.warning("CUDA backend: use_z2z=True ignored (CUDA is Z2Z-only)")

        super().__init__(pre, use_z2z, mixed_precision, mesh)
        # fp64 always uses callbacks and needs only one cached plan per grid
        self.fused_bracket = mixed_precision and fused_bracket
        _assert_dead_taps_zero(pre)
        if float(np.asarray(stencils.VPAR_D1)[2]) != 0.0:
            raise ValueError("VPAR_D1 centre tap is not 0; linear_rhs_fused.cu drops it")

    def tree_flatten(self):
        children, aux = super().tree_flatten()
        return children, aux + (self.fused_bracket,)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        use_z2z, mixed_precision, mesh, fused_bracket = aux_data
        return cls(children[0], use_z2z, mixed_precision, mesh, fused_bracket)

    def _pack_shift_maps(self):
        """Pack precomputed shift maps into (9, ns, nkx, nky, 2) int32 array."""
        valid_jax = jnp.array(self.pre["valid_shift"])
        s_map_jax = jnp.where(valid_jax, self.pre["s_shift"], -1).astype(jnp.int32)
        kx_map_jax = jnp.array(self.pre["kx_shift"]).astype(jnp.int32)
        return jnp.stack([s_map_jax, kx_map_jax], axis=-1).copy()

    def _linear_rhs_fused(
        self,
        df: jnp.ndarray,
        phi: jnp.ndarray,
        pre: Dict[str, jnp.ndarray],
        params,
        apar: Optional[jnp.ndarray] = None,
        bpar: Optional[jnp.ndarray] = None,
        df_is_g: bool = False,
        dproj: Optional[Tuple[jnp.ndarray, jnp.ndarray]] = None,
    ) -> jnp.ndarray:
        """Fused linear RHS kernel, all species in one launch.

        df is 5D (adiabatic) or 6D (kinetic). With apar, df_is_g selects whether
        df holds the mixed variable g (the kernel forms f = g + g2f*apar) or f.
        dproj = (m0, m1) enables the conservative parallel dissipation projection.
        Unsharded electrostatic calls without it run the vpar-marching linear_rhs_es kernel.
        """
        kinetic = df.ndim == 6
        if kinetic:
            nsp, nv, nmu, ns, nkx, nky = df.shape
        else:
            nsp = 1
            nv, nmu, ns, nkx, nky = df.shape

        def sp6(x):
            x = jnp.asarray(x)
            return x if kinetic else x[None]

        def table(key, shape, out_shape):
            return jnp.broadcast_to(sp6(pre[key]), shape).reshape(out_shape)

        if "s_upar_tab" not in pre:
            raise ValueError("CUDA linear_rhs needs the stencil class tables of linear_precompute")
        n_class = int(pre["s_upar_tab"].shape[-2])

        def class_table(key):
            # ([nsp,] nv, 1, ns, n_class, 9) -> (nsp, nv, ns, n_class, 9)
            c = sp6(pre[key])
            if c.shape[2] != 1:
                raise ValueError(f"CUDA linear_rhs expects mu-independent {key}, got {c.shape}")
            return jnp.broadcast_to(c, (nsp, nv, 1, ns, n_class, 9)).reshape(
                nsp, nv, ns, n_class, 9
            )

        v_mu_s = (nsp, nv, nmu, ns, 1, 1)
        mu_s = (nsp, 1, nmu, ns, 1, 1)
        bessel = table("bessel", (nsp, 1, nmu, ns, nkx, nky), (nsp, nmu, ns, nkx, nky))
        s_upar_tab = class_table("s_upar_tab")
        s_t7_tab = table("s_t7_tab", (nsp, nv, nmu, ns, n_class, 9), (nsp, nv, nmu, ns, n_class, 9))
        par_class = jnp.broadcast_to(pre["par_stencil_class"], (ns, nkx, nky)).astype(jnp.int32)
        utrap = table("utrap", mu_s, (nsp, nmu, ns))
        abs_vp = table("abs_dum2_vp", mu_s, (nsp, nmu, ns))
        drift_x = table("drift_x", v_mu_s, (nsp, nv, nmu, ns))
        drift_y = table("drift_y", v_mu_s, (nsp, nv, nmu, ns))
        fmaxwl = table("fmaxwl", v_mu_s, (nsp, nv, nmu, ns))
        dmaxwel = table("dmaxwel_fm_ek", (nsp, nv, nmu, ns, 1, nky), (nsp, nv, nmu, ns, nky))
        # keeps the ky axis when nky == 1
        hyper = jnp.broadcast_to(pre["hyper"], (1, 1, 1, nkx, nky)).reshape(nkx, nky)
        kx_vals = pre["kx_b"].reshape(-1)[:nkx]
        ky_vals = pre["ky_b"].reshape(-1)[:nky]
        packed_maps = self._pack_shift_maps().reshape(9, ns, nkx, nky, 2)

        # signz0/tmp0 are per-species buffer args (F64) in the kernel, not scalar attrs
        def per_species(key):
            return jnp.broadcast_to(jnp.asarray(pre[key], dtype=jnp.float64).reshape(-1), (nsp,))

        signz0 = per_species("signz0")
        tmp0 = per_species("tmp0")

        dummy_c = jnp.zeros((1,), dtype=jnp.complex128)
        dummy_r = jnp.zeros((1,), dtype=jnp.float64)

        has_apar = apar is not None and "apar_chi_factor" in pre
        if has_apar:
            if "apar_chi_vfac" not in pre:
                raise ValueError(
                    "CUDA EM linear_rhs needs pre['apar_chi_vfac'] (linear_precompute)"
                )
            vel = (nsp, nv, 1, 1, 1, 1)
            chi_vfac = table("apar_chi_vfac", vel, (nsp, nv))
            # g2f = 0 makes the in-kernel g -> f conversion the identity
            if df_is_g:
                g2f_vfac = table("g2f_vfac", vel, (nsp, nv))
            else:
                g2f_vfac = jnp.zeros((nsp, nv), dtype=jnp.float64)
            apar_buf = apar.astype(jnp.complex128)
        else:
            if df_is_g:
                raise ValueError("df_is_g requires apar")
            chi_vfac = g2f_vfac = dummy_r
            apar_buf = dummy_c

        has_bpar = bpar is not None and "bpar_chi_factor" in pre
        if has_bpar:
            bpar_chi = table(
                "bpar_chi_factor", (nsp, 1, nmu, ns, nkx, nky), (nsp, nmu, ns, nkx, nky)
            )
            bpar_buf = bpar.astype(jnp.complex128)
        else:
            bpar_chi, bpar_buf = dummy_r, dummy_c

        has_dpc = dproj is not None
        if has_dpc:
            full = (nsp, nv, nmu, ns, nkx, nky)
            s_disp_tab = class_table("s_disp_par_tab")
            dproj_m0, dproj_m1 = dproj
            dproj_e0 = table("dproj_e0", full, full)
            dproj_e1 = table("dproj_e1", full, full)
        else:
            s_disp_tab = dproj_e0 = dproj_e1 = dummy_r
            dproj_m0 = dproj_m1 = dummy_c

        d1 = stencils.VPAR_D1
        d4 = stencils.VPAR_D4
        attrs = dict(
            ns=np.int32(ns),
            nkx=np.int32(nkx),
            nky=np.int32(nky),
            n_class=np.int32(n_class),
            has_apar=np.int32(has_apar),
            has_bpar=np.int32(has_bpar),
            has_dpc=np.int32(has_dpc),
            c_d1_0=float(d1[0]),
            c_d1_1=float(d1[1]),
            c_d1_2=float(d1[2]),
            c_d1_3=float(d1[3]),
            c_d1_4=float(d1[4]),
            c_d4_0=float(d4[0]),
            c_d4_1=float(d4[1]),
            c_d4_2=float(d4[2]),
            c_d4_3=float(d4[3]),
            c_d4_4=float(d4[4]),
            dvp=float(pre["dvp"]),
            disp_vp=float(params.disp_vp),
            drive_scale=float(params.drive_scale),
        )
        vel = ("sp", "vp", "mu") if kinetic else ("vp", "mu")
        sp_v, sp_mu, sp_v_mu = ("sp", "vp"), ("sp", "mu"), ("sp", "vp", "mu")
        # kernel arguments in FFI order, with the mesh axes of their leading dims
        inputs = {
            "df": (df.astype(jnp.complex128), vel),
            "phi": (phi.astype(jnp.complex128), ()),
            "bessel": (bessel, sp_mu),
            "s_upar_tab": (s_upar_tab, sp_v),
            "s_t7_tab": (s_t7_tab, sp_v_mu),
            "par_class": (par_class, ()),
            "packed_maps": (packed_maps, ()),
            "utrap": (utrap, sp_mu),
            "abs_vp": (abs_vp, sp_mu),
            "drift_x": (drift_x, sp_v_mu),
            "drift_y": (drift_y, sp_v_mu),
            "dmaxwel": (dmaxwel, sp_v_mu),
            "fmaxwl": (fmaxwl, sp_v_mu),
            "hyper": (hyper, ()),
            "kx_vals": (kx_vals, ()),
            "ky_vals": (ky_vals, ()),
            "signz0": (signz0, ("sp",)),
            "tmp0": (tmp0, ("sp",)),
            "apar": (apar_buf, ()),
            "chi_vfac": (chi_vfac, sp_v),
            "g2f_vfac": (g2f_vfac, sp_v),
            "bpar": (bpar_buf, ()),
            "bpar_chi": (bpar_chi, sp_mu),
            "s_disp_tab": (s_disp_tab, sp_v),
            "dproj_m0": (dproj_m0, ("sp",)),
            "dproj_m1": (dproj_m1, ("sp",)),
            "dproj_e0": (dproj_e0, sp_v_mu),
            "dproj_e1": (dproj_e1, sp_v_mu),
        }
        names = tuple(inputs)
        args = tuple(x for x, _ in inputs.values())
        axes = tuple(ax for _, ax in inputs.values())
        n_vp = self.mesh.shape["vp"] if self.mesh is not None else 1
        v_axis = 1 if kinetic else 0
        _register_ffi()

        def kernel(*xs):
            halo = (dummy_c, dummy_r, dummy_r)
            if n_vp > 1:
                # vpar neighbours beyond the shard edges, for the in-kernel g -> f and vpar stencil
                halo = (sharding.halo_planes(xs[0], v_axis, "vp", n_vp), dummy_r, dummy_r)
                if has_apar:
                    fm, g2f = xs[names.index("fmaxwl")], xs[names.index("g2f_vfac")]
                    halo = (
                        halo[0],
                        sharding.halo_planes(fm, 1, "vp", n_vp),
                        sharding.halo_planes(g2f, 1, "vp", n_vp),
                    )
            d = xs[0]
            nsp_l, nv_l, nmu_l = d.shape[:3] if kinetic else (1,) + d.shape[:2]
            return ffi.ffi_call(
                "linear_rhs_fused_ffi",
                [jax.ShapeDtypeStruct(d.shape, jnp.complex128)],
                vmap_method="expand_dims",
            )(
                *xs,
                *halo,
                nsp=np.int32(nsp_l),
                nv=np.int32(nv_l),
                nmu=np.int32(nmu_l),
                has_halo=np.int32(n_vp > 1),
                **attrs,
            )[0]

        if self.mesh is None:
            return kernel(*args)
        return sharding.velocity_map(kernel, self.mesh, args, axes, PartitionSpec(*vel))

    def _ds_unsupported(self, df, pre, has_em, has_dpc) -> Optional[str]:
        """Why the double-single kernel cannot run this call, or None if it can."""
        if not _has_linear_ds:
            return "the CUDA library has no linear_rhs_ds kernel (rebuild it)"
        if "ds_bessel" not in pre:
            return "linear_precompute ran without linear_arith='ds'"
        if has_em:
            return "electromagnetic runs are not supported"
        if has_dpc:
            return "conservative parallel dissipation is not supported"
        if df.shape[-3] > 576:
            return f"needs ns <= 576 (ns={df.shape[-3]})"
        if self._points_per_device(df) >= 2**31:
            return "grid exceeds 32-bit indexing"
        return None

    def _use_ds(self, df, params, pre, has_em, has_dpc) -> bool:
        if params.linear_arith != "ds":
            return False
        reason = self._ds_unsupported(df, pre, has_em, has_dpc)
        if reason is not None:
            warn_once(log, f"linear_arith='ds' falls back to fp64: {reason}")
        return reason is None

    def _ds_call(self, df, phi, pre, with_collisions):
        """Positional table arguments (mesh axes in _ES_TABLE_AXES) and attributes of the ds kernels."""
        ns, nkx, nky = df.shape[-3:]
        n_class = int(pre["ds_s_t7_tab"].shape[-3])
        par_class = jnp.broadcast_to(pre["par_stencil_class"], (ns, nkx, nky)).astype(jnp.int32)
        args = (
            df.astype(jnp.complex128),
            phi.astype(jnp.complex128),
            pre["ds_bessel"],
            pre["ds_s_upar_tab"],
            pre["ds_s_t7_tab"],
            par_class,
            self._pack_shift_maps().reshape(9, ns, nkx, nky, 2),
            pre["ds_wvp"],
            pre["ds_drift_x"],
            pre["ds_drift_y"],
            pre["ds_drive_a"],
            pre["ds_drive_b"],
            pre["ds_hyper"],
            pre["ds_kx_vals"],
            pre["ds_ky_vals"],
            pre["ds_coll_stencil"] if with_collisions else jnp.zeros((1, 2), jnp.float32),
        )
        attrs = dict(
            ns=np.int32(ns),
            nkx=np.int32(nkx),
            nky=np.int32(nky),
            n_class=np.int32(n_class),
            has_coll=np.int32(with_collisions),
        )
        return args, attrs

    def _es_ok(self, df, pre, has_em, has_dpc) -> bool:
        """Whether the fused electrostatic kernel can run this call; warns once when it cannot."""
        ns = df.shape[-3]
        reason = None
        if not _has_linear_es:
            reason = "the CUDA library has no linear_rhs_es kernel (rebuild it)"
        elif has_em:
            reason = "electromagnetic runs are not supported"
        elif has_dpc:
            reason = "conservative parallel dissipation is not supported"
        elif ns > 576:
            reason = f"needs ns <= 576 (ns={ns})"
        elif self._points_per_device(df) >= 2**31:
            reason = "grid exceeds 32-bit indexing"
        if reason is not None:
            warn_once(log, f"fused_linear falls back to the default linear kernel: {reason}")
        return reason is None

    @staticmethod
    def _fuse_collisions(params, pre) -> bool:
        return collisions_on(params, pre) and not (
            params.coll_mom_conservation or params.coll_ene_conservation
        )

    def _es_call(self, df, phi, pre, params, with_collisions):
        """Positional table arguments (mesh axes in _ES_TABLE_AXES) and attributes of the es kernels."""
        kinetic = df.ndim == 6
        nsp = df.shape[0] if kinetic else 1
        nv, nmu, ns, nkx, nky = df.shape[-5:]

        def sp6(x):
            x = jnp.asarray(x, dtype=jnp.float64)
            return x if kinetic else x[None]

        def table(key, shape, out_shape):
            return jnp.broadcast_to(sp6(pre[key]), shape).reshape(out_shape)

        def per_species(key):
            return jnp.broadcast_to(jnp.asarray(pre[key], dtype=jnp.float64).reshape(-1), (nsp,))

        n_class = int(pre["s_upar_tab"].shape[-2])
        mu_s, v_mu_s = (nsp, 1, nmu, ns, 1, 1), (nsp, nv, nmu, ns, 1, 1)
        inv_dvp = 1.0 / float(pre["dvp"])
        utrap = table("utrap", mu_s, (nsp, nmu, ns, 1))
        abs_vp = table("abs_dum2_vp", mu_s, (nsp, nmu, ns, 1))
        wvp = utrap * inv_dvp * jnp.asarray(stencils.VPAR_D1) + float(
            params.disp_vp
        ) * abs_vp * inv_dvp * jnp.asarray(stencils.VPAR_D4)
        fmaxwl = table("fmaxwl", v_mu_s, (nsp, nv, nmu, ns))
        drive_b = (
            float(params.drive_scale) * per_species("signz0")[:, None, None, None] * fmaxwl
            * (1.0 / jnp.maximum(per_species("tmp0"), 1e-15))[:, None, None, None]
        )
        dmaxwel = table("dmaxwel_fm_ek", (nsp, nv, nmu, ns, 1, nky), (nsp, nv, nmu, ns, nky))
        coll = jnp.zeros((1,), jnp.float64)
        if with_collisions:
            coll = jnp.broadcast_to(sp6(pre["coll_stencil"]), (nsp, 9, nv, nmu, ns))
        args = (
            df.astype(jnp.complex128),
            phi.astype(jnp.complex128),
            table("bessel", (nsp, 1, nmu, ns, nkx, nky), (nsp, nmu, ns, nkx, nky)),
            jnp.broadcast_to(sp6(pre["s_upar_tab"]), (nsp, nv, 1, ns, n_class, 9)).reshape(
                nsp, nv, ns, n_class, 9
            ),
            table("s_t7_tab", (nsp, nv, nmu, ns, n_class, 9), (nsp, nv, nmu, ns, n_class, 9)),
            jnp.broadcast_to(pre["par_stencil_class"], (ns, nkx, nky)).astype(jnp.int32),
            self._pack_shift_maps().reshape(9, ns, nkx, nky, 2),
            wvp,
            table("drift_x", v_mu_s, (nsp, nv, nmu, ns)),
            table("drift_y", v_mu_s, (nsp, nv, nmu, ns)),
            float(params.drive_scale) * dmaxwel,
            drive_b,
            jnp.broadcast_to(pre["hyper"], (1, 1, 1, nkx, nky)).reshape(nkx, nky),
            jnp.asarray(pre["kx_b"]).reshape(-1)[:nkx],
            jnp.asarray(pre["ky_b"]).reshape(-1)[:nky],
            coll,
        )
        attrs = dict(
            ns=np.int32(ns),
            nkx=np.int32(nkx),
            nky=np.int32(nky),
            n_class=np.int32(n_class),
            has_coll=np.int32(with_collisions),
        )
        return args, attrs

    def _points_per_device(self, df) -> int:
        if self.mesh is None:
            return df.size
        return df.size // int(np.prod([self.mesh.shape[a] for a in _vel_axes(df)]))

    def _shard_halos(self, f, with_mu):
        """Inside ``velocity_map``: (vpar halo, mu halo) of a 6D block, None for an unsharded axis.

        Layouts as in kernels/shard_halo.cuh: the two planes past each vpar edge, and the plane past
        each mu edge over the vpar range extended by one plane per side (the stencil corners).
        """
        n_vp, n_mu = self.mesh.shape["vp"], self.mesh.shape["mu"]
        vp_halo = sharding.halo_planes(f, 1, "vp", n_vp) if n_vp > 1 else None
        if not with_mu or n_mu == 1:
            return vp_halo, None

        def mu_edges(x):
            return jnp.concatenate([x[:, :, :1], x[:, :, -1:]], axis=2)

        if vp_halo is None:
            lo = hi = jnp.zeros_like(mu_edges(f[:, :1]))
        else:
            lo, hi = mu_edges(vp_halo[:, 1:2]), mu_edges(vp_halo[:, 2:3])
        edges = jnp.concatenate([lo, mu_edges(f), hi], axis=1)
        return vp_halo, sharding.halo_planes(edges, 2, "mu", n_mu, width=1)

    def _velocity_call(self, name, args, axes, attrs, results, with_mu):
        """Call the velocity-stencil kernel ``name`` on df = args[0], per (sp, vp, mu) block when sharded.

        ``axes`` gives the mesh axes of each argument's leading dims. The kernel also takes the vpar
        and (with ``with_mu``) mu halos of df and the local nsp, nv, nmu. ``results`` flags each
        output as df-shaped (True) or a (1,) placeholder.
        """
        kinetic = args[0].ndim == 6
        none = jnp.zeros((1,), jnp.complex128)
        _register_ffi()

        def kernel(*xs):
            d = xs[0] if kinetic else xs[0][None]
            vp_halo, mu_halo = (None, None) if self.mesh is None else self._shard_halos(d, with_mu)
            outs = tuple(
                jax.ShapeDtypeStruct(xs[0].shape if r else (1,), jnp.complex128) for r in results
            )
            return tuple(
                ffi.ffi_call(name, outs, vmap_method="expand_dims")(
                    *xs,
                    none if vp_halo is None else vp_halo,
                    none if mu_halo is None else mu_halo,
                    nsp=np.int32(d.shape[0]),
                    nv=np.int32(d.shape[1]),
                    nmu=np.int32(d.shape[2]),
                    has_vp_halo=np.int32(vp_halo is not None),
                    has_mu_halo=np.int32(mu_halo is not None),
                    **attrs,
                )
            )

        if self.mesh is None:
            return kernel(*args)
        vel = PartitionSpec(*_vel_axes(args[0]))
        specs = tuple(vel if r else PartitionSpec() for r in results)
        return sharding.velocity_map(kernel, self.mesh, args, axes, specs)

    def _linear_rhs_es(self, df, phi, pre, params, with_collisions, ds=False):
        if ds:
            args, attrs = self._ds_call(df, phi, pre, with_collisions)
        else:
            args, attrs = self._es_call(df, phi, pre, params, with_collisions)
        name = "linear_rhs_ds_ffi" if ds else "linear_rhs_es_ffi"
        axes = (_vel_axes(df),) + _ES_TABLE_AXES
        return self._velocity_call(name, args, axes, attrs, (True,), with_collisions)[0]

    def _collision_cuda(self, df, params, pre):
        """Collision RHS from the collision_rhs kernel, conservation correction in JAX."""
        kinetic = df.ndim == 6
        nsp = df.shape[0] if kinetic else 1
        nv, nmu, ns, nkx, nky = df.shape[-5:]

        def apply(key):
            stencil = jnp.asarray(pre[key], dtype=jnp.float64)
            stencil = stencil if kinetic else stencil[None]
            (out,) = self._velocity_call(
                "collision_rhs_ffi",
                (df.astype(jnp.complex128), jnp.broadcast_to(stencil, (nsp, 9, nv, nmu, ns))),
                (_vel_axes(df), ("sp", None, "vp", "mu")),
                dict(ns=np.int32(ns), nxy=np.int32(nkx * nky)),
                (True,),
                True,
            )
            return out if kinetic else out[None]

        term = apply("coll_stencil")
        if (params.coll_mom_conservation or params.coll_ene_conservation) and (
            "coll_mom_factor" in pre
        ):
            # the correction is taken from the self-collision part, as in collision_term
            base = apply("coll_self_stencil") if "coll_self_stencil" in pre else term
            weights = [jnp.asarray(pre[k]) for k in CONSERVATION_KEYS]
            if kinetic:
                term = term + jax.vmap(conservation_correction)(base, *weights)
            else:
                term = term + conservation_correction(base[0], *weights)[None]
        return term if kinetic else term[0]

    def _collisions(self, f, params, pre):
        if params.fused_linear:
            if _has_collision_rhs:
                return self._collision_cuda(f, params, pre)
            warn_once(
                log,
                "fused_linear collisions run the JAX operator: the CUDA library has no "
                "collision_rhs kernel (rebuild it)",
            )
        return collision_term(f, params, pre, self.mesh)

    def supports_rk_fused(self, dg, params, pre) -> bool:
        """Whether this call can run the fused RK stage (``fused_linear``, electrostatic only).

        Args:
            dg: Distribution.
            params: Run parameters.
            pre: Precomputed coefficients.

        Returns:
            True when :meth:`rk_stage` applies; warns once when ``fused_linear`` falls back.
        """
        if "sbp" in pre or not params.fused_linear or params.nlapar or params.nlbpar:
            return False
        has_dpc = "s_disp_par_tab" in pre
        if params.linear_arith == "ds":
            return self._use_ds(dg, params, pre, False, has_dpc)
        return self._es_ok(dg, pre, False, has_dpc)

    def rk_stage(self, dg, phi, params, pre, prev, acc, c_acc, c_stage, want_stage):
        """One fused RK4 stage: ``(acc + c_acc k, prev + c_stage k)`` with k the RHS of ``dg``.

        Args:
            dg: Stage input.
            phi: Potential of ``dg``.
            params: Run parameters.
            pre: Precomputed coefficients.
            prev: Distribution at the start of the step.
            acc: Running RK4 sum.
            c_acc: Weight of k in the running sum.
            c_stage: Weight of k in the next stage input.
            want_stage: Also return the next stage input.

        Returns:
            ``(acc, stage)``; ``stage`` is None without ``want_stage``.
        """
        # Fused stages are electrostatic. Keep the unscaled plane output
        # separate even when conservation corrections run outside the stencil.
        extra = plane = None
        plane_scale = 0.0
        if params.non_linear:
            nl, plane_scale = self._bracket(dg, phi)
            if plane_scale:
                plane = nl
            else:
                extra = nl
        fuse = self._fuse_collisions(params, pre)
        if collisions_on(params, pre) and not fuse:
            coll = self._collisions(dg, params, pre)
            extra = coll if extra is None else extra + coll
        ds = params.linear_arith == "ds"
        if ds:
            args, attrs = self._ds_call(dg, phi, pre, fuse)
        else:
            args, attrs = self._es_call(dg, phi, pre, params, fuse)
        coef = jnp.stack([jnp.asarray(c_acc, jnp.float64), jnp.asarray(c_stage, jnp.float64)])
        vel = _vel_axes(dg)
        acc_out, stage_out = self._velocity_call(
            "linear_rhs_ds_rk_ffi" if ds else "linear_rhs_es_rk_ffi",
            args
            + (
                prev.astype(jnp.complex128),
                acc.astype(jnp.complex128),
                jnp.zeros((1,), jnp.complex128) if extra is None else extra.astype(jnp.complex128),
                jnp.zeros((1,), jnp.complex64) if plane is None else plane,
                coef,
            ),
            (vel,)
            + _ES_TABLE_AXES
            + (vel, vel, () if extra is None else vel, () if plane is None else vel, ()),
            dict(
                attrs,
                has_extra=np.int32(extra is not None),
                plane_scale=plane_scale,
                has_stage=np.int32(want_stage),
            ),
            (True, want_stage),
            fuse,
        )
        return acc_out, (stage_out if want_stage else None)

    def _field_moments(self, g, weights, g2f=None, apar=None):
        """Moments sum_{sp,v,mu} w * f per spatial point for each weight, f = g + g2f*apar if given."""
        ns, nkx, nky = g.shape[3:]
        n_w = len(weights)
        use_g2f = g2f is not None
        w = [jnp.broadcast_to(x, g.shape).astype(jnp.float64) for x in weights]
        args = (
            g.astype(jnp.complex128),
            w[0],
            w[1] if n_w > 1 else jnp.zeros((1,), dtype=jnp.float64),
            jnp.broadcast_to(g2f, g.shape).astype(jnp.float64)
            if use_g2f
            else jnp.zeros((1,), dtype=jnp.float64),
            apar.astype(jnp.complex128) if use_g2f else jnp.zeros((1,), dtype=jnp.complex128),
        )

        def moments(g_l, w0, w1, g2f_l, apar_l):
            n_rows, n_spatial = int(np.prod(g_l.shape[:3])), ns * nkx * nky
            n_chunks = max(1, min(n_rows, 2048 // -(-n_spatial // 128)))
            partial = ffi.ffi_call(
                "field_moments_ffi",
                jax.ShapeDtypeStruct((n_chunks, n_w, n_spatial), jnp.complex128),
                vmap_method="expand_dims",
            )(
                g_l,
                w0,
                w1,
                g2f_l,
                apar_l,
                n_rows=np.int32(n_rows),
                n_spatial=np.int32(n_spatial),
                n_chunks=np.int32(n_chunks),
                n_w=np.int32(n_w),
                use_g2f=np.int32(use_g2f),
            )
            m = jnp.sum(partial, axis=0)
            if self.mesh is not None:
                m = jax.lax.psum(m, axis_name=tuple(self.mesh.axis_names))
            return m

        if self.mesh is None:
            m = moments(*args)
        else:
            vel = ("sp", "vp", "mu")
            m = sharding.velocity_map(
                moments, self.mesh, args, (vel, vel, vel, vel, ()), PartitionSpec()
            )
        m = m.reshape(n_w, ns, nkx, nky)
        return [m[k] for k in range(n_w)]

    def compute_fields(self, dg, geometry, params, pre):
        """Fields ``(phi, apar, bpar)`` from the mixed variable g.

        Kinetic electromagnetic runs, and kinetic electrostatic runs with
        ``fused_linear``, take the velocity moments with the ``field_moments`` kernel;
        other runs use the JAX solve.

        Args:
            dg: Mixed variable g, 5D or 6D.
            geometry: Geometry dict.
            params: Run parameters.
            pre: Precomputed coefficients.

        Returns:
            ``(phi, apar, bpar)``; the EM fields are None when they are off.
        """
        em = params.nlapar or params.nlbpar
        if (
            pre.get("sbp", {}).get("origin") is not None
            or dg.ndim != 6
            or params.adiabatic_electrons
            or "phi_weight" not in pre
            or not (em or params.fused_linear)
        ):
            return super().compute_fields(dg, geometry, params, pre)
        _register_ffi()
        apar = None
        if params.nlapar:
            (apar_num,) = self._field_moments(dg, [pre["apar_weight"]])
            apar = apar_num / pre["apar_diag"]
        has_bpar = params.nlbpar and "bpar_weight" in pre
        weights = [pre["phi_weight"]] + ([pre["bpar_weight"]] if has_bpar else [])
        g2f = pre["g2f_factor"] if apar is not None else None
        moments = self._field_moments(dg, weights, g2f=g2f, apar=apar)
        phi = -moments[0] / pre["phi_diag"]
        bpar = -moments[1] / pre["phi_diag"] if has_bpar else None
        return phi, apar, bpar

    @staticmethod
    def _dproj_moments(df: jnp.ndarray, pre) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Velocity moments (m0, m1) of f for the conservative dissipation, (nsp, ns, nkx, nky)."""
        axes = (1, 2) if df.ndim == 6 else (0, 1)
        m0 = jnp.sum(pre["dproj_w0"] * df, axis=axes)
        m1 = jnp.sum(pre["dproj_w1"] * df, axis=axes)
        if df.ndim == 5:
            m0, m1 = m0[None], m1[None]
        return m0, m1

    def _linear_rhs(self, df, phi, params, pre, apar, bpar, df_is_g):
        if df.ndim not in (5, 6):
            raise ValueError(f"linear_rhs: expected df with ndim 5 or 6, got {df.ndim}")

        f_phys = None

        def physical_f():
            return g_to_f(df, apar, params, pre) if df_is_g else df

        if "sbp" in pre:
            f = physical_f()
            coll = self._collisions(f, params, pre) if collisions_on(params, pre) else None
            return sbp_linear_rhs(f, phi, apar, bpar, coll, params, pre)

        dproj = None
        if "s_disp_par_tab" in pre:
            f_phys = physical_f()
            dproj = self._dproj_moments(f_phys, pre)

        has_em = (apar is not None and "apar_chi_factor" in pre) or (
            bpar is not None and "bpar_chi_factor" in pre
        )
        coll_done = False
        if self._use_ds(df, params, pre, has_em, dproj is not None):
            coll_done = bool(params.fused_linear) and self._fuse_collisions(params, pre)
            rhs = self._linear_rhs_es(df, phi, pre, params, coll_done, ds=True)
        elif params.fused_linear and self._es_ok(df, pre, has_em, dproj is not None):
            coll_done = self._fuse_collisions(params, pre)
            rhs = self._linear_rhs_es(df, phi, pre, params, coll_done)
        else:
            rhs = self._linear_rhs_fused(
                df, phi, pre, params, apar=apar, bpar=bpar, df_is_g=df_is_g, dproj=dproj
            )
        if collisions_on(params, pre) and not coll_done:
            f_phys = physical_f() if f_phys is None else f_phys
            rhs = rhs + self._collisions(f_phys, params, pre)
        return rhs

    def linear_rhs(
        self,
        df: jnp.ndarray,
        phi: jnp.ndarray,
        geometry: Dict[str, jnp.ndarray],
        params,
        pre: Dict[str, jnp.ndarray],
        apar: Optional[jnp.ndarray] = None,
        bpar: Optional[jnp.ndarray] = None,
    ) -> jnp.ndarray:
        return self._linear_rhs(df, phi, params, pre, apar, bpar, df_is_g=False)

    def linear_rhs_from_g(
        self,
        dg: jnp.ndarray,
        phi: jnp.ndarray,
        geometry: Dict[str, jnp.ndarray],
        params,
        pre: Dict[str, jnp.ndarray],
        apar: Optional[jnp.ndarray] = None,
        bpar: Optional[jnp.ndarray] = None,
    ) -> jnp.ndarray:
        df_is_g = apar is not None and bool(params.nlapar) and "apar_chi_factor" in pre
        return self._linear_rhs(dg, phi, params, pre, apar, bpar, df_is_g=df_is_g)

    def nonlinear_term_iii(
        self,
        df: jnp.ndarray,
        phi: jnp.ndarray,
        geometry: Dict[str, jnp.ndarray],
        *,
        efun_sign: float = 1.0,
        fft_prefactor: complex = 1.0 + 0.0j,
        exclude_zero_mode: bool = True,
        bessel: Optional[jnp.ndarray] = None,
        chi_correction: Optional[jnp.ndarray] = None,
        apar: Optional[jnp.ndarray] = None,
        bpar: Optional[jnp.ndarray] = None,
    ) -> jnp.ndarray:
        """Nonlinear bracket via the selected CUDA FFT pipeline.

        The gyro-averaged potential has its natural (nsp*nmu*ns) batch size.
        The experimental plane kernel keeps both FFT axes on chip for
        centered 85 x 32 and 191 x 32 mixed-precision spectra.

        Electromagnetic chi = J0*phi + bpar_chi*bpar + vfac[sp, v]*J0*apar is
        separable in vpar: the potentials A = J0*phi + bpar_chi*bpar and
        B = J0*apar are transformed once per (sp, mu, s) and combined in real
        space. An explicit chi_correction falls back to one potential per df plane.

        Args:
            df: Distribution function, 5D (nv, nmu, ns, nkx, nky) or
                6D (nsp, nv, nmu, ns, nkx, nky)
            phi: Electrostatic potential (ns, nkx, nky)
            geometry: Geometry dict
            efun_sign: Sign factor for ExB bracket
            fft_prefactor: Prefactor for FFT
            exclude_zero_mode: Zero out (kx=0, ky=0) mode
            bessel: Optional Bessel function array
            chi_correction: Optional explicit EM correction (same shape as df)
            apar: A_par (ns, nkx, nky), or None
            bpar: B_par (ns, nkx, nky), or None

        Returns:
            Nonlinear RHS term III
        """
        out, plane_scale = self._bracket(
            df,
            phi,
            efun_sign=efun_sign,
            fft_prefactor=fft_prefactor,
            exclude_zero_mode=exclude_zero_mode,
            bessel=bessel,
            chi_correction=chi_correction,
            apar=apar,
            bpar=bpar,
        )
        if plane_scale:
            # XLA can fuse this conversion and scale with the JAX RHS addition.
            scale = fft_prefactor * jnp.float64(plane_scale) * efun_sign
            return scale * out.astype(jnp.complex128)
        return out

    def _bracket(
        self,
        df,
        phi,
        *,
        efun_sign=1.0,
        fft_prefactor=1.0 + 0.0j,
        exclude_zero_mode=True,
        bessel=None,
        chi_correction=None,
        apar=None,
        bpar=None,
    ) -> tuple[jax.Array, float]:
        """Return the raw complex64 plane and its FFT size, or a scaled complex128 term and zero."""
        pre = self.pre
        mrad, mphi = pre["nl_mrad"], pre["nl_mphi"]

        if df.ndim == 5:
            nsp = 1
            nv, nmu, ns, nkx, nky = df.shape
        elif df.ndim == 6:
            nsp, nv, nmu, ns, nkx, nky = df.shape
        else:
            raise ValueError(f"nonlinear_term_iii: expected df with ndim 5 or 6, got {df.ndim}")
        if chi_correction is not None and (apar is not None or bpar is not None):
            raise ValueError("pass either chi_correction or apar/bpar, not both")

        kx_vec = pre["nl_kx2d"][:, 0]
        ky_vec = pre["nl_ky2d"][0, :]
        dum_s = pre["nl_dum_s"]

        _register_ffi()
        ixzero_static = _cuda_zero_mode_index(pre, "ixzero", nkx)
        iyzero_static = _cuda_zero_mode_index(pre, "iyzero", nky)

        def to6(x):
            x = jnp.asarray(x)
            while x.ndim < 6:
                x = x[None]
            return x

        # gyro-averaged potential per (sp, [v,] mu, s); v axis only when bessel carries it
        bes = to6(pre["bessel"] if bessel is None else bessel)
        pot = bes * phi
        if bpar is not None and "bpar_chi_factor" in pre:
            pot = pot + to6(pre["bpar_chi_factor"]) * bpar
        vfac = jnp.zeros((1,), dtype=jnp.float64)
        em = 0
        if chi_correction is not None:
            pot = pot + to6(chi_correction)
        elif apar is not None and "apar_chi_factor" in pre:
            if pot.shape[1] == 1 and "apar_chi_vfac" in pre:
                pot = jnp.broadcast_to(pot, (nsp, 1, nmu, ns, nkx, nky))
                pot_apar = jnp.broadcast_to(bes * apar, pot.shape)
                vfac = jnp.broadcast_to(to6(pre["apar_chi_vfac"]), (nsp, nv, 1, 1, 1, 1)).reshape(
                    -1
                )
                em = 1
            else:
                why = "bessel has a vpar axis" if pot.shape[1] != 1 else "pre has no apar_chi_vfac"
                warn_once(log, f"EM bracket transforms chi per vpar plane (slow): {why}")
                pot = pot + to6(pre["apar_chi_factor"]) * apar
        n_pot_v = pot.shape[1]
        pot = jnp.broadcast_to(pot, (nsp, n_pot_v, nmu, ns, nkx, nky))
        if em:
            vfac = vfac.reshape(nsp, nv)
        else:
            pot_apar = jnp.zeros((1,), dtype=jnp.complex128)

        jind, nl_scale = pre["nl_jind"], pre["nl_fft_scale"]
        fp64, ixzero = not self.mixed_precision, int(pre["ixzero"])
        b_df, b_inner = nsp * nv * nmu * ns, n_pot_v * nmu * ns
        vel = ("sp", "vp", "mu") if df.ndim == 6 else ("vp", "mu")
        n_dev = 1 if self.mesh is None else math.prod(self.mesh.shape[a] for a in vel)
        plane = os.environ.get("GYARADAX_BRACKET") == "plane"
        m_row = None if plane else _bracket_v6_row_size(fp64, mphi, nky, b_df // n_dev, nsp, b_inner)
        v6 = m_row is not None
        if plane:
            if (
                fp64 or em or nkx not in (85, 191) or (nky, ixzero, mphi) != (32, nkx // 2, 96)
            ):
                raise ValueError(
                    "GYARADAX_BRACKET=plane requires mixed precision, a single potential, "
                    "and 85 x 32 or 191 x 32 centered modes"
                )
            mrad = plane_mrad(nkx)
            if not mrad:
                raise RuntimeError(
                    f"GYARADAX_BRACKET=plane for {nkx} x {nky} requires a CUDA build for "
                    f"this GPU and {163 if nkx == 191 else 81.75} KiB of shared memory per block"
                )
            if os.environ.get("GYARADAX_BRACKET_MRAD", "auto") not in ("auto", str(mrad)):
                raise ValueError(f"GYARADAX_BRACKET=plane requires GYARADAX_BRACKET_MRAD=auto or {mrad}")
            kernel_name = "bracket_plane_ffi"
        elif v6:
            kernel_name = "cufft_bracket_v6_fp64_ffi" if fp64 else "cufft_bracket_v6_fp32_ffi"
            b_pot = nsp * b_inner * (1 + em)
            strides = ((b_df + b_pot) * (2 * nky - 1), b_df * nky)
            m = _bracket_mrad(mrad, nkx, ixzero, strides, fp64)
            if (m, m_row) != (mrad, mphi):
                mrad, mphi = m, m_row
                jind = build_jind(nkx, mrad, ixzero)
                nl_scale = jnp.asarray(float(mrad * mphi), dtype=jnp.float64)
        else:
            kernel_name = (
                "cufft_graph_bracket_fp64_ffi" if fp64 else "cufft_graph_bracket_true_fp32_ffi"
            )
        if not plane:
            inverse_jind = jnp.full((mrad,), -1, dtype=jnp.int32)
            inverse_jind = inverse_jind.at[jind].set(jnp.arange(jind.shape[0], dtype=jnp.int32))
            static = (kx_vec, ky_vec, jnp.asarray(jind, dtype=jnp.int32), inverse_jind, dum_s)

        fold = False
        attrs = {}
        if v6:
            # only static scales can be passed as ffi attributes
            scale = 1.0 + 0.0j
            if not fp64 and np.isscalar(fft_prefactor) and np.isscalar(efun_sign):
                scale = complex(fft_prefactor) * (mrad * mphi) * complex(efun_sign)
                # the product of an fp32 value and a 29-bit integer is exact in fp64
                fold = scale.imag == 0.0 and scale.real.is_integer() and abs(scale.real) < 2**29
            attrs = dict(
                fold=np.int32(fold),
                out_scale_re=scale.real,
                out_scale_im=scale.imag,
                fused=np.int32(self.fused_bracket),
            )

        def bracket(d, a_pot, b_pot, vf):
            nsp_l, nv_l, nmu_l = d.shape[:3] if d.ndim == 6 else (1,) + d.shape[:2]
            n_pot_v_l = a_pot.shape[1]
            a_pot = a_pot.reshape(-1, nkx, nky)
            spec = jax.ShapeDtypeStruct(
                (nsp_l * nv_l * nmu_l * ns, nkx, nky), jnp.complex64 if plane else jnp.complex128
            )
            packed = d.reshape(-1, nkx, nky).astype(jnp.complex128)
            common = dict(
                b_inner=np.int32(n_pot_v_l * nmu_l * ns),
                ixzero=ixzero_static if exclude_zero_mode else np.int32(-1),
                iyzero=iyzero_static,
                **attrs,
            )
            if plane:
                # XLA owns the per-call gradient buffer, including under graph capture.
                out, _ = ffi.ffi_call(
                    kernel_name,
                    (spec, jax.ShapeDtypeStruct((a_pot.shape[0], mrad, mphi), jnp.complex64)),
                    vmap_method="sequential",
                )(
                    packed, a_pot.astype(jnp.complex128), kx_vec, ky_vec, dum_s.reshape(-1), **common
                )
                return out.reshape(d.shape)
            if em:
                # [A; B] stacked along the species axis
                a_pot = jnp.concatenate([a_pot, b_pot.reshape(-1, nkx, nky)], axis=0)
            out = ffi.ffi_call(
                kernel_name,
                spec,
                vmap_method="sequential",
            )(
                packed,
                a_pot.astype(jnp.complex128),
                *static,
                vf.reshape(-1),
                batch=np.int32(nsp_l * nv_l * nmu_l),
                mrad=np.int32(mrad),
                mphi=np.int32(mphi),
                nkx=np.int32(nkx),
                nky=np.int32(nky),
                nspec=np.int32(ns),
                nsp=np.int32(nsp_l),
                nv=np.int32(nv_l),
                em=np.int32(em),
                **common,
            )
            return out.reshape(d.shape)

        args = (df, pot, pot_apar, vfac)
        if self.mesh is None:
            out = bracket(*args)
        else:
            pot_ax = ("sp", "vp", "mu")
            out = sharding.velocity_map(
                bracket, self.mesh, args, (vel, pot_ax, pot_ax, ("sp", "vp")), PartitionSpec(*vel)
            )
        if plane:
            return out, float(mrad * mphi)
        if not fold:
            out = fft_prefactor * nl_scale * efun_sign * out
        return out, 0.0
