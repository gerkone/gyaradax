"""Native parallel and velocity stencils, including velocity halo exchange."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec

import gyaradax.operators.stencils as stencils
import gyaradax.sharding as sharding
from gyaradax.core.state import GKPre


def _is_exact_zero(c) -> bool:
    try:
        return bool(np.all(np.asarray(c) == 0.0))
    except jax.errors.TracerArrayConversionError:
        return False


def _mul_real(coeff: jnp.ndarray, z: jnp.ndarray) -> jnp.ndarray:
    if not jnp.iscomplexobj(z):
        return coeff * z
    return jax.lax.complex(coeff * z.real, coeff * z.imag)


class StencilTable:
    """Per-class stencil table (..., s, class, 9) indexed like a (9, ..., s, kx, ky) array."""

    def __init__(self, tab: jnp.ndarray, par_class: jnp.ndarray):
        self.tab = tab
        self.par_class = par_class

    def __getitem__(self, i: int) -> jnp.ndarray:
        s_idx = jnp.arange(self.par_class.shape[0], dtype=jnp.int32)[:, None, None]
        return self.tab[..., s_idx, self.par_class, i]


class LinearStencils:
    pre: GKPre
    mesh: jax.sharding.Mesh | None

    def _apply_vpar(self, field: jnp.ndarray, coeffs) -> jnp.ndarray:
        """Apply 5-point vpar stencil (shifts -2..+2) with zero boundary."""
        nv = field.shape[0]
        out = jnp.zeros_like(field)
        for c, s in zip(coeffs, (-2, -1, 0, 1, 2)):
            if _is_exact_zero(c):
                continue
            idx = jnp.clip(jnp.arange(nv, dtype=jnp.int32) + s, 0, nv - 1)
            valid = jnp.logical_and(jnp.arange(nv) + s >= 0, jnp.arange(nv) + s < nv)
            shifted = jnp.take(field, idx, axis=0)
            masked = jnp.where(valid[:, None, None, None, None], shifted, 0.0)
            out = out + _mul_real(c, masked)
        return out

    def _apply_vpar_dual(
        self, field: jnp.ndarray, coeffs_d1, coeffs_d4
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Apply d1 and d4 vpar stencils."""
        nv = field.shape[0]
        out_d1 = jnp.zeros_like(field)
        out_d4 = jnp.zeros_like(field)
        for c1, c4, s in zip(coeffs_d1, coeffs_d4, (-2, -1, 0, 1, 2)):
            z1, z4 = _is_exact_zero(c1), _is_exact_zero(c4)
            if z1 and z4:
                continue
            idx = jnp.clip(jnp.arange(nv, dtype=jnp.int32) + s, 0, nv - 1)
            valid = jnp.logical_and(jnp.arange(nv) + s >= 0, jnp.arange(nv) + s < nv)
            shifted = jnp.where(valid[:, None, None, None, None], jnp.take(field, idx, axis=0), 0.0)
            if not z1:
                out_d1 = out_d1 + _mul_real(c1, shifted)
            if not z4:
                out_d4 = out_d4 + _mul_real(c4, shifted)
        return out_d1, out_d4

    def _vpar_dual_sharded(self, df: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        """d1 and d4 vpar stencils of a vpar-sharded df, with the neighbours' planes as halo.

        Same arithmetic as _apply_vpar_dual; df is 5D or 6D.
        """
        vel = ("sp", "vp", "mu") if df.ndim == 6 else ("vp", "mu")
        v_axis = 1 if df.ndim == 6 else 0
        assert self.mesh is not None
        n_vp = self.mesh.shape["vp"]

        def local(f):
            ext = sharding.halo(f, v_axis, "vp", n_vp)
            n = f.shape[v_axis]
            out_d1 = jnp.zeros_like(f)
            out_d4 = jnp.zeros_like(f)
            for k, (c1, c4) in enumerate(zip(stencils.VPAR_D1, stencils.VPAR_D4)):
                shifted = jax.lax.slice_in_dim(ext, k, k + n, axis=v_axis)
                out_d1 = out_d1 + c1 * shifted
                out_d4 = out_d4 + c4 * shifted
            return out_d1, out_d4

        spec = PartitionSpec(*vel)
        return sharding.velocity_map(local, self.mesh, (df,), (vel,), (spec, spec))

    def _apply_parallel(
        self, field: jnp.ndarray, coeffs: jnp.ndarray | StencilTable
    ) -> jnp.ndarray:
        """Apply 9-point parallel stencil using precomputed shift maps."""
        out = jnp.zeros_like(field)
        nky = field.shape[-1]
        ky_idx = jnp.reshape(jnp.arange(nky, dtype=jnp.int32), (1, 1, -1))
        assert self.pre.native is not None
        for i in stencils.PARALLEL_TAPS:
            s_map = self.pre.native.s_shift[i]
            kx_map = self.pre.native.kx_shift[i]
            valid = self.pre.native.valid_shift[i]
            valid_mask = valid[None, None, :, :, :]
            shifted = jnp.where(valid_mask, field[:, :, s_map, kx_map, ky_idx], 0.0)
            out = out + _mul_real(coeffs[i], shifted)
        return out

    def _apply_parallel_dual(
        self,
        field1: jnp.ndarray,
        field2: jnp.ndarray,
        coeffs1: jnp.ndarray | StencilTable,
        coeffs2: jnp.ndarray | StencilTable,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Apply 9-point parallel stencils to two fields."""
        out1 = jnp.zeros_like(field1)
        out2 = jnp.zeros_like(field2)
        nky = field1.shape[-1]
        ky_idx = jnp.reshape(jnp.arange(nky, dtype=jnp.int32), (1, 1, -1))
        assert self.pre.native is not None
        for i in stencils.PARALLEL_TAPS:
            s_map = self.pre.native.s_shift[i]
            kx_map = self.pre.native.kx_shift[i]
            valid = self.pre.native.valid_shift[i]
            valid_mask = valid[None, None, :, :, :]
            shifted1 = jnp.where(valid_mask, field1[:, :, s_map, kx_map, ky_idx], 0.0)
            shifted2 = jnp.where(valid_mask, field2[:, :, s_map, kx_map, ky_idx], 0.0)
            out1 = out1 + _mul_real(coeffs1[i], shifted1)
            out2 = out2 + _mul_real(coeffs2[i], shifted2)
        return out1, out2
