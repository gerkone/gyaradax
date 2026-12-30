"""Matrix-free Arnoldi and ky-block restriction shared by both spectral solvers."""

from collections.abc import Callable
from dataclasses import replace

import jax
import jax.numpy as jnp

from gyaradax.operators.precompute import _linear_coefficients
from gyaradax.operators.sbp_parallel import slice_sbp_ky

# every ky-dependent geometry array carries ky as its trailing axis
_KY_GEOM_KEYS = (
    "ixminus",
    "ixplus",
    "krho",
    "kx_shift",
    "mode_label",
    "parseval",
    "pos_par_grid_class",
    "s_shift",
    "valid_shift",
)


def slice_ky_geometry(geometry: dict[str, jnp.ndarray], iky: int) -> dict[str, jnp.ndarray]:
    """Geometry restricted to a single ky.

    The linear operator is exactly block-diagonal over ky, so one block is an
    independent problem of size n/nky. Restricting beats masking the full grid:
    the work drops by nky and the masked-out directions no longer sit in the
    Krylov space as an artificial kernel.
    """
    nky = geometry["krho"].shape[0]
    if isinstance(iky, int) and not (0 <= iky < nky):
        raise ValueError(f"ky_select={iky} out of range [0, {nky})")
    out = dict(geometry)
    for key in _KY_GEOM_KEYS:
        if key in geometry:
            if geometry[key].shape[-1] != nky:
                raise ValueError(f"{key} must have a trailing ky axis of size {nky}")
            out[key] = jax.lax.dynamic_slice_in_dim(geometry[key], iky, 1, axis=-1)
    out["iyzero"] = 0
    return out


def slice_ky_stage(geometry, params, pre, iky):
    """Restrict the linear stage to one ky, retaining the prepared SBP operator."""
    block = slice_ky_geometry(geometry, iky)
    # keep grid topology concrete under the CFL map
    block.update(ixzero=pre.grid.ixzero, dvp=pre.grid.dvp, sgr_dist=pre.grid.sgr_dist)
    coeff = _linear_coefficients(block, params)
    if pre.sbp is not None:
        coeff = replace(coeff, sbp=slice_sbp_ky(pre.sbp, iky))
    return block, coeff


def arnoldi_factory(matvec_flat: Callable, m: int, dtype, start: int = 0):
    """Jitted Arnoldi filling columns `start`..m-1, two-pass Gram-Schmidt.

    With ``start > 0`` the first `start` basis vectors and the leading block
    of H are taken as given, which is what a thick restart needs.
    """

    @jax.jit
    def arnoldi(V, H):
        def step(j, state):
            V, H = state
            w = matvec_flat(V[j]).astype(dtype)
            keep = jnp.arange(m + 1) <= j
            c1 = jnp.where(keep, V.conj() @ w, 0)
            w = w - c1 @ V
            c2 = jnp.where(keep, V.conj() @ w, 0)
            w = w - c2 @ V
            nw = jnp.linalg.norm(w)
            col = jnp.where(keep, c1 + c2, 0).at[j + 1].set(nw)
            safe = jnp.where(nw > 1e-30, nw, 1.0)
            return V.at[j + 1].set(w / safe), H.at[:, j].set(col)

        return jax.lax.fori_loop(start, m, step, (V, H))

    return arnoldi


def restart_basis(V, H, vectors):
    """Continue Arnoldi on the selected Ritz subspace and its residual vector."""
    m, k = vectors.shape
    Q, _ = jnp.linalg.qr(vectors)
    T = Q.conj().T @ H[:m] @ Q
    V_new = jnp.zeros_like(V).at[:k].set(Q.T @ V[:m]).at[k].set(V[m])
    H_new = jnp.zeros_like(H).at[:k, :k].set(T)
    return V_new, H_new.at[k, :k].set(H[m, m - 1] * Q[-1])
