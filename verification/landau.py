"""Production slab for the analytic C4 and C5 exchange rates."""

import jax.numpy as jnp
import numpy as np
from scipy.linalg import block_diag

from gyaradax.core.params import GKParams
from gyaradax.geometry.grids import _build_velocity_grids
from gyaradax.operators.sbp_landau import landau_blocks
from verification import landau_reference as ref


def params(me):
    mass = jnp.array([1.0, me])
    return GKParams(
        backend="jax",
        parallel_closure="sbp_4_2_linked",
        sbp_origin="constrained",
        sbp_damping="upwind",
        disp_par=0.0,
        disp_vp=0.0,
        disp_x=0.0,
        disp_y=0.0,
        mixed_precision=False,
        disable_per_ky_norm=True,
        adiabatic_electrons=False,
        mas=mass,
        vthrat=1 / jnp.sqrt(mass),
        signz=jnp.array([1.0, -1.0]),
        de=jnp.ones(2),
        tmp=jnp.ones(2),
        rln=jnp.zeros(2),
        rlt=jnp.zeros(2),
        collisions=True,
        coll_freq_override=True,
        coll_freq=1.0,
    )


def velocity(grid):
    v, mu, dv, dm = map(np.asarray, _build_velocity_grids(*grid))
    z, r = np.broadcast_arrays(v[:, None], np.sqrt(2 * mu))
    w = dv[:, None] * dm * np.exp(-z * z - r * r) / np.pi**1.5
    return z, r, w


def slab_matrix(grid, p):
    """Expand the production parity blocks for dense slab eigenanalysis."""
    z, r, w = velocity(grid)
    (blocks,) = landau_blocks(
        z[:, 0],
        r[0] ** 2 / 2,
        np.ones(1),
        w[..., None],
        np.ones_like(w[..., None]),
        np.ones(1),
        p,
    )
    even, odd = blocks
    nv, nr = w.shape
    if nv % 2:
        raise ValueError("The slab eigenanalysis requires an even parallel velocity grid")
    index = np.arange(2 * nv * nr).reshape(2, nv, nr)
    lo = index[:, : nv // 2].ravel()
    hi = index[:, : nv // 2 - 1 : -1].ravel()
    k = np.empty((index.size, index.size))
    k[np.ix_(lo, lo)] = k[np.ix_(hi, hi)] = (even + odd) / 2
    k[np.ix_(lo, hi)] = k[np.ix_(hi, lo)] = (even - odd) / 2
    return k


def sample_basis(order, grid):
    z, r, w = velocity(grid)
    b = ref.basis(order, z.ravel(), r.ravel()) * np.sqrt(w.ravel())[:, None]
    return block_diag(b, b)
