"""Cartesian coefficients for the periodic E1 slab, with z = 2 pi s."""

import jax.numpy as jnp

from gyaradax.geometry.geom import _compute_geometry_impl


class E1Slab:
    """Supply constant primitive fields to the archived geometry assembler."""

    name = "e1-slab"
    compute = staticmethod(_compute_geometry_impl)

    def continuous_geometry(self, *, sgrid, **kwargs):
        ones = jnp.ones_like(sgrid)
        zeros = jnp.zeros_like(sgrid)
        inv_length = 1 / (2 * jnp.pi)
        # Coordinates (x, y, s). The first two are orthonormal, and
        # b dot grad s = 1/(2 pi), giving k_parallel = 1 for m = 1.
        metric = jnp.diag(jnp.array([1., 1., inv_length**2]))
        return dict(
            metric=jnp.broadcast_to(metric, (len(sgrid), 3, 3)),
            bn=ones, bups=inv_length, ffun=ones * inv_length,
            gfun=zeros, dBdpsi=zeros, dBds=zeros, dzetadeps=zeros,
            R=ones, dRdpsi=zeros, dRds=zeros, dZdpsi=zeros, dZds=zeros,
            bt_frac=ones, dpfdpsi=inv_length,
        )
