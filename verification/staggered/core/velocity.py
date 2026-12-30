"""Signed velocity parity and magnetic moment quadrature."""

import jax.numpy as jnp
import numpy as np


def midpoint_weights(mu):
    """Return the cell weights of a uniform perpendicular speed grid."""
    r = np.sqrt(2 * np.asarray(mu))
    if len(r) < 2 or not np.allclose(r, (2 * np.arange(len(r)) + 1) * r[0], rtol=1e-12, atol=0):
        raise ValueError("Expected uniform midpoints in perpendicular speed")
    return 4 * np.pi * r * r[0]


def corrected_weights(mu):
    """Cancel the second and fourth order midpoint errors at the axis with two cell weights."""
    w = midpoint_weights(mu)
    w[:2] *= 863 / 960, 2897 / 2880
    return w


def quadrature(g):
    """Replace midpoint weights by the corrected rule. A single magnetic moment has no rule."""
    if len(g["mugr"]) == 1:
        return g
    if not np.allclose(g["intmu"], midpoint_weights(g["mugr"]), rtol=1e-12, atol=0):
        raise ValueError("Expected midpoint magnetic moment weights")
    return dict(g, intmu=jnp.asarray(corrected_weights(g["mugr"])))


def split(x):
    """Return the even and odd parts of a signed velocity array at the nonnegative nodes."""
    start = x.shape[-5] // 2
    mirror = jnp.flip(x, axis=-5)
    return tuple(y[..., start:, :, :, :, :] / 2 for y in (x + mirror, x - mirror))


def unfold(x, sign, nv):
    """Return all signed velocities of one parity from its nonnegative nodes."""
    return jnp.concatenate((sign * jnp.flip(x, axis=-5)[..., : nv // 2, :, :, :, :], x), axis=-5)
