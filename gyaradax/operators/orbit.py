"""Weighted orbit-work correction for centered, cyclic linear benchmarks."""

import jax
import jax.numpy as jnp

from gyaradax.operators.stencils import VPAR_D1


def orbit_symmetric_part(pre, metric, response, potential_from_h, phase):
    """Build (T + M^-1 T* M)/2 on h = f + response * phi.

    The trailing axes are (v_parallel, mu, s, kx, ky), optionally preceded
    by species. The cyclic spatial phase must have unit modulus. Velocity
    ghost cells are zero. The field inverse is part of the differentiated map.
    """
    def derivative(x, axis, spacing, wrap):
        lines = jnp.moveaxis(x, axis, 0)
        if wrap is None:
            extended = jnp.pad(lines, [(2, 2)] + [(0, 0)] * (lines.ndim - 1))
        else:
            extended = jnp.concatenate((lines[-2:] / wrap, lines, lines[:2] * wrap))
        diff = sum(c * extended[i:i + len(lines)] for i, c in enumerate(VPAR_D1) if c)
        return jnp.moveaxis(diff, 0, axis) / spacing

    def transport(h):
        phi = potential_from_h(h)
        f = h - response * phi
        return (pre["upar"] * derivative(f, -3, pre["sgr_dist"], phase)
                + pre["term7_fac"] * derivative(pre["bessel"] * phi, -3, pre["sgr_dist"], phase)
                + pre["utrap"] * derivative(f, -5, pre["dvp"], None))

    def symmetric(h):
        # linear_transpose is the ordinary transpose even for complex inputs.
        transpose = jax.linear_transpose(transport, h)
        adjoint = jnp.conj(transpose(jnp.conj(metric * h))[0]) / metric
        return (transport(h) + adjoint) / 2

    return symmetric
