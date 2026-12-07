"""Real, fixed-order Bessel gyroaverages for the field equations."""

from functools import partial
from math import factorial, pi, sqrt

import jax
import jax.numpy as jnp


# J0(c) and J1(c), rounded from 256 bits, at the centres c = 4, 8, ..., 24
_CENTRE_VALUES = (
    (-0.39714980986384735, -0.06604332802354913),
    (0.1716508071375539, 0.23463634685391463),
    (0.047689310796833535, -0.2234471044906276),
    (-0.1748990739836292, 0.09039717566130419),
    (0.16702466434058316, 0.06683312417585005),
    (-0.056230274166859266, -0.15403806518312121),
)


def _local_series(order, centre, j0_c, j1_c):
    if order == 0:
        value, slope = j0_c, -j1_c
    else:
        value = 2 * j1_c / centre
        slope = (2 / centre) * (j0_c - value)

    # expand x F'' + (2n+1) F' + x F = 0 about the centre
    coefficients = [value, slope]
    previous = 0.0
    for k in range(25):
        a, b = coefficients[-2:]
        numerator = (k + 1) * (k + 2 * order + 1) * b + centre * a + previous
        coefficients.append(-numerator / (centre * (k + 1) * (k + 2)))
        previous = a
    return coefficients


def _hankel_series(order):
    # DLMF 10.17.1 and 10.17.3, scaled for evaluation in powers of 26 / |x|
    coefficients = [1.0]
    for k in range(1, 23):
        ratio = (4 * order**2 - (2 * k - 1)**2) / (8 * k * 26)
        coefficients.append(coefficients[-1] * ratio)
    signed = [(-1)**(k // 2) * a for k, a in enumerate(coefficients)]
    return signed[::2], signed[1::2]


_LOCAL = tuple(
    [_local_series(n, 4 * i, *values) for i, values in enumerate(_CENTRE_VALUES, start=1)]
    for n in (0, 1)
)
_HANKEL = tuple(_hankel_series(n) for n in (0, 1))


def _poly(coefficients, x):
    return jnp.polyval(jnp.asarray(coefficients, dtype=x.dtype)[::-1], x, unroll=True)


@partial(jax.jit, static_argnums=(0,))
def _gyroaverage(order, x):
    x = jnp.asarray(x, dtype=jnp.result_type(x, 1.0))
    r = jnp.abs(x.astype(jnp.promote_types(x.dtype, jnp.float32)))

    small = r < 2
    z = (jnp.where(small, r, 0.0) * 0.5)**2
    origin = _poly([(-1)**k / (factorial(k) * factorial(k + order)) for k in range(13)], z)

    middle = (r >= 2) & (r < 26)
    local_r = jnp.where(middle, r, 4.0)
    index = ((local_r - 2) * 0.25).astype(jnp.int32)
    centre = 4 * (index + 1)
    coefficients = jnp.asarray(_LOCAL[order], dtype=r.dtype)[index]
    local = _poly(jnp.moveaxis(coefficients, -1, 0), local_r - centre)

    large_r = jnp.where(small | middle, 26.0, r)
    t = 26 / large_r
    p, q = _HANKEL[order]
    cs, sn = jnp.cos(large_r), jnp.sin(large_r)
    # apply the fixed phase rotation after trigonometric argument reduction
    c, s = (cs + sn, sn - cs) if order == 0 else (sn - cs, -cs - sn)
    wave = c * _poly(p, t * t) - s * t * _poly(q, t * t)
    tail = (wave / sqrt(pi)) / jnp.sqrt(large_r)
    if order == 1:
        tail *= 2 / large_r
    return jnp.where(small, origin, jnp.where(middle, local, tail)).astype(x.dtype)


def j0(x):
    """Ordinary Bessel J0 for the electrostatic and parallel-current gyroaverages."""
    return _gyroaverage(0, x)


def j1_hat(x):
    """Return 2 J1(x)/x, including the limit of one at the origin."""
    return _gyroaverage(1, x)
