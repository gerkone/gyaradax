"""Filtered Gaussian probes for the classical RK4 modal stability cap."""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize_scalar

from gyaradax.solver.krylov import arnoldi_factory

PILOT_APPLICATIONS = 32
PROBE_POWERS = 256
_RK4 = np.array([1.0, 1.0, 0.5, 1 / 6, 1 / 24])
_INWARD = 2e-6


def _rk4(z):
    return 1 + z * (1 + z * (0.5 + z * (1 / 6 + z / 24)))


def _ray_radius(direction, xp, loop):
    """Return the lower endpoint of the first RK4 exit on left-half-plane rays."""

    def bisect(_, bracket):
        lo, hi = bracket
        mid = (lo + hi) / 2
        inside = xp.abs(_rk4(mid * direction)) <= 1
        return xp.where(inside, mid, lo), xp.where(inside, hi, mid)

    shape = direction.shape
    return loop(0, 40, bisect, (xp.full(shape, 2.5), xp.full(shape, 3.1)))[0]


def _numpy_loop(start, stop, body, carry):
    for i in range(start, stop):
        carry = body(i, carry)
    return carry


class _RayGrid:
    """Radial extrema of the filter and RK4 exit radii for given ray cosines."""

    def __init__(self, x):
        self.direction = x + 1j * np.sqrt(np.maximum(0, 1 - x * x))
        self.radius = _ray_radius(self.direction, np, _numpy_loop)
        chebyshev = [np.ones_like(x), x]
        for _ in range(3):
            chebyshev.append(2 * x * chebyshev[-1] - chebyshev[-2])
        coeff = np.zeros((*x.shape, 9))
        for i, a in enumerate(_RK4):
            for j, b in enumerate(_RK4):
                coeff[..., i + j] += a * b * chebyshev[abs(i - j)]
        coeff = np.where(
            x[..., None] == 0, [1, 0, 0, 0, 0, 0, -1 / 72, 0, 1 / 576], coeff
        )
        # divide the radial derivative of |zR(z)| squared by the radius
        coeff *= np.arange(2, 11)
        companion = np.zeros((*x.shape, 8, 8))
        i = np.arange(7)
        companion[..., i + 1, i] = 1
        companion[..., :, -1] = -coeff[..., :-1] / coeff[..., -1:]
        roots = np.linalg.eigvals(companion)
        self.critical = np.where((abs(roots.imag) < 1e-8) & (roots.real > 0), roots.real, 0)
        z = self.direction[..., None] * self.critical
        self.critical_level = abs(z * _rk4(z))

    def scale(self, level):
        """Find the outermost component, then bisect its outer boundary."""
        lo = np.max(np.where(self.critical_level <= level, self.critical, 0), axis=-1)
        hi = np.maximum(4.0, np.max(self.critical, axis=-1))
        while True:
            z = self.direction * hi
            outside = abs(z * _rk4(z)) > level
            if np.all(outside):
                break
            hi = np.where(outside, hi, 2 * hi)
        for _ in range(44):
            mid = (lo + hi) / 2
            z = self.direction * mid
            inside = abs(z * _rk4(z)) <= level
            lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
        return self.radius / hi


@functools.cache
def _angular_grid():
    x = np.linspace(-1, 0, 16385)
    return x, _RayGrid(x)


def safe_scale(level):
    """Evaluate the inward-rounded scalar scale for a filter level."""
    if not np.isfinite(level) or level < 0:
        return np.float64(np.nan)
    if level == 0:
        roots = np.polynomial.polynomial.polyroots(_RK4)
        roots = roots[roots.real < 0]
        magnitude = abs(roots)
        raw = np.min(_ray_radius(roots / magnitude, np, _numpy_loop) / magnitude)
    else:
        level = np.nextafter(level, np.inf)
        x, grid = _angular_grid()
        values = grid.scale(level)
        local = np.flatnonzero((values[1:-1] <= values[:-2]) & (values[1:-1] <= values[2:])) + 1
        raw = np.min(values)
        for index in local:
            result = minimize_scalar(
                lambda q: float(_RayGrid(np.asarray(q)).scale(level)),
                bounds=(x[index - 1], x[index + 1]),
                method="bounded",
                options={"xatol": 1e-13},
            )
            raw = min(raw, result.fun)
    return np.nextafter(max(0.0, raw - _INWARD), 0.0)


def _pilot_scale(apply, start, size):
    """Choose a trial scale using Ritz residuals only to classify positive signs."""
    m = min(PILOT_APPLICATIONS, size)
    basis = jnp.zeros((m + 1, size), start.dtype).at[0].set(start / jnp.linalg.norm(start))
    hessenberg = jnp.zeros((m + 1, m), start.dtype)
    _, hessenberg = arnoldi_factory(apply, m, start.dtype)(basis, hessenberg)
    values, vectors = jnp.linalg.eig(hessenberg[:-1])
    residuals = jnp.abs(hessenberg[-1, -1] * vectors[-1])
    neutral = (values.real > 0) & (values.real <= residuals)
    ranked = jnp.where(neutral, 1j * values.imag, values)
    magnitude = jnp.abs(ranked)
    ray = jnp.where(magnitude > 0, ranked / magnitude, -1.0)
    ray = jnp.where(ranked.real <= 0, ray, -1.0)
    crossings = _ray_radius(ray, jnp, jax.lax.fori_loop) / magnitude
    usable = (ranked.real <= 0) & jnp.isfinite(crossings) & (crossings > 0)
    min_crossing = jnp.min(jnp.where(usable, crossings, jnp.inf))
    return jnp.where(jnp.isfinite(min_crossing), min_crossing, 1.0)


def _filter_level(apply, vector, tau, epsilon):
    """Bound the filter radius from rescaled powers of its Horner action."""
    coeff = jnp.array([1 / 6, 0.5, 1.0, 1.0, 0.0])

    def power(_, carry):
        vec, log_norm = carry
        out = jax.lax.fori_loop(
            0, 5, lambda i, v: tau * apply(v) + coeff[i] * vec, vec / 24
        )
        scale = jnp.max(jnp.abs(out))
        return out / jnp.where(scale == 0, 1.0, scale), log_norm + jnp.log(scale)

    unit, logs = jax.lax.fori_loop(0, PROBE_POWERS, power, (vector, 0.0))
    log_y = logs + jnp.log(jnp.linalg.norm(unit))
    return jnp.exp((log_y - math.log(epsilon)) / PROBE_POWERS)


def block_stability_limit(matvec, shape, key, *, delta=1e-16):
    """Return the larger of two independent filtered-probe lower estimates."""
    size = math.prod(shape)
    # Allocate delta/2 per probe so taking the max preserves block failure <= delta.
    epsilon = math.sqrt(-math.log1p(-0.5 * delta))
    pilot, first, second = jax.random.split(key, 3)

    def apply(v):
        return matvec(v.reshape(shape)).reshape(size)

    def draw(draw_key):
        return jax.random.normal(draw_key, (size,), dtype=jnp.complex128)

    def estimate(tau, draw_key):
        level = _filter_level(apply, draw(draw_key), tau, epsilon)
        scale = jax.pure_callback(
            safe_scale, jax.ShapeDtypeStruct((), jnp.float64), level, vmap_method="sequential"
        )
        return tau * scale

    tau = _pilot_scale(apply, draw(pilot), size)
    first_limit = estimate(tau, first)
    return jnp.maximum(first_limit, estimate(first_limit, second))
