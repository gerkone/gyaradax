"""Local error control for a time-independent linear staggered generator."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.flatten_util import ravel_pytree

from gyaradax.solver.filtered_probe import block_stability_limit

MAX_RETRIES = 8


class Control(NamedTuple):
    """Proposed step and previous accepted error relative to tolerance."""

    dt: Array
    previous: Array


class Window(NamedTuple):
    """Last accepted state, endpoint slope and statistics of the current window."""

    state: tuple
    slope: tuple
    control: Control
    phi: Array
    phase: Array = 0.0
    gain: Array = 1.0
    elapsed: Array = 0.0
    accepted: Array = 0
    rejected: Array = 0
    retries: Array = 0
    last_dt: Array = 0.0
    min_dt: Array = jnp.inf
    max_dt: Array = 0.0
    max_error: Array = 0.0


def stability_limit(op):
    """Probe the coupled generator restricted to projected centre and face states."""
    if op.p.non_linear:
        raise ValueError("The RK4 modal probe requires a linear operator")
    vector, unpack = ravel_pytree(tuple(jnp.zeros(s, dtype=jnp.complex128) for s in op.shapes))

    def apply(x):
        return ravel_pytree(op.rhs(op.project(unpack(x))))[0]

    limit = float(
        jax.jit(lambda key: block_stability_limit(apply, vector.shape, key))(jax.random.key(0))
    )
    if not 0 < limit < np.inf:
        raise FloatingPointError(f"Invalid RK4 modal limit {limit}")
    return limit


def norm(op, state, *, with_phi=False):
    dual, phi = op.dual(state, with_phi=True)
    value = jnp.sqrt(sum(jnp.vdot(a, b).real for a, b in zip(state, dual, strict=True)))
    return (value, phi) if with_phi else value


def trial(op, state, first, dt):
    """Estimate the leading RK4 error from the slopes before rescaling the state."""
    end, third, fourth = op.rk4_stages(state, dt, first)
    slope = op.rhs(end)
    error = jax.tree.map(
        lambda a, c, d, b: (dt / 15) * ((a - c) + 2 * (b - d) + (b - c)),
        first,
        third,
        fourth,
        slope,
    )
    return end, slope, norm(op, error)


def advance(op, state, slope, control, count, ceiling, rtol):
    """Take a window of accepted steps from a unit energy norm state."""
    if op.p.non_linear:
        raise ValueError("The fifth-order error estimate requires a linear operator")

    def running(w):
        return (w.accepted < count) & (w.retries < MAX_RETRIES)

    def attempt(w):
        dt, previous = jnp.minimum(ceiling, w.control.dt), w.control.previous
        end, last, error = trial(op, w.state, w.slope, dt)
        gain, potential = norm(op, end, with_phi=True)
        relative = error / w.gain
        elapsed = w.elapsed + dt
        valid = (gain > 0) & jnp.isfinite(gain) & jnp.isfinite(relative)
        valid &= (elapsed > w.elapsed) & jnp.isfinite(elapsed)
        ratio = jnp.maximum(relative / rtol, jnp.finfo(jnp.float64).eps)

        def accept():
            factor = 0.9 * ratio ** (-0.7 / 5) * previous ** (0.4 / 5)
            proposed = jnp.minimum(ceiling, dt * jnp.clip(factor, 0.2, 2.0))
            phi = potential[op.cells]
            overlap = jnp.vdot(w.phi, phi)
            angle = jnp.where(overlap == 0, jnp.nan, jnp.angle(overlap))
            return Window(
                state=end,
                slope=last,
                control=Control(proposed, ratio),
                phi=phi,
                phase=w.phase + angle,
                gain=gain,
                elapsed=elapsed,
                accepted=w.accepted + 1,
                rejected=w.rejected,
                last_dt=dt,
                min_dt=jnp.minimum(w.min_dt, dt),
                max_dt=jnp.maximum(w.max_dt, dt),
                max_error=jnp.maximum(w.max_error, relative),
            )

        def reject():
            factor = jnp.where(valid, jnp.maximum(0.1, 0.9 * ratio ** (-1 / 5)), 0.5)
            return w._replace(
                control=Control(dt * factor, previous),
                retries=w.retries + 1,
                rejected=w.rejected + 1,
            )

        return jax.lax.cond(valid & (ratio <= 1), accept, reject)

    start = Window(state, slope, control, op.fields(state)[0][op.cells])
    return jax.lax.while_loop(running, attempt, start)
