"""Mode rates and free-energy work of an RK4 step, measured from its stages.

For a linear operator L, the stage differences D1 and D2 satisfy D2 = 3 h L D1.
The controller estimates the rate from these differences and measures the
integrator's work from the final remainder. See the measured RK4 step in
``docs/numerics/index.md`` for the free-energy identity and its assumptions.
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from gyaradax.solver.filtered_probe import ray_radius, rk4_factor

# feedback is stable for squared targets between 6.875 and 8 on the imaginary axis
TARGET = math.sqrt(7 / 8)
# largest amplification that one step at the target undoes
MAX_GAIN = 1 / abs(rk4_factor(1j * math.sqrt(7)))
# rounding level, in units of eps, below which a block carries no measurable rate
_FLOOR = 64
# segments of the field line in the reductions, which bound their temporary arrays
_SEGMENTS = 4

_ANGLES = np.linspace(np.pi / 2, np.pi, 1025)
_RADII = ray_radius(np.exp(1j * _ANGLES))


class StepWork(NamedTuple):
    """Largest mode rate of a step.

    Attributes:
        load: Largest ratio of ``|z|`` to the RK4 boundary along its ray.
        gain: Largest RK4 amplification factor ``|R(z)|``.
        interior: Part of the integrator work that the first three slopes determine.
    """

    load: Array
    gain: Array
    interior: Array


class Metric(NamedTuple):
    """Weights of the quadratic forms.

    Attributes:
        cell_mass: Free-energy quadrature of g, proportional to 1 / F_M.
        maxwell: Factor Z F_M / T of chi.
        cell_level: ``cell_mass / F_M``, which counts a distribution proportional to F_M equally at
            every velocity.
        parseval: Multiplicity of the retained ky modes.
    """

    cell_mass: Array
    maxwell: Array
    cell_level: Array
    parseval: Array

    @property
    def mass(self):
        return self.cell_mass * self.parseval

    @property
    def level(self):
        return self.cell_level * self.parseval


class RateSums(NamedTuple):
    """Quadratic forms for the mode rate and its rounding threshold.

    Attributes:
        slope: Squared norm of H(D1) per block, or the global inner product of D1 and H(D1).
        cross: Inner product of H(D1) and D2.
        curvature: Squared norm of D2.
        increment: Squared norm of Y4 minus the initial distribution.
        state: Squared norm of the initial distribution.
    """

    slope: Array
    cross: Array
    curvature: Array
    increment: Array
    state: Array


class StageSums(NamedTuple):
    """Reductions over the RK buffers after the third stage.

    Attributes:
        blocks: Mode sums at fixed species and mu with the level weight.
        total: Global mode sums with the mass weight.
        moments: Moments of D2 conjugate to the fields.
    """

    blocks: RateSums
    total: RateSums
    moments: tuple[Array, ...]


def producer_sums(forms, moments) -> StageSums:
    """Split the alternating level and mass forms accumulated by the third RK producer."""
    return StageSums(RateSums(*forms[::2]), RateSums(*(x.sum() for x in forms[1::2])), moments)


def free_energy_metric(geometry, params, pre) -> Metric:
    """Stage quadrature using the ordinary SBP mass even at the constrained origin."""
    if pre.sbp is not None:
        mass, maxwell, norm = pre.sbp.mass, pre.sbp.maxwell, pre.sbp.norm
    else:
        physics = params.physics
        shape = () if physics.adiabatic_electrons else (-1, 1, 1, 1, 1, 1)
        de, tmp, signz = (
            jnp.reshape(jnp.asarray(x, dtype=jnp.float64), shape)
            for x in (physics.de, physics.tmp, physics.signz)
        )
        vp = jnp.reshape(geometry["intvp"], (-1, 1, 1, 1, 1))
        mu = jnp.reshape(geometry["intmu"], (-1, 1, 1, 1))
        ffun = jnp.abs(jnp.reshape(geometry["ffun"], (-1, 1, 1)))
        fmax = pre.species.fmaxwl
        mass, maxwell, norm = (
            de * tmp * vp * mu / (ffun * fmax),
            signz * fmax / tmp,
            pre.grid.sgr_dist,
        )
    parseval = jnp.where(jnp.abs(pre.grid.ky_b) < 1e-10, 1.0, 2.0)
    mass = mass * norm
    return Metric(mass, maxwell, mass / pre.species.fmaxwl, parseval)


def _dot(weight, a, b, axis=None):
    return jnp.sum(weight * (a.real * b.real + a.imag * b.imag), axis=axis)


def _chi_factors(fields, pre):
    """Factors of the potentials in the gyroaveraged chi."""
    j0 = pre.species.bessel
    factors = [j0]
    if fields.apar is not None:
        factors.append(pre.fields.apar_chi_vfac * j0)
    if fields.bpar is not None:
        factors.append(pre.fields.bpar_chi_factor)
    return tuple(factors)


def _along_field_line(reduce, *operands):
    """Reduce pieces of the field line, which no mesh divides, one after the other.

    ``reduce`` returns sums, which are added, and field moments, which are joined. The
    operands are cut where they end in (s, kx, ky).
    """
    ns = max(x.shape[-3] for x in jax.tree.leaves(operands) if jnp.ndim(x) > 2)
    edges = np.linspace(0, ns, min(_SEGMENTS, ns) + 1, dtype=int)
    pieces = []
    for start, stop in pairwise(edges):

        def take(x, cut=slice(start, stop)):
            return x if jnp.ndim(x) < 3 or x.shape[-3] == 1 else x[..., cut, :, :]

        # one piece at a time keeps its temporaries small
        operands, pieces = jax.lax.optimization_barrier((operands, pieces))
        pieces.append(reduce(*jax.tree.map(take, operands)))
    sums, moments = zip(*pieces, strict=True)
    joined = jax.tree.map(lambda *x: jnp.concatenate(x), *moments)
    return jax.tree.map(lambda *x: sum(x), *sums), joined


def _moments(weight, x, factors):
    axes = tuple(range(x.ndim - 3))
    return tuple(jnp.sum(weight * c * x, axis=axes) for c in factors)


def _work(moments, fields):
    active = (f for f in fields if f is not None)
    return sum(jnp.sum((jnp.conj(m) * f).real) for m, f in zip(moments, active, strict=True))


def drive_power(df, fields, params, pre, metric):
    """Power of the background gradients on the free energy of df."""
    species = pre.species
    if species.drive_per_ky is None:
        drive = species.dmaxwel_fm_ek
    else:
        drive = species.drive_per_ky * pre.grid.ky_b
    weight = params.physics.drive_scale * metric.mass * drive
    _, moments = _along_field_line(
        lambda *part: ((), _moments(*part)), weight, df, _chi_factors(fields, pre)
    )
    return _work(moments, jax.tree.map(lambda f: 1j * f, fields))


def curvature_sums(df, y3, y4, accumulator, fields, pre, metric) -> StageSums:
    """Sums available after stage three, from the buffers its update leaves behind.

    ``accumulator`` includes the third slope, so ``D1 = Y3 - accumulator + (Y4 - u) / 3``.
    ``fields`` are those of the first three stages.
    """
    d1_fields = [(c - b) / 3 for b, c in zip(fields[1], fields[2], strict=True) if c is not None]

    def reduce(df, y3, y4, accumulator, d1_fields, metric, factors):
        increment = y4 - df
        d1 = (y3 - accumulator) + increment / 3
        d2 = increment - 2 * (y3 - df)
        chi = sum(c * f for c, f in zip(factors, d1_fields, strict=True))
        h1 = d1 + metric.maxwell * chi

        def sums(weight, slope, axis=None):
            return RateSums(
                _dot(weight, slope, h1, axis),
                _dot(weight, h1, d2, axis),
                _dot(weight, d2, d2, axis),
                _dot(weight, increment, increment, axis),
                _dot(weight, df, df, axis),
            )

        blocks = sums(metric.level, h1, axis=(-5, -3, -2, -1))
        total = sums(metric.mass, d1)
        return (blocks, total), _moments(metric.mass * metric.maxwell, d2, factors)

    factors = _chi_factors(fields[0], pre)
    sums, moments = _along_field_line(reduce, df, y3, y4, accumulator, d1_fields, metric, factors)
    return StageSums(*sums, moments)


def _rates(slope, cross, curvature):
    """RK4 load and gain from the three quadratic forms of a measured rate."""
    size2 = curvature / (9 * slope)
    # growth is physical and must not count against the stability region
    real = jnp.clip(cross / (3 * slope), -jnp.sqrt(size2), 0.0)
    # a real mode can leave a negative squared frequency at roundoff
    z = real + 1j * jnp.sqrt(jnp.maximum(0.0, size2 - real**2))
    radius = jnp.interp(jnp.angle(z), jnp.asarray(_ANGLES), jnp.asarray(_RADII))
    return jnp.sqrt(size2) / radius, jnp.abs(rk4_factor(z))


def step_damping(work: StepWork, y4, end, fields, end_fields, dt, pre, metric):
    """Free energy removed per unit time by the integrator.

    Args:
        work: Measured rates of the step.
        y4: Fourth stage state.
        end: State at the end of the step.
        fields: Fields of ``y4``.
        end_fields: Fields at the end of the step.
        dt: Timestep.
        pre: Precomputed coefficients.
        metric: Free-energy weights.
    """

    def reduce(y4, end, metric, factors):
        v = end - y4
        return _dot(metric.mass, v, v), _moments(metric.mass * metric.maxwell, v, factors)

    last, moments = _along_field_line(reduce, y4, end, metric, _chi_factors(fields, pre))
    last += _work(moments, jax.tree.map(jnp.subtract, end_fields, fields))
    return -0.5 * (last - work.interior) / dt


def step_work(sums: StageSums, stages, params) -> StepWork:
    """Evaluate the stage sums with the fields of the four stages."""
    first, _, third, fourth = stages
    d2 = jax.tree.map(lambda a, c, d: d - 2 * c + a, first, third, fourth)
    total = sums.total._replace(curvature=sums.total.curvature + _work(sums.moments, d2))

    eps = np.finfo(np.float64).eps
    eps_slope = np.finfo(np.float32 if params.execution.mixed_precision else np.float64).eps

    def measured(rate):
        floor = (_FLOOR * eps) ** 2 * rate.state + (_FLOOR * eps_slope) ** 2 * rate.increment
        # nonfinite sums stay in the measurement so that the step is rejected
        active = ~(rate.curvature <= floor) | ~jnp.isfinite(floor)
        forms = (rate.slope, rate.cross, rate.curvature)
        safe = (jnp.where(active, x, 1.0) for x in forms)
        return (jnp.max(jnp.where(active, x, 0.0)) for x in _rates(*safe))

    block_load, block_gain = measured(sums.blocks)
    wave_load, wave_gain = measured(total)
    load, gain = jnp.maximum(block_load, wave_load), jnp.maximum(block_gain, wave_gain)
    return StepWork(load, gain, total.curvature / 3 + 2 * total.cross)
