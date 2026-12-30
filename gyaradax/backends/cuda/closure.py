"""Inputs of the velocity sweep that depend on the parallel discretization."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from gyaradax import sharding


@dataclass(frozen=True, slots=True, kw_only=True)
class SignedBasis:
    """Reduced fields that act on a cell through its velocity sign and a factor of vpar."""

    field: jax.Array
    envelope: jax.Array


@dataclass(frozen=True, slots=True, kw_only=True)
class ProjectedDamping:
    """Damping of the field sources for both velocity signs, even and odd in the speed."""

    fields: jax.Array
    factor: jax.Array


@dataclass(frozen=True, slots=True, kw_only=True)
class OpenBoundary:
    """Characteristic closure of the open field lines of the SBP operator."""

    adjoint: jax.Array
    face: jax.Array
    trace: jax.Array
    active: jax.Array
    correction_row: jax.Array
    peer: jax.Array
    basis: jax.Array
    slots: jax.Array
    origin: jax.Array | None = None
    projected: jax.Array | None = None
    upwind: tuple[jax.Array, jax.Array, jax.Array] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Closure:
    """Inputs of the sweep that depend on the parallel discretization.

    Attributes:
        maxwell: Factor of the potentials in h, over the velocity cells.
        coeff: Six local coefficients per cell.
        taps: Five velocity weights per cell, then the maxwellian two planes ahead.
        stream: Weights along the field line for open and linked rows.
        streaming: Streaming field of the gyroaveraged potential.
        links: Fourier point across both ends of the field line, -1 when open.
        speed: Velocity factor of the second charge moment, or None.
        damping: Coefficient of the volume damping.
        boundary: Open boundary of the SBP closure, None for the native closure.
        projection: Projected damping of the native closure, or None.
        curvature: Optional mode-dependent taps, reduced lifts and velocity profiles for SBP.
    """

    maxwell: jax.Array
    coeff: jax.Array
    taps: jax.Array
    stream: jax.Array
    streaming: SignedBasis
    links: jax.Array
    speed: jax.Array | None = None
    damping: float = 0.0
    boundary: OpenBoundary | None = None
    projection: ProjectedDamping | None = None
    curvature: tuple[jax.Array | None, jax.Array, jax.Array] | None = None


def real(x):
    return jnp.empty(0, jnp.float64) if x is None else jnp.asarray(x, jnp.float64)


def cplx(x):
    return jnp.empty(0, jnp.complex128) if x is None else jnp.asarray(x, jnp.complex128)


def index(x):
    return jnp.empty(0, jnp.int32) if x is None else jnp.asarray(x, jnp.int32)


def result(dims, enabled=True):
    return jax.ShapeDtypeStruct(dims if enabled else (0,), jnp.complex128)


def map_blocks(fn, mesh, operands, outputs):
    """Bind the local FFI arguments, keeping absent operands replicated."""
    args = tuple(x for x, _ in operands)
    if mesh is None:
        return fn(*args)
    axes = tuple(() if x.shape == (0,) else ax for x, ax in operands)
    return sharding.velocity_map(fn, mesh, args, axes, outputs)


def gyro_field(phi, bpar, pre):
    psi = pre.species.bessel * phi
    if bpar is not None:
        psi = psi + pre.fields.bpar_chi_factor * bpar
    return psi
