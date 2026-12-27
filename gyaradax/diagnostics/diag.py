"""Potential spectra and linear mode diagnostics."""

from typing import NamedTuple

import jax.numpy as jnp


class ModeData(NamedTuple):
    """One finite-ky state or rate on one grid or a pair of parity grids."""

    mixed: tuple
    physical: tuple
    lifted: tuple
    fields: dict


def mode_residuals(state: ModeData, rate: ModeData, weights: tuple):
    """Fit a single complex rate in the discrete free-energy inner product.

    Args:
        state: Evolved distribution, physical distribution, energy lift and fields.
        rate: The same linear maps applied to the instantaneous RHS.
        weights: Kinetic mass times parallel quadrature for each grid.

    Returns:
        Complex rate and residual norms relative to each channel's RHS norm.
        An absent signal with zero derivative contributes zero residual.
    """

    def inner(x, y):
        return sum(jnp.vdot(a, w * b) for a, b, w in zip(x, y, weights, strict=True))

    def relative(error, reference):
        empty = (reference == 0) & (error == 0)
        return jnp.sqrt(jnp.where(empty, 0.0, jnp.where(reference > 0, error / reference, jnp.inf)))

    energy = inner(state.mixed, state.lifted).real
    value = inner(state.mixed, rate.lifted) / jnp.where(energy > 0, energy, jnp.nan)

    def difference(x, dx):
        return tuple(b - value * a for a, b in zip(x, dx, strict=True))

    def norm2(x):
        return sum(jnp.vdot(a, a).real for a in x)

    mixed = difference(state.mixed, rate.mixed)
    physical = difference(state.physical, rate.physical)
    lifted = difference(state.lifted, rate.lifted)
    error = inner(mixed, lifted).real
    # bound cancellation in both the inner product and its two subtractions
    eps = jnp.finfo(error.dtype).eps
    scale = sum(
        jnp.sum(abs(w) * (abs(x * y) + abs(dx * y) + abs(x * dy) + eps * abs(dx * dy)))
        for x, y, dx, dy, w in zip(mixed, lifted, rate.mixed, rate.lifted, weights, strict=True)
    )
    roundoff = 8 * eps * scale
    valid = jnp.isfinite(error) & jnp.isfinite(roundoff) & (error >= -roundoff)
    error = jnp.where(valid, jnp.maximum(error, 0), jnp.inf)
    residuals = {
        "energy": relative(error, inner(rate.mixed, rate.lifted).real),
        "physical": relative(
            inner(physical, physical).real, inner(rate.physical, rate.physical).real
        ),
        "mixed": relative(norm2(mixed), norm2(rate.mixed)),
    }
    for name, field in state.fields.items():
        derivative = rate.fields[name]
        residuals[name] = relative(norm2((derivative - value * field,)), norm2((derivative,)))
    return value, residuals


def phi_spectra(phi, geometry):
    """ky and kx spectra of the potential, field-line averaged as in GKW.

    The kx spectrum weights ky = 0 by 1 and the other ky by 2 (Parseval), by
    index, so it assumes the first ky is the zonal mode.

    Args:
        phi: Potential, (ns, nkx, nky).
        geometry: Geometry dict (``ints``).

    Returns:
        ``(ky_spec, kx_spec)``.
    """
    # ky_spec = ds * sum_{s,kx} |phi|^2; kx_spec weights ky > 0 twice (parseval [1, 2, 2, ...])
    ds = float(jnp.asarray(geometry["ints"])[0])
    nky = phi.shape[-1]
    parseval_ky = jnp.array([1.0] + [2.0] * (nky - 1))
    phi_sq = jnp.abs(phi) ** 2
    ky_spec = jnp.sum(ds * phi_sq, axis=(0, 1))
    kx_spec = jnp.sum(ds * phi_sq * parseval_ky[None, None, :], axis=(0, 2))
    return ky_spec, kx_spec
