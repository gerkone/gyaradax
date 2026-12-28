"""Velocity parity, field coefficients and quadrature for one spatial grid."""

from dataclasses import replace
from math import comb

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.operators.poisson import precompute_phi_adiabatic
from gyaradax.operators.precompute import _linear_coefficients
from gyaradax.operators.sbp_parallel import _kinetic_metric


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
    mirror = jnp.flip(x, axis=-5)
    return (x + mirror) / 2, (x - mirror) / 2


class VelocityFlux:
    """Positive quadratic form for unresolved oscillations of h/M in velocity."""

    order = 8

    def __init__(self, grid, dv):
        u = grid.pre.species.upar
        self.step = jnp.sqrt(abs(u[..., 1:2, :, :, :, :] - u[..., :1, :, :, :, :]))
        self.force = abs(grid.pre.species.utrap[..., :1, :, :, :, :]) / dv
        p = self.order
        m = grid.weight
        self.scale = (m[..., :-p, :, :, :, :] * m[..., p:, :, :, :, :]) ** 0.25 / np.sqrt(
            comb(2 * p, p)
        )


def coefficients(g):
    """Return the compiled coefficient construction and the arrays it takes with the parameters."""
    # topology and spacings enter as concrete metadata
    fixed = {k: v for k, v in g.items() if not getattr(v, "ndim", 0)}
    arrays = {k: v for k, v in g.items() if k not in fixed}

    @jax.jit
    def build(arrays, p):
        return _linear_coefficients({**arrays, **fixed}, p)

    return build, arrays


class Grid:
    """One parity grid with full, reflected velocity arrays for the reference calculation."""

    def __init__(self, g, p, velocity_damping):
        build, arrays = coefficients(g)
        pre = build(arrays, p)
        if p.collisions and len(g["mugr"]) > 1:
            # the stencil and its moments share the midpoint weak form
            midpoint = midpoint_weights(g["mugr"])
            raw = build(dict(arrays, intmu=jnp.asarray(midpoint)), p)
            pre = replace(pre, collisions=raw.collisions)
            self.collision_scale = jnp.asarray(midpoint / g["intmu"])[:, None, None, None]
        else:
            self.collision_scale = 1.0
        if p.adiabatic_electrons:
            w = 1 / (g["bn"] * abs(g["ffun"]))
            tensors = replace(
                pre.geom_tensors, zonal_weights=(w / w.sum()).reshape(1, 1, 1, -1, 1, 1)
            )
            pre = replace(
                pre,
                fields=replace(pre.fields, phi_corr_weight=precompute_phi_adiabatic(tensors)[1]),
            )
        self.pre = pre
        self.fm = pre.species.fmaxwl
        self.mass, self.fz = map(jnp.asarray, _kinetic_metric(g, p, self.fm))
        self.weight = self.mass * self.fm**2
        dv = np.diff(np.asarray(g["vpgr"]))
        if len(dv) and (dv[0] <= 0 or not np.allclose(dv, dv[0], rtol=1e-12, atol=0)):
            raise ValueError("Expected increasing uniform parallel velocities")
        self.flux = None
        if velocity_damping and len(dv) >= VelocityFlux.order:
            self.flux = VelocityFlux(self, dv[0])
        self.current = -self.weight * pre.species.upar
        self.drift = pre.grid.kx_b * pre.species.drift_x + pre.grid.ky_b * pre.species.drift_y
        self.drive = p.drive_scale * pre.grid.ky_b * pre.species.drive_per_ky
