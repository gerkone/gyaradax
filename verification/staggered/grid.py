"""Velocity parity, field coefficients and quadrature for one spatial grid."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.operators.collisions import precompute_collisions
from gyaradax.operators.poisson import precompute_phi_adiabatic
from gyaradax.operators.precompute import _linear_coefficients
from gyaradax.operators.sbp_parallel import _kinetic_metric

from .closure import Rows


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


def nonnegative(g):
    """Keep the nonnegative parallel velocities and count each reflected pair once."""
    v, w = np.asarray(g["vpgr"]), np.asarray(g["intvp"])
    start = len(v) // 2
    pairs = np.where(np.arange(start, len(v)) == len(v) - 1 - start, 1.0, 2.0)
    return dict(g, vpgr=jnp.asarray(v[start:]), intvp=jnp.asarray(pairs * w[start:]))


def compiled(build, g):
    """Return a compiled coefficient construction and the arrays it takes with the parameters."""
    # topology and spacings enter as concrete metadata
    fixed = {k: v for k, v in g.items() if not getattr(v, "ndim", 0)}
    arrays = {k: v for k, v in g.items() if k not in fixed}
    return jax.jit(lambda arrays, p: build({**arrays, **fixed}, p)), arrays


class Grid:
    """Coefficients of one spatial grid at the nonnegative parallel velocities.

    Weights and masses of a reflected pair count both signs.
    """

    def __init__(self, g, p):
        self.nv = len(g["vpgr"])
        self.g = half = nonnegative(g)
        self.v = np.asarray(half["vpgr"])
        self.pairs = np.asarray(half["intvp"]) / np.asarray(g["intvp"])[self.nv // 2 :]
        build, arrays = compiled(_linear_coefficients, half)
        plain = replace(p, collisions=False)
        pre = build(arrays, plain)
        mirror = build(dict(arrays, vpgr=-arrays["vpgr"]), plain)
        self.collisions, self.collision_scale = None, 1.0
        if p.collisions:
            # the stencil couples both signs, and its moments share the midpoint weak form
            stencil, arrays = compiled(precompute_collisions, g)
            if len(g["mugr"]) > 1:
                midpoint = midpoint_weights(g["mugr"])
                arrays["intmu"] = jnp.asarray(midpoint)
                self.collision_scale = jnp.asarray(midpoint / g["intmu"])[:, None, None, None]
            self.collisions = stencil(arrays, p)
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
        self.mass, self.fz = map(jnp.asarray, _kinetic_metric(half, p, self.fm))
        self.weight = self.mass * self.fm**2
        dv = np.diff(np.asarray(g["vpgr"]))
        if len(dv) and (dv[0] <= 0 or not np.allclose(dv, dv[0], rtol=1e-12, atol=0)):
            raise ValueError("Expected increasing uniform parallel velocities")
        r = np.sqrt(2 * np.asarray(g["mugr"]))
        even = {1: (0, 2), -1: (0, 2)}
        self.rows = {
            "velocity": Rows(self.fm, self.weight, self.v, -5, {1: (0, 2), -1: (1,)}),
            "ring": Rows(self.fm, self.weight, r, -4, even),
        }
        self.current = -self.weight * pre.species.upar

        def rates(c):
            drift = c.grid.kx_b * c.species.drift_x + c.grid.ky_b * c.species.drift_y
            return drift, p.drive_scale * c.grid.ky_b * c.species.drive_per_ky

        # rotation adds coefficients that are odd in velocity and couple the parities
        drifts = [(c.species.drift_x, c.species.drift_y) for c in (pre, mirror)]
        self.drifts = [[(a + s * b) / 2 for a, b in zip(*drifts, strict=True)] for s in (1, -1)]
        (self.drift, self.cross), (self.drive, self.shear) = (
            ((a + b) / 2, (a - b) / 2) for a, b in zip(rates(pre), rates(mirror), strict=True)
        )
