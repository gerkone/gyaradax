"""Velocity parity, field coefficients and quadrature for one spatial grid."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.operators.collisions import precompute_collisions
from gyaradax.operators.poisson import adiabatic_surface
from gyaradax.operators.precompute import _linear_coefficients
from gyaradax.operators.sbp_parallel import _kinetic_metric

from ..core.velocity import midpoint_weights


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

    def __init__(self, g, p, *, padded=False):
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
            if padded:
                w = w.at[0].set(0).at[-1].set(0)
            tensors = replace(
                pre.geom_tensors, zonal_weights=(w / w.sum()).reshape(1, 1, 1, -1, 1, 1)
            )
            pre = replace(
                pre,
                geom_tensors=tensors,
                fields=replace(pre.fields, phi_corr_weight=adiabatic_surface(tensors)[1]),
            )
        self.pre = pre
        self.fm = pre.species.fmaxwl
        self.mass, self.fz = map(jnp.asarray, _kinetic_metric(half, p, self.fm))
        self.weight = self.mass * self.fm**2
        dv = np.diff(np.asarray(g["vpgr"]))
        if len(dv) and (dv[0] <= 0 or not np.allclose(dv, g["dvp"], rtol=1e-12, atol=0)):
            raise ValueError("Expected increasing uniform parallel velocities")
        self.current = -self.weight * pre.species.upar

        def rates(c):
            drift = c.grid.kx_b * c.species.drift_x + c.grid.ky_b * c.species.drift_y
            return drift, p.drive_scale * c.grid.ky_b * c.species.drive_per_ky

        # rotation adds coefficients that are odd in velocity and couple the parities
        (self.drift, self.cross), (self.drive, self.shear) = (
            ((a + b) / 2, (a - b) / 2) for a, b in zip(rates(pre), rates(mirror), strict=True)
        )
