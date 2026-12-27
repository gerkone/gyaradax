"""Velocity parity, field coefficients and quadrature for one spatial grid."""

from dataclasses import replace
from math import comb

import jax.numpy as jnp
import numpy as np

from gyaradax.operators.poisson import precompute_phi_adiabatic
from gyaradax.operators.precompute import _linear_coefficients
from gyaradax.operators.sbp_parallel import _kinetic_metric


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


class Grid:
    """One parity grid with full, reflected velocity arrays for the reference calculation."""

    def __init__(self, g, p):
        pre = _linear_coefficients(g, p)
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
        self.flux = VelocityFlux(self, dv[0]) if len(dv) >= VelocityFlux.order else None
        self.current = -self.weight * pre.species.upar
        self.drift = pre.grid.kx_b * pre.species.drift_x + pre.grid.ky_b * pre.species.drift_y
        self.drive = p.drive_scale * pre.grid.ky_b * pre.species.drive_per_ky
