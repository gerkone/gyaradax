"""Velocity, parallel and perpendicular damping on staggered lines."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ..core.interpolation import Band
from .energy import FieldMaps, Response, decompose, sym


@dataclass(frozen=True)
class GXHyperviscosity:
    """Fourth-order perpendicular damping of the evolved distribution.

    Attributes:
        rmaj: Major radius in units of the GX reference length.
        strength: Decay rate at the dealiased corner in GX units.
        ky_scale: Factor converting krho to the units of kxrh. Use 1 for Cartesian
            labels. The default uses the toroidal twist-and-shift convention.
    """

    rmaj: float
    strength: float = 0.05
    ky_scale: float | None = None

    def __post_init__(self):
        if not 0 < self.rmaj < np.inf or not 0 <= self.strength < np.inf:
            raise ValueError("Require finite positive Rmaj and finite nonnegative GX strength")
        if self.ky_scale is not None and not 0 < self.ky_scale < np.inf:
            raise ValueError("Require a finite positive binormal scale")

    def rates(self, op):
        """Return centre and shared-face decay rates in native inverse time units."""
        g = op.g
        scale = self.ky_scale
        if scale is None:
            q, eps = abs(float(g["q"])), float(g["eps"])
            if not 0 < q < np.inf or not 0 < eps < np.inf:
                raise ValueError("Toroidal GX labels require nonzero q and positive eps")
            scale = q / (2 * np.pi * eps)
        kx = np.asarray(g["kxrh"])[:, None]
        ky = scale * np.asarray(g["krho"])[None, :]
        k2 = kx**2 + ky**2
        peak = self.strength * self.rmaj / np.sqrt(2.0)
        rate = peak * (k2 / k2.max()) ** 2 if k2.max() else np.zeros_like(k2)
        face = op.join(jnp.broadcast_to(rate, op.weights[1].shape))
        return jnp.asarray(rate), face


def factor(v, mass, odd):
    """Build the dimensionless difference in kinetic energy coordinates.

    Args:
        v: Nonnegative half of the uniform grid.
        mass: Paired velocity mass, counting zero only once.
        odd: Use face parity and constrain the zero-speed slot.
    """
    zero = v[0] == 0
    b = mass.copy()
    if zero:
        b[0] *= 2
    rows = np.zeros((len(v), len(v)))
    for i in range(int(zero or not odd), len(v) - 1):
        a = 0.0 if odd else (v[i + 1] - v[i - 1]) / (4 * v[i])
        left = max(i - 1, 0)
        harmonic = 4 / ((1 + a) / b[left] + 2 / b[i] + (1 - a) / b[i + 1])
        rows[i, i : i + 2] = -2, 1 - a
        if i == 0:
            # reflect the missing odd half-cell before taking the transpose
            rows[i, i] -= 1
        elif not (odd and zero and i == 1):
            rows[i, left] = 1 + a
        rows[i] *= np.sqrt(harmonic / (1 - a**2)) / 4
    return rows / np.sqrt(mass)


class Closure:
    """Damp phase mixing with a five-point velocity form weighted by parallel wavenumber."""

    def __init__(self, op, strength):
        self.op = op
        v = np.where(op.c.pairs == 1, 0.0, op.c.v)
        mass = np.asarray(op.c.g["intvp"]) * np.exp(-(v**2))
        self.maps = []
        for i, grid in enumerate(op.grids):
            r = factor(v, mass, i)
            if not r.any():
                self.maps.append(None)
                continue
            spacing = abs(np.diff(np.asarray(grid.pre.species.upar), axis=-5)[..., :1, :, :, :, :])
            scale = np.sqrt(strength * spacing)
            if op.ix is None:
                scale = scale * op.active
            self.maps.append((Band(r, -5), Band(r.T, -5), scale, np.sqrt(np.asarray(grid.mass))))

    def __call__(self, state):
        """Return the stored-variable rate and independent sum of squared differences."""
        rates = []
        work = 0.0
        for i, (x, maps) in enumerate(zip(state, self.maps, strict=True)):
            if maps is None:
                rates.append(jnp.zeros_like(x))
                continue
            difference, transpose, scale, root = maps
            y = scale * difference(root * x)
            lines = []
            for line in self.op.chains:
                rate, power = line.mixing(line.gather(y, i), i)
                lines.append(rate)
                work += self.op.mult[line.iys[0]] * power
            rates.append(-transpose(scale * self.op.scatter(lines, i)) / root)
        return tuple(rates), work


def _speed(v, half):
    return abs(v) + np.maximum(half - abs(v), 0) ** 2 / (2 * half)


def _correction(velocity, half, nmu, responses, parity):
    """Compress the coupled characteristic weight on the joint ring span at each speed."""
    columns = np.column_stack([side.columns for side in responses])
    rings = np.linalg.qr(columns.reshape(-1, nmu, columns.shape[-1]), mode="reduced")[0]
    reduced = []
    for side in responses:
        count = side.columns.shape[-1]
        a = side.columns.reshape(len(rings), nmu, count)
        q = (rings.swapaxes(1, 2) @ a).reshape(len(rings) * rings.shape[2], count)
        reduced.append(Response(q, side.values))

    v = np.repeat(velocity[::nmu], rings.shape[2])
    eye = np.eye(len(v))
    cross = reduced[0].apply(np.diag(v), 0.5) @ reduced[1].apply(eye, 0.5)
    left, speeds, right = np.linalg.svd(cross)
    basis = reduced[parity].apply(right.T if parity else left, -0.5)
    basis /= np.sqrt(_speed(v, half))[:, None]
    values, modes = np.linalg.eigh(sym((basis * _speed(speeds, half)) @ basis.T))
    if not np.all(values > 0):
        raise ValueError("Nonpositive spatial damping weight")
    keep = np.argsort(-abs(1 / values - 1))[:3]
    lifted = rings @ modes[:, keep].reshape(len(rings), rings.shape[2], len(keep))
    return lifted.reshape(len(velocity), -1), values[keep] - 1


def _curvature(x, grid, parity):
    if grid.closed:
        return (jnp.roll(x, 1, -1) - 2 * x + jnp.roll(x, -1, -1)) / 4
    spacing = np.diff(grid.y if parity else grid.x)
    slopes = jnp.diff(x, axis=-1) / spacing
    return jnp.diff(slopes, axis=-1) / (2 * (spacing[1:] + spacing[:-1]))


class Spatial:
    """Apply the field-weighted curvature loss on complete windows of linked lines."""

    def __init__(self, op, strength):
        if op.nv < 2:
            raise ValueError("Spatial damping requires at least two signed velocities")
        self.op = op
        self.strength = strength
        self.factors = []
        for parity, grid in enumerate(op.grids):
            maps = FieldMaps(grid, op.p)
            factors = []
            for line in op.chains:
                if not op.active[line.paths[0, 0], line.iys[0]]:
                    factors.append(None)
                    continue
                factors.append(self._windows(line, grid, maps, parity))
            self.factors.append(factors)

    @staticmethod
    def _windows(line, grid, maps, parity):
        """Collocate both field responses at each window centre before splitting parity."""
        window = slice(None) if line.grid.closed else slice(1, -1)
        node, ix, iy = line.index[parity]
        node, ix = node[window], ix[:, window]
        velocity = line.local(-grid.pre.species.upar, parity)[:, 0, window]
        half = (
            abs(velocity.reshape(*line.shape, -1)[..., -1, 0, :])
            * float(grid.g["dvp"])
            / (2 * grid.v[-1])
        )
        half = half.reshape(-1, len(node)).min(axis=0)
        root = np.sqrt(
            line.local(grid.weight, parity)[..., window] * _speed(velocity[:, None, :], half)
        )
        modes = np.zeros((*ix.shape, len(velocity), 3))
        weights = np.zeros((*ix.shape, 3))
        for l, y in enumerate(iy[:, 0]):
            for k in np.unique(ix[l]):
                c, r, ratio = maps(np.array([k]), np.array([y]))
                for j in np.flatnonzero(ix[l] == k):
                    t = node[j]
                    skin = None if ratio is None else ratio[0, t]
                    sides = decompose(c[0, t], r[0, t], skin)
                    u, w = _correction(velocity[:, j], half[j], line.shape[-1], sides, parity)
                    modes[l, j, :, : len(w)] = u
                    weights[l, j, : len(w)] = w
        return root, modes, weights

    def __call__(self, z):
        """Return strong rates and the quadratic work of the spatial differences."""
        rates = []
        work = 0.0
        for index, line in enumerate(self.op.chains):
            pair = []
            for i, x in enumerate(z):
                u = line.gather(x, i)
                factors = self.factors[i][index]
                if factors is None:
                    pair.append(jnp.zeros_like(u))
                    continue
                root, modes, weights = factors

                def diff(a, grid=line.grid, parity=i):
                    return _curvature(a, grid, parity)

                y = root * diff(u)
                moments = jnp.einsum("lnvr,vln->lnr", modes, y)
                flux = y + jnp.einsum("lnvr,lnr->vln", modes, weights * moments)
                pair.append(-self.strength * jax.linear_transpose(diff, u)(root * flux)[0])
                power = jnp.sum(abs(y) ** 2) + jnp.sum(weights * abs(moments) ** 2)
                work += self.strength * self.op.mult[line.iys[0]] * power
            rates.append(line.rates(pair))
        return self.op.assemble(rates), work
