"""Loss of free energy carried to unresolved velocities and perpendicular wavenumbers."""

from math import comb

import jax.numpy as jnp
import numpy as np

from .chain import Band

ORDER = 8
SHARPNESS = 8


class Rows:
    """Eighth differences of sqrt(M) h/M along one speed, centred at every stored node.

    States are mirrored at zero speed and vanish beyond the box. The moments of the given
    powers are removed first, so the loss conserves them. The mean squared symbol is one.
    """

    def __init__(self, fm, weight, nodes, axis, powers):
        self.axis = axis
        self.root = np.sqrt(np.asarray(fm))
        self.measure = np.asarray(weight / fm)
        self.scale = np.sqrt(self.measure / comb(2 * ORDER, ORDER))
        self.skip = int(nodes[0] == 0)
        n, half = len(nodes), ORDER // 2
        centre = np.arange(n)[:, None]
        # signed positions of the taps, with the mirror image of node j at -j - 1 + skip
        position = centre + np.arange(-half, half + 1)
        taps = np.broadcast_to(
            [(-1) ** k * comb(ORDER, k) for k in range(ORDER + 1)], position.shape
        )
        self.bands, self.moments = {}, {}
        for sign in (1, -1):
            matrix = np.zeros((n, n))
            source = np.where(position < 0, self.skip - 1 - position, position)
            value = np.where(position < 0, sign, 1) * taps
            if sign < 0 and self.skip:
                value = np.where(source == 0, 0, value)
            inside = source < n
            np.add.at(
                matrix,
                (np.broadcast_to(centre, source.shape)[inside], source[inside]),
                value[inside],
            )
            self.bands[sign] = Band(matrix, axis), Band(matrix.T, axis)
            self.moments[sign] = []
            for power in powers[sign]:
                shape = (-1, *(1,) * (-axis - 1))
                q = u = self.root * nodes.reshape(shape) ** power
                for other in self.moments[sign]:
                    q = q - other * self._sum(other * q)
                norm = self._sum(q * q)
                # a grid with too few nodes has no independent higher moment
                keep = norm > 1e-12 * self._sum(u * u)
                self.moments[sign].append(np.where(keep, q / np.sqrt(np.where(keep, norm, 1)), 0))

    def _sum(self, x, measure=None):
        weight = self.measure if measure is None else measure
        return (weight * x).sum(axis=self.axis, keepdims=True)

    def difference(self, z, sign):
        y = self.root * z
        y = y - sum(q * self._sum(q * y) for q in self.moments[sign])
        return self.scale * self.bands[sign][0](y)

    def transpose(self, y, sign):
        x = self.bands[sign][1](self.scale * y)
        x = x - self.measure * sum(q * self._sum(q * x, 1.0) for q in self.moments[sign])
        return self.root * x

    def spread(self, f, x, sign):
        """Average a bilinear form of the increments on both sides of each node."""

        def take(v, where):
            return v[(..., where, *(slice(None),) * (-self.axis - 1))]

        ghost = sign * take(x, slice(self.skip, self.skip + 1))
        steps = f(jnp.diff(jnp.concatenate((ghost, x), axis=self.axis), axis=self.axis))
        above = jnp.concatenate(
            (take(steps, slice(1, None)), take(steps, slice(-1, None))), self.axis
        )
        return (steps + above) / 2


class Closure:
    """Losses in both speeds and in the perpendicular plane at the rates of the transport.

    Streaming refines the parallel velocity structure at a rate set by the derivative along each
    line. The other rates follow from the perpendicular velocity of each phase-space node, which
    is the drift plus the flow of the gyroaveraged fields. Its increments between nodes refine
    the velocity structure and its gradients refine the perpendicular structure.
    """

    def __init__(self, op, strength):
        self.op, self.strength = op, strength
        kx, ky = (np.asarray(op.g[k]) for k in ("kxrh", "krho"))
        self.kx, self.ky = kx[:, None], ky[None, :]
        X, Y = max(abs(kx)), max(abs(ky))
        self.flow = bool(op.p.non_linear and X and Y)
        self.efun = [g.pre.spectral.dum_s[:, None, None] for g in op.grids]
        self.radial, self.bands = [], []
        for g in op.grids:
            metric = np.asarray(g.g["little_g"])
            # the local radial wavenumber is continuous across links
            radial = self.kx + (metric[:, 1] / metric[:, 2])[:, None, None] * self.ky
            self.radial.append(radial)
            if self.flow:
                # each band integrates to pi between zero and its cutoff
                self.bands.append(
                    [
                        np.pi * (SHARPNESS + 1) * np.minimum(1, abs(k) / top) ** SHARPNESS / top
                        for k, top in ((radial, X), (self.ky, Y))
                    ]
                )
        self.steps = []
        for g in op.grids:
            u = np.asarray(g.pre.species.upar)
            self.steps.append(np.sqrt(abs(u[..., 1:2, :, :, :, :] - u[..., :1, :, :, :, :])))
        self.drifts = [
            {name: self._drift(g, rows) for name, rows in g.rows.items()} for g in op.grids
        ]

    def _mixing(self, i, t):
        """Apply the rate of phase mixing by streaming on complete lines."""
        x = self.steps[i] * t
        values = [c.grid.absolute(c.gather(x, i), i) / (2 * c.norm[i]) for c in self.op.chains]
        return self.steps[i] * self.op.scatter(values, i)

    def _drift(self, grid, rows):
        """Return the covariance of drift increments, summing the parts of both parities."""
        signs = (1, -1) if rows.axis == -5 else (1, 1)

        def products(d):
            return jnp.stack([d[0] * d[0], d[0] * d[1], d[1] * d[1]])

        return sum(
            rows.spread(products, jnp.stack(part), sign)
            for part, sign in zip(grid.drifts, signs, strict=True)
        )

    def _average(self, x, face):
        """Average positive coefficients of the other grid within each turn."""
        mean = (x[..., 1:, :, :] + x[..., :-1, :, :]) / 2
        if not face:
            return mean
        return jnp.concatenate((x[..., :1, :, :], mean, x[..., -1:, :, :]), axis=-3)

    def _both(self, values):
        """Add the contributions of the even and odd fields on each grid."""
        c, f = values
        return c + self._average(f, False), f + self._average(c, True)

    def _total(self, x):
        return jnp.sum(self.op.mult * x, axis=(-2, -1), keepdims=True)

    def _flow(self, i, power):
        """Return the covariance of a flow whose potential has the given spectrum."""
        q = (self.ky**2, -self.kx * self.ky, self.kx**2)
        return self.efun[i] ** 2 * jnp.stack([self._total(w * power) for w in q])

    def covariances(self, potentials):
        """Return the covariances of velocity increments and gradients on both grids."""
        increments = [dict(d) for d in self.drifts]
        if not self.flow:
            return increments, None
        for name in increments[0]:
            flows = []
            for i, (chi, grid) in enumerate(zip(potentials, self.op.grids, strict=True)):
                rows = grid.rows[name]
                if chi.shape[rows.axis] == 1:
                    # a potential without this axis has no increments
                    flows.append(jnp.zeros((3, *chi.shape[:-2], 1, 1)))
                    continue
                sign = 1 - 2 * i if rows.axis == -5 else 1
                flows.append(self._flow(i, rows.spread(lambda d: abs(d) ** 2, chi, sign)))
            for total, flow in zip(increments, self._both(flows), strict=True):
                total[name] = total[name] + flow
        gradients = [
            self._both([self._flow(i, (k[i] * abs(chi)) ** 2) for i, chi in enumerate(potentials)])
            for k in (self.radial, (self.ky, self.ky))
        ]
        return increments, list(zip(*gradients, strict=True))

    def _frequency(self, covariance):
        """Return the root mean square of the wavenumber times the velocity difference."""
        xx, xy, yy = covariance
        square = self.kx**2 * xx + 2 * self.kx * self.ky * xy + self.ky**2 * yy
        return jnp.sqrt(square.clip(0))

    def __call__(self, z, potentials):
        """Return the normalized rates and the losses of each direction."""
        op = self.op
        increments, gradients = self.covariances(potentials)
        parts, powers = {}, {}
        for i, (x, grid) in enumerate(zip(z, op.grids, strict=True)):
            measure = self.strength * op.weights[i] * op.ds * op.mult
            norm = self.strength / (grid.mass * grid.fm)
            terms = {}
            for name, covariance in increments[i].items():
                rows = grid.rows[name]
                sign = 1 - 2 * i if name == "velocity" else 1
                rate = self._frequency(covariance) / 2
                t = rows.difference(x, sign)
                loss = rate * t
                if name == "velocity":
                    loss += self._mixing(i, t)
                terms[name] = rows.transpose(loss, sign), (t.conj() * loss).real
            if gradients is not None:
                pairs = zip(self.bands[i], gradients[i], strict=True)
                rate = grid.weight * sum(f * self._frequency(g) for f, g in pairs) / 2
                terms["strain"] = rate * x, rate * abs(x) ** 2
            for name, (weak, density) in terms.items():
                parts.setdefault(name, []).append(-norm * weak)
                powers[name] = powers.get(name, 0.0) + jnp.sum(measure * density)
        return parts, powers
