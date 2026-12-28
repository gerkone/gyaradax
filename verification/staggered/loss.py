"""Spatial and velocity loss forms on the connected chains."""

import jax
import jax.numpy as jnp
import numpy as np

from . import energy


class Loss:
    """Positive spatial and velocity forms of one parity on lines of equal length.

    States have shape (line, node, velocity). The work sums over lines.
    """

    def __init__(self, chain, which, geom, grid, p, spatial_damping, velocity_damping, turn):
        self.chain, self.which = chain, which
        self.spatial_damping, self.velocity_damping = spatial_damping, velocity_damping
        self.fold = chain.pair[which]
        a = chain.grid
        w = (a.wc, a.wf)[which]
        if spatial_damping:
            self.factor = energy.coefficients(geom, grid, p, chain, which, turn)
        self.flux = grid.flux
        if self.flux is not None:
            nm = chain.shape[-1]
            k = chain.index[which][0]

            def sample(x):
                return np.asarray(x).reshape(-1, x.shape[-3]).T[k]

            self.scale = sample(self.flux.scale)
            self.step = sample(self.flux.step).reshape(len(w), -1, 1, 1)
            self.force = sample(self.flux.force).reshape(len(w), -1, 1, nm)
            length = len(w) if a.closed else 2 * (len(w) - which)
            theta = 2 * np.pi * np.fft.rfftfreq(length)
            self.freq = theta if a.closed else 2 * np.sin(theta / 2)
            self.multiplicity = np.full_like(theta, 2)
            self.multiplicity[0] = 1
            if length % 2 == 0:
                self.multiplicity[-1] = 1

    def _mix(self, x):
        """Apply the absolute line derivative and evaluate its quadratic form."""
        lines = x.reshape(len(x), -1).T
        if jnp.iscomplexobj(x):
            lines = jnp.stack((lines.real, lines.imag))

        def extend(y):
            # reflect about the boundary faces, counting each endpoint once
            tail = y[..., 1:-1] if self.which else y
            return jnp.concatenate((y, tail[..., ::-1]), axis=-1)

        values = lines if self.chain.grid.closed else extend(lines)
        modes = jnp.fft.rfft(values, norm="ortho")
        weighted = self.freq * modes
        work = jnp.vdot(modes, self.multiplicity * weighted).real
        result = jnp.fft.irfft(weighted, n=values.shape[-1], norm="ortho")
        if not self.chain.grid.closed:
            result = jax.linear_transpose(extend, lines)(result)[0] / 2
            work /= 2
        if jnp.iscomplexobj(x):
            result = jax.lax.complex(result[0], result[1])
        return result.T.reshape(x.shape), work

    def spatial(self, z):
        if not self.spatial_damping:
            return jnp.zeros_like(z), 0.0

        def line(mode, x):
            v, work = self.factor._replace(mode=mode).form(self.fold.fold(x.T).T)
            return self.fold.unfold(v.T).T, work

        rate, work = jax.vmap(line)(self.factor.mode, z)
        return -self.spatial_damping * rate, self.spatial_damping * work.sum()

    def velocity(self, z):
        if self.flux is None:
            return jnp.zeros_like(z), 0.0
        rate, work = jax.vmap(self._velocity)(z)
        return self.velocity_damping * rate, self.velocity_damping * work.sum()

    def _velocity(self, z):
        c = self.chain
        n = len(z)

        def difference(x):
            values = x.reshape(n, -1, *c.shape[-2:])
            return jnp.diff(values, n=self.flux.order, axis=2).reshape(n, -1)

        t = self.scale * difference(z)
        u = t.reshape(n, -1, c.shape[-2] - self.flux.order, c.shape[-1])
        v, work = self._mix(self.step * u)
        mirror = c.norm[self.which] * (self.force * u / self.flux.order).reshape(t.shape)
        r = (self.step * v / 2).reshape(t.shape) + mirror
        result = -jax.linear_transpose(difference, z)(self.scale * r)[0]
        return result, work / 2 + jnp.vdot(t, mirror).real
