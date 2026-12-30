"""Physical endpoints, shared faces and Fourier slots on a staggered mesh."""

import jax
import jax.numpy as jnp
import numpy as np

from .interpolation import interpolate


class Mesh:
    """Index the two grids and identify shared faces on connected lines."""

    def __init__(self, g, constrain_origin, lines):
        self.mult = np.where(np.asarray(g["krho"]) == 0, 1.0, 2.0)
        self.active = np.asarray((g["kxrh"][:, None] != 0) | (g["krho"][None, :] != 0))
        self.ix = None
        if not self.active.all() and constrain_origin:
            ((ix, iy),) = np.argwhere(~self.active)
            self.ix = (..., slice(ix, ix + 1), slice(iy, iy + 1))
        self.chains = lines
        self.n = n = len(g["bn"])
        pad = int(any(not c.grid.closed for c in self.chains))
        self.cells = slice(1, -1) if pad else slice(None)
        self.weights = tuple(np.zeros((n + i, *self.active.shape)) for i in (2 * pad, 1))
        self.shapes = tuple((*lines[0].shape, *w.shape) for w in self.weights)
        self.slots = tuple(np.zeros_like(w, dtype=int) for w in self.weights)
        offset = [0, 0]
        self.links = []
        for chain in self.chains:
            a = chain.grid
            for path, y in zip(chain.paths, chain.iys, strict=True):
                for b, k in enumerate(path):
                    s = b * n
                    first = int(not a.closed and b == 0)
                    last = int(not a.closed and b + 1 == len(path))
                    rows = slice(pad - first, pad + n + last)
                    local = s + int(not a.closed) + np.arange(-first, n + last)
                    self.slots[0][rows, k, y] = offset[0] + local
                    self.weights[0][rows, k, y] = a.wc[local]
                    local = (s + np.arange(n + 1) - int(a.closed)) % len(a.wf)
                    self.slots[1][:, k, y] = offset[1] + local
                    self.weights[1][:, k, y] = a.wf[local]
                    f = self.weights[1][:, k, y]
                    if b or a.closed:
                        f[0] *= 0.5
                    if b + 1 < len(path) or a.closed:
                        f[-1] *= 0.5
                        self.links.append((k, path[(b + 1) % len(path)], y))
                offset[0] += len(a.wc)
                offset[1] += len(a.wf)
        self.present = self.weights[0] > 0
        self.divisors = (np.where(self.present, self.weights[0], 1), self.weights[1])
        # source turn and mask of the shared face at the start and at the end of each turn
        self.joins = [
            [np.zeros(self.active.shape, dtype=kind) for kind in (int, bool)] for _ in range(2)
        ]
        for k, r, y in self.links:
            for (source, mask), here, other in zip(self.joins, (r, k), (k, r), strict=True):
                source[here, y], mask[here, y] = other, True

    def rotation_shift(self):
        """Sample within each turn, using the physical endpoint values where present."""
        n = self.n
        matrix = interpolate(np.arange(n) + 0.5, np.arange(n + 1))

        def forward(x):
            y = jnp.einsum("ab,...bxy->...axy", matrix, x[..., self.cells, :, :])
            if len(self.present) != n:
                for k in (0, -1):
                    y = y.at[..., k, :, :].set(
                        jnp.where(self.present[k], x[..., k, :, :], y[..., k, :, :])
                    )
            return y

        def transpose(y):
            shape = (*y.shape[:-3], *self.present.shape)
            return jax.linear_transpose(forward, jax.ShapeDtypeStruct(shape, y.dtype))(y)[0]

        return forward, transpose

    def join(self, o, *, average=True):
        if self.links:
            first, last = o[..., 0, :, :], o[..., -1, :, :]
            iy = np.arange(self.active.shape[1])
            (before, joined), (after, left) = self.joins
            scale = 0.5 if average else 1.0
            first, last = (
                jnp.where(joined, scale * (first + last[..., before, iy]), first),
                jnp.where(left, scale * (last + first[..., after, iy]), last),
            )
            o = jnp.concatenate(
                (first[..., None, :, :], o[..., 1:-1, :, :], last[..., None, :, :]), -3
            )
        return o

    def scatter(self, values, parity, *, shape=None):
        """Copy unique samples into per-turn slots, including both sides of a shared face."""
        if shape is None:
            shape = self.shapes[parity][:-3]
        flat = jnp.concatenate([v.reshape(*shape, -1) for v in values], axis=-1)
        x = flat[..., self.slots[parity]]
        return x if parity else x * self.present

    def assemble(self, pairs):
        return tuple(self.scatter(v, i) for i, v in enumerate(zip(*pairs, strict=True)))

    def check_links(self, *fields):
        """Check that the coefficients at each shared face agree in both turns."""
        for field in fields:
            t = np.broadcast_to(np.asarray(field), (*field.shape[:-2], *self.active.shape))
            for k, r, y in self.links:
                if not np.allclose(t[..., -1, k, y], t[..., 0, r, y], rtol=1e-10, atol=1e-13):
                    raise ValueError(f"Discontinuous linked face at {k},{r},{y}")
