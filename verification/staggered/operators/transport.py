"""Streaming and mirror force on reflection-paired velocity nodes."""

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.geometry.topology import field_line_chains

from ..core.chain import Line


def real_product(matrix, x):
    """Multiply by a real matrix from the left without complex arithmetic."""
    if not jnp.iscomplexobj(x):
        return matrix @ x
    return jax.lax.complex(matrix @ x.real, matrix @ x.imag)


def transport_lines(g, c, f):
    """Batch equal-length paths with the same boundary, multiplicity and origin treatment."""
    groups = {}
    zonal = np.asarray(g["krho"]) == 0
    zero = np.asarray(g["kxrh"]) == 0
    for path, iy, closed in field_line_chains(g["ixplus"], g["ixminus"]):
        key = len(path), closed, zonal[iy], zonal[iy] and zero[path[0]]
        groups.setdefault(key, []).append((path, iy))
    return [Transport(lines, closed, c, f, g) for (_, closed, *_), lines in groups.items()]


def mirror_map(g, pairs):
    """Project the reflected derivative and express it in paired mass coordinates."""
    w = np.asarray(g["intvp"])
    nv = len(w)
    dv = float(g["dvp"])
    if not np.allclose(w[1:-1], dv, rtol=1e-12, atol=0):
        raise ValueError("Mirror quadrature requires midpoint weights at interior velocities")
    theta = np.fft.fftfreq(2 * nv) * 2 * np.pi
    theta[nv] = 0
    x = np.eye(nv)
    d = np.fft.ifft(1j * theta[:, None] * np.fft.fft(np.vstack((x, x[::-1])), axis=0), axis=0).real[
        :nv
    ]
    u = dv * (np.arange(nv) - (nv - 1) / 2)
    j = np.exp(-0.5 * u * u)
    d = d / dv + np.diag(u)
    d -= np.outer(d @ j, j) / np.dot(j, j)
    rows = d[nv // 2 :]
    root = np.sqrt(pairs * w[nv // 2 :] / dv)
    mirror = np.where(pairs == 2, rows[:, ::-1][:, nv // 2 :], 0)
    return root[:, None] * (rows[:, nv // 2 :] + mirror) / root


class Transport(Line):
    """Streaming and mirror terms for chains of equal length in the two parity spaces.

    States have shape (velocity, line, node). Only the ends and mode indices differ by line.
    """

    def __init__(self, lines, closed, c, f, g):
        super().__init__(lines, closed, g)
        self.shape = c.mass.shape[:-3]
        self.weak_mass = [self.norm[i] * self.local(t.mass * t.fm, i) for i, t in enumerate((c, f))]
        self.current = self.local(f.current, 1)
        self.mirror = np.any(np.asarray(c.pre.species.utrap))
        if self.mirror:
            self.jc = self.local(np.sqrt(c.weight), 0)
            self.weighted_jf = self.norm[1] * self.local(np.sqrt(f.weight), 1)
            self.turn = self.local(c.pre.species.utrap, 0)
            self.dv = mirror_map(g, c.pairs)

    def local(self, x, face):
        """Broadcast a velocity tensor to distinct chain nodes."""
        k, _, _ = self.index[face]
        v = np.broadcast_to(np.asarray(x), (*self.shape, x.shape[-3], 1, 1))
        return v.reshape(-1, 1, x.shape[-3])[..., k]

    def gather(self, x, face):
        _, k, _ = self.index[face]
        return super().gather(x, face).reshape(-1, *k.shape)

    def velocity_map(self, d, x):
        columns = x.reshape(*self.shape[:-2], d.shape[1], -1)
        return real_product(d, columns).reshape(x.shape)

    def interior(self, e, o):
        """Return the weak streaming and mirror rates without the loss at open ends."""
        a = self.grid
        even = a.qt(self.current * o)
        odd = -self.current * a.q(e)
        if self.mirror:
            odd += self.weighted_jf * a.mirror(self.turn * self.velocity_map(self.dv, self.jc * e))
            even -= self.jc * self.velocity_map(
                self.dv.T, self.turn * a.mirror_t(self.weighted_jf * o)
            )
        return even, odd

    def rates(self, weak):
        return tuple(v / m for v, m in zip(weak, self.weak_mass, strict=True))
