"""Parity grids on reciprocal chains, with boundary work only at physical ends."""

from dataclasses import dataclass
from functools import cached_property

import jax
import jax.numpy as jnp
import numpy as np
from scipy.fft import dst, next_fast_len
from scipy.special import binom

from .interpolation import Band, cubic_pair, interpolate


def dense(apply, n):
    """Return the matrix of a linear map along the last axis."""
    return np.asarray(jax.jit(apply)(jnp.eye(n))).T


def dispersion_weights(n):
    """Weights at half-integer offsets that extend the fourth-order symbol to the wavenumber.

    The target wavenumber is theta - 3/20 s^5 (1 - s^2)^9 with s = sin(theta / 2).
    """
    m = 16 * max(n, 4096)
    s = np.sin((np.arange(m) + 0.5) * np.pi / (2 * m))
    k = np.arange(3, 16)
    series = 2 * binom(2 * k, k) / (4.0**k * (2 * k + 1))
    small = np.sum(series * s[:, None] ** (2 * k + 1), axis=1)
    exact = 2 * (np.arcsin(s) - s - s**3 / 6 - 3 * s**5 / 40)
    blend = -3 / 20 * s**5 * np.expm1(9 * np.log1p(-(s**2)))
    excess = np.where(s < 0.3, small, exact) + blend
    return dst(excess / (2 * s) ** 6, type=4)[:n] / (2 * m)


def spectral(symbol, x):
    result = jnp.fft.ifft(symbol * jnp.fft.fft(x))
    return result if jnp.iscomplexobj(x) else result.real


def _open_gradient(x, y, wc, wf):
    """Complete the weak boundary rows from the two quadratic SBP moment conditions."""
    n = len(y) - 1
    q = np.zeros((n + 1, n + 2))
    for offset, tap in zip(range(-2, 2), (1, -27, 27, -1), strict=True):
        q[:, 1:-1] += tap / 24 * np.eye(n + 1, n, offset)

    def moments(z):
        one = np.ones_like(z)
        return np.column_stack((one, z, z**2)), np.column_stack((np.zeros_like(z), one, 2 * z))

    c, dc = moments(x)
    f, df = moments(y)
    # form one end in isolation even when the two corrections overlap
    right = np.r_[wf[:4], 1, 1][:, None] * df[:6] - q[:6] @ c
    left = -np.r_[wc[:4], 1, 1][:, None] * dc[:6] - q[:, :6].T @ f
    left[0, 0] -= 1
    # the two quadratic complements leave a free three by three block
    corner = np.array(
        [
            [-0.6524316344278993, 0.49111827937941177, 0.2988696856701283],
            [-0.738837960834339, 0.26709716241260445, 0.04846650442178008],
            [0.5986456844862809, -1.2449352473288486, 0.13248873573440412],
        ]
    )
    change = np.empty((6, 6))
    change[:3, :3] = corner - q[:3, :3]
    change[:3, 3:] = np.linalg.solve(c[3:6].T, (right[:3] - change[:3, :3] @ c[:3]).T).T
    change[3:] = np.linalg.solve(f[3:6].T, left.T - f[:3].T @ change[:3])
    q[:6, :6] += change
    q[-6:, -6:] -= change[::-1, ::-1]
    return q


@dataclass
class Chain:
    """One staggered SBP pair with one odd degree of freedom per distinct face.

    All maps act along the last axis.
    """

    ns: int
    blocks: int
    closed: bool

    def __post_init__(self):
        n = self.n = self.ns * self.blocks
        if self.ns < 8 or self.blocks < 1:
            raise ValueError("Expected at least eight cells per turn")
        self.x = np.arange(n) + 0.5
        self.y = np.arange(int(self.closed), n + 1)
        if self.closed:
            self.wc = np.ones(n)
            self.wf = np.ones(n)
            theta = 2 * np.pi * np.fft.fftfreq(n)
            self.sample_phase = np.exp(0.5j * theta)
            self.mirror_phase = self.sample_phase.copy()
            self.symbol = 1j * theta * self.sample_phase
            if n % 2 == 0:
                self.symbol[n // 2] = -np.pi
                self.sample_phase[n // 2] = 1
                self.mirror_phase[n // 2] = 0
        else:
            self.x = np.r_[0, self.x, n]
            edge = np.array([136, 785, 1010, 949]) / 960
            dual = np.array([397, 1449, 999, 1187]) / 1152
            self.wc = np.r_[edge, np.ones(n - 6), edge[::-1]]
            self.wf = np.r_[dual, np.ones(n - 7), dual[::-1]]
            # periodic padding separates the two ends of the convolution
            self.length = next_fast_len(2 * n)
            w = dispersion_weights(n)
            kernel = np.zeros(self.length)
            kernel[: n - 2] = np.r_[w[0], -w[: n - 3]]
            kernel[-(n - 4) :] = w[n - 4 : 0 : -1]
            self.symbol = np.fft.fft(kernel)
            gradient = _open_gradient(self.x, self.y, self.wc, self.wf)
            third = np.pad(np.diff(np.eye(n), n=3, axis=0), ((0, 0), (1, 1)))
            back = np.diff(np.eye(n + 1), n=3, axis=0).T
            # local end terms of the nonlocal part
            j = np.arange(n - 3)
            outlet = (1 / (j + 2) + 1 / (n - j - 2)) / 128
            ends = np.zeros((n - 2, n - 3))
            ends[j, j] = outlet
            ends[j + 1, j] = -outlet
            ends[0, 0] += 0.037
            ends[-1, -1] -= 0.037
            gradient += back @ ends @ third
            self.local, self.third, self.back = (
                (Band(m), Band(m.T)) for m in (gradient, third, back)
            )

    @cached_property
    def cubic(self):
        return cubic_pair(self)

    @cached_property
    def extension(self):
        return Band(interpolate(self.x, self.y))

    def _nonlocal(self, x, transposed):
        """Convolve the third differences with zero padding."""
        first, last = (self.back, self.third) if transposed else (self.third, self.back)
        symbol = self.symbol.conj() if transposed else self.symbol
        u = first[transposed](x)
        u = jnp.pad(u, [(0, 0)] * (u.ndim - 1) + [(0, self.length - u.shape[-1])])
        return last[transposed](spectral(symbol, u)[..., : self.n - 2 - transposed])

    def q(self, x):
        """Apply the weak centre derivative at distinct faces."""
        if self.closed:
            return spectral(self.symbol, x)
        return self.local[0](x) + self._nonlocal(x, False)

    def qt(self, x):
        if self.closed:
            return spectral(self.symbol.conj(), x)
        return self.local[1](x) + self._nonlocal(x, True)

    def mirror(self, x):
        return spectral(self.mirror_phase, x) if self.closed else self.cubic[0](x)

    def mirror_t(self, x):
        return spectral(self.mirror_phase.conj(), x) if self.closed else self.cubic[1](x)

    def traces(self, e, o):
        if self.closed:
            return ()
        return ((e[..., 0], o[..., 0]), (e[..., -1], o[..., -1]))

    def check(self):
        """Check both maps, including dimensions, constant kernels and boundary flux."""
        flux = np.zeros((len(self.x), len(self.y)))
        if not self.closed:
            flux[0, 0], flux[-1, -1] = -1, 1
        gradient = dense(self.q, len(self.x)) / self.wf[:, None]
        divergence = (flux - dense(self.qt, len(self.y))) / self.wc[:, None]
        err = []
        for i in range(1 if self.closed else 3):
            for x, y, d in ((self.x, self.y, gradient), (self.y, self.x, divergence)):
                err.append(
                    np.max(abs(d @ (x / self.n) ** i - i / self.n * (y / self.n) ** max(0, i - 1)))
                )
        defect = self.wc[:, None] * divergence + (self.wf[:, None] * gradient).T - flux
        return {
            "balance": np.max(abs(defect)),
            "moments": max(err),
            "rank": int(np.linalg.matrix_rank(gradient)),
            "divergence_rank": int(np.linalg.matrix_rank(divergence)),
        }


class Line:
    """Gather complete linked chains with a single copy of each shared face."""

    def __init__(self, lines, closed, g):
        self.paths = np.array([path for path, _ in lines])
        self.iys = np.array([iy for _, iy in lines])
        blocks = self.paths.shape[1]
        n = len(g["bn"])
        self.grid = a = Chain(n, blocks, closed)
        self.ds = float(g["sgr_dist"])
        self.norm = [self.ds * w for w in (a.wc, a.wf)]
        self.index = []
        padded = np.any(np.asarray(g["ixminus"]) < 0)
        for face, pos in enumerate((a.x, a.y)):
            k = np.arange(len(pos))
            if face:
                block = np.minimum(k // n, blocks - 1)
                local = k - block * n + int(closed)
            else:
                cell = k - int(not closed)
                block = np.clip(cell // n, 0, blocks - 1)
                local = cell - block * n + int(padded)
            self.index.append((local, self.paths[:, block], self.iys[:, None]))

    def gather(self, x, face):
        k, i, j = self.index[face]
        return x[..., k, i, j]

    def mixing(self, x, parity):
        """Apply the weighted half derivative and its adjoint on distinct line samples."""
        norm = self.norm[parity]
        interleave = not self.grid.closed and not parity
        length = self.grid.n * (1 if self.grid.closed else 4 if interleave else 2)
        symbol = np.sqrt(
            2 * np.pi * abs(np.fft.fftfreq(length, self.ds / 2 if interleave else self.ds))
        )

        def half(y):
            if not self.grid.closed:
                if interleave:
                    faces = self.grid.extension(y)
                    pairs = jnp.stack((faces[..., :-1], y[..., 1:-1]), axis=-1)
                    y = jnp.concatenate((pairs.reshape(*y.shape[:-1], -1), faces[..., -1:]), -1)
                y = jnp.concatenate((y, y[..., -2:0:-1]), axis=-1)
            result = spectral(symbol, y)
            if interleave:
                return result[..., np.r_[0, 1 : 2 * self.grid.n : 2, 2 * self.grid.n]]
            return result[..., : len(norm)]

        y = half(x)
        rate = jax.linear_transpose(half, x)(norm * y)[0] / norm
        return rate, jnp.sum(norm * abs(y) ** 2)
