"""Parity grids on reciprocal chains, with boundary work only at physical ends."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.fft import dst, next_fast_len
from scipy.special import binom


def chains(g):
    """Cover open paths and cycles exactly once, validating both directions."""
    plus, minus = map(np.asarray, (g["ixplus"], g["ixminus"]))
    if plus.ndim != 2 or plus.shape != minus.shape:
        raise ValueError("Invalid link tables")
    for links, back in ((plus, minus), (minus, plus)):
        i, j = np.nonzero(links >= 0)
        if np.any(links >= len(plus)) or np.any(back[links[i, j], j] != i):
            raise ValueError("Nonreciprocal field-line links")
    remaining = set(np.ndindex(plus.shape))
    for closed in (False, True):
        for start, iy in np.ndindex(plus.shape):
            if (start, iy) not in remaining or (not closed and minus[start, iy] >= 0):
                continue
            path = []
            ix = start
            while ix >= 0 and (ix, iy) in remaining:
                remaining.remove((ix, iy))
                path.append(ix)
                ix = int(plus[ix, iy])
            if (closed and ix != start) or (not closed and ix >= 0):
                raise ValueError("Invalid chain termination")
            yield path, iy, closed


def interpolate(nodes, targets):
    """Local cubic interpolation, using one-sided rows near open ends."""
    nodes, targets = np.asarray(nodes), np.asarray(targets)
    index = np.clip(np.searchsorted(nodes, targets) - 2, 0, len(nodes) - 4)
    cols = index[:, None] + np.arange(4)
    support = nodes[cols]
    matrix = np.zeros((len(targets), len(nodes)))
    for i in range(4):
        other = np.delete(support, i, axis=1)
        matrix[np.arange(len(targets)), cols[:, i]] = np.prod(
            (targets[:, None] - other) / (support[:, i, None] - other), axis=1
        )
    return matrix


def dense(apply, n):
    """Return the matrix of a linear map along the last axis."""
    return np.asarray(jax.jit(apply)(jnp.eye(n))).T


class Band:
    """Apply a banded real matrix along one axis as a sum of shifted copies."""

    def __init__(self, matrix, axis=-1):
        self.axis = axis
        self.size, columns = matrix.shape
        rows, cols = np.nonzero(matrix)
        self.offsets = np.unique(cols - rows)
        self.pad = max(0, -self.offsets.min()), max(0, self.offsets.max() + self.size - columns)
        self.taps = []
        for d in self.offsets:
            i = np.arange(self.size)
            inside = (i + d >= 0) & (i + d < columns)
            taps = np.where(inside, matrix[i, np.clip(i + d, 0, columns - 1)], 0)
            self.taps.append(taps.reshape(-1, *(1,) * (-axis - 1)))

    def __call__(self, x):
        widths = [(0, 0)] * x.ndim
        widths[self.axis] = self.pad
        x = jnp.pad(x, widths)
        starts = self.pad[0] + self.offsets
        return sum(
            c * jax.lax.slice_in_dim(x, i, i + self.size, axis=self.axis)
            for c, i in zip(self.taps, starts, strict=True)
        )


def real_product(matrix, x):
    """Multiply by a real matrix from the left without complex arithmetic."""
    if not jnp.iscomplexobj(x):
        return matrix @ x
    return jax.lax.complex(matrix @ x.real, matrix @ x.imag)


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


def _spectral(symbol, x):
    result = jnp.fft.ifft(symbol * jnp.fft.fft(x))
    return result if jnp.iscomplexobj(x) else result.real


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
            self.phase = np.exp(0.5j * theta)
            self.symbol = 1j * theta * self.phase
            if n % 2 == 0:
                self.symbol[n // 2] = -np.pi
                self.phase[n // 2] = 1
        else:
            edge = np.array([433, 285, 451, 367]) / 384
            dual = np.array([397, 1449, 999, 1187]) / 1152
            self.wc = np.r_[edge, np.ones(n - 8), edge[::-1]]
            self.wf = np.r_[dual, np.ones(n - 7), dual[::-1]]
            self.trace = np.array([15, -10, 3]) / 8
            closure = (
                np.array(
                    [
                        [-101591, 161853, -66573, 6311],
                        [-161067, 135441, 38439, -12813],
                        [5187, -135441, 135441, -5187],
                        [-1729, 10947, -164907, 161449],
                    ]
                )
                / 138240
            )
            # periodic padding separates the two ends of the convolution
            self.length = next_fast_len(2 * n)
            w = dispersion_weights(n)
            kernel = np.zeros(self.length)
            kernel[: n - 2] = np.r_[w[0], -w[: n - 3]]
            kernel[-(n - 4) :] = w[n - 4 : 0 : -1]
            self.symbol = np.fft.fft(kernel)
            gradient = np.zeros((n + 1, n))
            for offset, tap in zip(range(-2, 2), (1, -27, 27, -1), strict=True):
                gradient += tap / 24 * np.eye(n + 1, n, offset)
            # the fourth row retains the outermost interior tap
            gradient[:4, :4], gradient[:3, 4:] = closure, 0
            gradient[-4:] = -gradient[3::-1, ::-1]
            third = np.diff(np.eye(n), n=3, axis=0)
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
            cubic = interpolate(self.x, self.y)
            self.local, self.third, self.back, self.half = (
                (Band(m), Band(m.T)) for m in (gradient, third, back, cubic)
            )

    def _nonlocal(self, x, transposed):
        """Convolve the third differences with zero padding."""
        first, last = (self.back, self.third) if transposed else (self.third, self.back)
        symbol = self.symbol.conj() if transposed else self.symbol
        u = first[transposed](x)
        u = jnp.pad(u, [(0, 0)] * (u.ndim - 1) + [(0, self.length - u.shape[-1])])
        return last[transposed](_spectral(symbol, u)[..., : self.n - 2 - transposed])

    def q(self, x):
        """Apply the weak centre derivative at distinct faces."""
        if self.closed:
            return _spectral(self.symbol, x)
        return self.local[0](x) + self._nonlocal(x, False)

    def qt(self, x):
        if self.closed:
            return _spectral(self.symbol.conj(), x)
        return self.local[1](x) + self._nonlocal(x, True)

    def shift(self, x):
        return _spectral(self.phase, x) if self.closed else self.half[0](x)

    def shift_t(self, x):
        return _spectral(self.phase.conj(), x) if self.closed else self.half[1](x)

    def absolute(self, x, face):
        """Apply the positive line derivative, from an even extension about the ends if open."""
        n = self.n
        theta = 2 * np.pi * np.fft.fftfreq(n if self.closed else 2 * n)
        if self.closed:
            return _spectral(abs(theta), x)
        tail = x[..., 1:-1] if face else x
        full = jnp.concatenate((x, tail[..., ::-1]), axis=-1)
        result = _spectral(2 * abs(np.sin(theta / 2)), full)[..., : n + face]
        if face:
            # the extension counts each end face once
            result *= np.r_[0.5, np.ones(n - 1), 0.5]
        return result

    def traces(self, e, o):
        """Pair the extrapolated centre values with the physical end faces."""
        if self.closed:
            return ()
        return ((e[..., :3] @ self.trace, o[..., 0]), (e[..., :-4:-1] @ self.trace, o[..., -1]))

    def check(self):
        """Check both maps, including dimensions, constant kernels and boundary flux."""
        flux = np.zeros((self.n, len(self.y)))
        if not self.closed:
            flux[:3, 0] = -self.trace
            flux[-3:, -1] = self.trace[::-1]
        gradient = dense(self.q, self.n) / self.wf[:, None]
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


def _shared_metric(g, ends):
    """Average two representations of the same metric after pulling back the shear."""
    kx, ky, plus = map(np.asarray, (g["kxrh"], g["krho"], g["ixplus"]))
    i, y = np.nonzero((plus >= 0) & (ky[None, :] != 0))
    if not len(i):
        return ends
    delta = (kx[plus[i, y]] - kx[i]) / ky[y]
    if not np.allclose(delta, delta[0], rtol=1e-12, atol=1e-14):
        raise ValueError("Incompatible shear jumps")
    transform = np.array([[1.0, 0.0], [delta[0], 1.0]])
    inverse = np.linalg.inv(transform)
    left, right = ends[:, [0, 1, 1, 2]].reshape(2, 2, 2)
    joined = (right + transform.T @ left @ transform) / 2
    return np.stack((inverse.T @ joined @ inverse, joined))[:, [0, 0, 1], [0, 1, 1]]


def face_geometry(g):
    """Sample each turn separately so shear never wraps at fixed radial index."""
    n = len(g["bn"])
    out = dict(g)
    u = interpolate(np.arange(n) + 0.5, np.arange(n + 1))
    for name in ("ints", "sgrid", "efun", "dfun", "gfun", "hfun", "bt_frac", "rfun"):
        if g.get(name) is not None and np.ndim(g[name]) and len(g[name]) == n:
            out[name] = jnp.asarray(np.tensordot(u, np.asarray(g[name]), axes=1))
    f, b = np.asarray(g["ffun"]), np.asarray(g["bn"])
    a, c, d = np.asarray(g["little_g"]).T
    if np.any(f * f[0] <= 0) or np.any(b <= 0) or np.any(d <= 0) or np.any(a * d <= c * c):
        raise ValueError("Invalid equilibrium or perpendicular metric")
    tilt = u @ (c / d)
    diag = np.exp(u @ np.log(d))
    schur = np.exp(u @ np.log(a - c * c / d))
    for name, value in (
        ("bn", np.exp(u @ np.log(b))),
        ("ffun", np.sign(f[0]) * np.exp(u @ np.log(abs(f)))),
        ("little_g", np.stack((schur + diag * tilt**2, diag * tilt, diag), axis=1)),
    ):
        if "face_" + name in g:
            ends = np.asarray(g["face_" + name])
            value[[0, -1]] = _shared_metric(g, ends) if name == "little_g" else ends.mean(axis=0)
        elif np.all(np.asarray(g["ixplus"]) == np.arange(len(g["kxrh"]))[:, None]):
            value[[0, -1]] = value[[0, -1]].mean(axis=0)
        out[name] = jnp.asarray(value)
    return out


class Transport:
    """Streaming and mirror terms for chains of equal length in the two parity spaces.

    States have shape (velocity, line, node). Only the ends and mode indices differ by line.
    """

    def __init__(self, lines, closed, c, f, g):
        self.paths = np.array([path for path, _ in lines])
        self.iys = np.array([iy for _, iy in lines])
        blocks = self.paths.shape[1]
        self.shape = c.mass.shape[:-3]
        n = len(g["bn"])
        self.grid = a = Chain(n, blocks, closed)
        self.ds = float(c.pre.grid.sgr_dist)
        self.norm = [self.ds * w for w in (a.wc, a.wf)]
        self.index = []
        self.rows = []
        for face, pos in enumerate((a.x, a.y)):
            k = np.arange(len(pos))
            block = np.minimum(k // n, blocks - 1)
            if face and closed:
                block = k // n
                k = k + 1
            self.index.append((k - block * n, self.paths[:, block], self.iys[:, None]))
            self.rows.append(np.ravel_multi_index((block, k - block * n), (blocks, n + face)))
        self.scale = [self.local(t.mass * t.fm, i) for i, t in enumerate((c, f))]
        self.current = self.local(f.current, 1)
        self.mirror = np.any(np.asarray(c.pre.species.utrap))
        if self.mirror:
            self.jc = self.local(np.sqrt(c.weight), 0)
            self.jf = self.local(np.sqrt(f.weight), 1)
            self.turn = self.local(c.pre.species.utrap, 0)
            nv = c.nv
            theta = np.fft.fftfreq(2 * nv) * 2 * np.pi
            theta[nv] = 0
            x = np.eye(nv)
            d = np.fft.ifft(
                1j * theta[:, None] * np.fft.fft(np.vstack((x, x[::-1])), axis=0), axis=0
            ).real[:nv]
            u = float(g["dvp"]) * (np.arange(nv) - (nv - 1) / 2)
            j = np.exp(-0.5 * u * u)
            d = d / float(g["dvp"]) + np.diag(u)
            d -= np.outer(d @ j, j) / np.dot(j, j)
            # the map from even to odd values, both scaled by the root of the paired weights
            rows, root = d[nv // 2 :], np.sqrt(c.pairs)
            mirror = np.where(c.pairs == 2, rows[:, ::-1][:, nv // 2 :], 0)
            self.dv = root[:, None] * (rows[:, nv // 2 :] + mirror) / root

    def local(self, x, face):
        """Broadcast a velocity tensor to distinct chain nodes."""
        k, _, _ = self.index[face]
        v = np.broadcast_to(np.asarray(x), (*self.shape, x.shape[-3], 1, 1))
        return v.reshape(-1, 1, x.shape[-3])[..., k]

    def gather(self, x, face):
        s, k, y = self.index[face]
        return x[..., s, k, y].reshape(-1, *k.shape)

    def velocity_map(self, d, x):
        columns = x.reshape(*self.shape[:-2], d.shape[1], -1)
        return real_product(d, columns).reshape(x.shape)

    def interior(self, e, o):
        """Return the weak streaming and mirror rates without the loss at open ends."""
        a = self.grid
        even = a.qt(self.current * o)
        odd = -self.current * a.q(e)
        if self.mirror:
            m = self.norm[1] * self.jf
            odd += m * a.shift(self.turn * self.velocity_map(self.dv, self.jc * e))
            even -= self.jc * self.velocity_map(self.dv.T, self.turn * a.shift_t(m * o))
        return even, odd

    def rates(self, weak):
        return tuple(v / (h * s) for v, h, s in zip(weak, self.norm, self.scale, strict=True))
