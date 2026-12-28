"""Parity grids on reciprocal chains, with boundary work only at physical ends."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.fft import dst, next_fast_len
from scipy.special import binom

from gyaradax.operators.sbp_parallel import _mode_response

from . import energy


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
    return np.asarray(jax.jit(apply)(jnp.eye(n)))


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
    result = jnp.fft.ifft(symbol[:, None] * jnp.fft.fft(x, axis=0), axis=0)
    return result if jnp.iscomplexobj(x) else result.real


def _transpose(apply, n, x):
    centres = jax.ShapeDtypeStruct((n, x.shape[1]), x.dtype)
    return jax.linear_transpose(apply, centres)(x)[0]


def _cubic(x):
    return (9 * (x[1:-2] + x[2:-1]) - (x[:-3] + x[3:])) / 16


@dataclass
class Chain:
    """One staggered SBP pair with one odd degree of freedom per distinct face."""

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
            self.one_sided = interpolate(self.x[:4], self.y[:2])
            self.closure = (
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
            j = np.arange(n - 3)
            self.outlet = (1 / (j + 2) + 1 / (n - j - 2))[:, None] / 128
            self.corner = 0.037

    def _extend(self, x):
        """Apply the nonlocal part of the open derivative, zero on quadratics."""
        u = jnp.diff(x, n=3, axis=0)
        rows = self.n - 2
        pad = jnp.zeros((self.length - len(u), u.shape[1]), u.dtype)
        y = _spectral(self.symbol, jnp.concatenate((u, pad)))[:rows]
        v = self.outlet * u
        y = y.at[:-1].add(v).at[1:].add(-v)
        y = y.at[0].add(self.corner * u[0]).at[-1].add(-self.corner * u[-1])
        return -jnp.diff(jnp.pad(y, ((3, 3), (0, 0))), n=3, axis=0)

    def q(self, x):
        """Apply the weak centre derivative at distinct faces."""
        if self.closed:
            return _spectral(self.symbol, x)

        def edge(v):
            # the fourth row retains the outermost interior tap
            return (self.closure @ v[:4]).at[3].add(-v[4] / 24)

        x = jnp.asarray(x)
        v = x[2:-2]
        interior = (v[:-3] - v[3:] + 27 * (v[2:-1] - v[1:-2])) / 24
        local = jnp.concatenate((edge(x), interior, -edge(x[::-1])[::-1]))
        return local + self._extend(x)

    def qt(self, x):
        if self.closed:
            return _spectral(self.symbol.conj(), x)
        return _transpose(self.q, self.n, x)

    def cubic(self, x):
        """Interpolate to right faces on cycles and both endpoints on open paths."""
        if self.closed:
            return _cubic(jnp.concatenate((x[-1:], x, x[:2])))
        left = self.one_sided @ x[:4]
        right = self.one_sided @ x[:-5:-1]
        return jnp.concatenate((left, _cubic(x), right[::-1]))

    def shift(self, x):
        return _spectral(self.phase, x) if self.closed else self.cubic(x)

    def shift_t(self, x):
        if self.closed:
            return _spectral(self.phase.conj(), x)
        return _transpose(self.cubic, self.n, x)

    def traces(self, e, o):
        """Pair the extrapolated centre values with the physical end faces."""
        if self.closed:
            return ()
        return ((self.trace @ e[:3], o[0]), (self.trace @ e[:-4:-1], o[-1]))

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

    States have shape (line, node, velocity). Only the ends and mode indices differ by line.
    """

    def __init__(self, lines, closed, c, f, p, g):
        self.paths = np.array([path for path, _ in lines])
        self.iys = np.array([iy for _, iy in lines])
        blocks = self.paths.shape[1]
        self.shape = c.mass.shape[:-3]
        self.pair = energy.parities(self.shape)
        n = len(g["bn"])
        self.grid = a = Chain(n, blocks, closed)
        self.ds = float(c.pre.grid.sgr_dist)
        self.norm = [self.ds * w[:, None] for w in (a.wc, a.wf)]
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
        self.ends = []
        if not closed:
            v = self.local(-f.pre.species.upar, 1)
            j = self.local(np.sqrt(f.weight), 1)
            maps = _mode_response(f.pre, p, np.asarray(f.mass), np.asarray(f.fz))
            ratio = None
            if p.nlapar:
                fields = f.pre.fields
                diag = np.asarray(fields.apar_diag)
                ratio = np.asarray(fields.kperp_sq).reshape(diag.shape) / diag
                ratio = ratio.reshape(-1, *diag.shape[-3:])[0]
            for k, sign in ((0, 1), (-1, -1)):
                modes = list(zip(self.paths[:, k], self.iys, strict=True))
                columns, rows = (
                    np.stack(x)
                    for x in zip(*((m[k] for m in maps(*mode)[-2:]) for mode in modes), strict=True)
                )
                skin = None if ratio is None else ratio[k][self.paths[:, k], self.iys]
                self.ends.append(energy.Boundary(self.pair, columns, rows, skin, v[k], j[k], sign))
        self.mirror = np.any(np.asarray(c.pre.species.utrap))
        if self.mirror:
            self.jc = self.local(np.sqrt(c.weight), 0)
            self.jf = self.local(np.sqrt(f.weight), 1)
            self.turn = self.local(c.pre.species.utrap, 0)
            nv = self.shape[-2]
            theta = np.fft.fftfreq(2 * nv) * 2 * np.pi
            theta[nv] = 0
            x = np.eye(nv)
            d = np.fft.ifft(
                1j * theta[:, None] * np.fft.fft(np.vstack((x, x[::-1])), axis=0), axis=0
            ).real[:nv]
            u = np.asarray(g["vpgr"])
            j = np.exp(-0.5 * u * u)
            d = d / float(g["dvp"]) + np.diag(u)
            self.dv = d - np.outer(d @ j, j) / np.dot(j, j)

    def local(self, x, face):
        """Broadcast a velocity tensor to distinct chain nodes."""
        k, _, _ = self.index[face]
        v = np.broadcast_to(np.asarray(x), (*self.shape, x.shape[-3], 1, 1))
        return v.reshape(-1, x.shape[-3]).T[k]

    def gather(self, x, face):
        s, k, y = self.index[face]
        return jnp.moveaxis(x[..., s, k, y].reshape(-1, *k.shape), 0, -1)

    def velocity_map(self, d, x):
        return (d @ x.reshape(len(x), -1, d.shape[1], self.shape[-1])).reshape(len(x), -1)

    def stream(self, e, o):
        """Return weak rates on centres and faces, and the outward energy flux of each line."""
        return jax.vmap(self._stream)(e, o, [end.modes for end in self.ends])

    def _stream(self, e, o, modes):
        a = self.grid
        even = a.qt(self.current * o)
        odd = -self.current * a.q(e)
        if self.mirror:
            m = self.norm[1] * self.jf
            odd += m * a.shift(self.turn * self.velocity_map(self.dv, self.jc * e))
            even -= self.jc * self.velocity_map(self.dv.T, self.turn * a.shift_t(m * o))
        loss = 0.0
        ends = zip(self.ends, modes, a.traces(e, o), strict=True)
        for i, (end, mode, (ec, of)) in enumerate(ends):
            de, do, power = end.penalty(mode, ec, of)
            side = slice(-3, None) if i else slice(3)
            trace = a.trace[::-1] if i else a.trace
            even = even.at[side].add(trace[:, None] * de)
            odd = odd.at[-1 if i else 0].add(do)
            loss += power
        return (even, odd), loss

    def rates(self, weak):
        return tuple(v / (h * s) for v, h, s in zip(weak, self.norm, self.scale, strict=True))
