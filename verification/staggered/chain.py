"""Parity grids on reciprocal chains, with boundary work only at physical ends."""

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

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
            self.trace = np.zeros((0, n))
            self.ends = np.zeros((0, n))
            theta = 2 * np.pi * np.fft.fftfreq(n)
            phase = np.exp(0.5j * theta)
            fft = np.fft.fft(np.eye(n), axis=0)
            self.q = np.fft.ifft((1j * theta * phase)[:, None] * fft, axis=0).real
            if n % 2 == 0:
                phase[n // 2] = 1
            self.shift = np.fft.ifft(phase[:, None] * fft, axis=0).real
        else:
            edge = np.array([433, 285, 451, 367]) / 384
            dual = np.array([397, 1449, 999, 1187]) / 1152
            self.wc = np.r_[edge, np.ones(n - 8), edge[::-1]]
            self.wf = np.r_[dual, np.ones(n - 7), dual[::-1]]
            tr = np.r_[np.array([15, -10, 3]) / 8, np.zeros(n - 3)]
            self.trace = np.stack((tr, tr[::-1]))
            self.ends = np.eye(n + 1)[[0, -1]]
            self.shift = interpolate(self.x, self.y)
            q = sum(a * np.eye(n + 1, n, k) for k, a in enumerate([1, -27, 27, -1], -2)) / 24
            q[:4, :4] = (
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
            q[-4:, -4:] = -q[:4, :4][::-1, ::-1]
            self.q = q
        self.sign = np.diag([] if self.closed else [-1, 1])
        self.gradient = self.q / self.wf[:, None]
        self.divergence = (self.trace.T @ self.sign @ self.ends - self.q.T) / self.wc[:, None]

    def check(self):
        """Check both maps, including dimensions, constant kernels and boundary flux."""
        err = []
        for i in range(1 if self.closed else 3):
            for x, y, d in ((self.x, self.y, self.gradient), (self.y, self.x, self.divergence)):
                err.append(
                    np.max(abs(d @ (x / self.n) ** i - i / self.n * (y / self.n) ** max(0, i - 1)))
                )
        flux = self.trace.T @ self.sign @ self.ends
        defect = self.wc[:, None] * self.divergence + (self.wf[:, None] * self.gradient).T - flux
        return {
            "balance": np.max(abs(defect)),
            "moments": max(err),
            "rank": int(np.linalg.matrix_rank(self.gradient)),
            "divergence_rank": int(np.linalg.matrix_rank(self.divergence)),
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
    """Streaming and mirror terms for a whole chain in the two parity spaces."""

    def __init__(self, path, iy, closed, c, f, p, g):
        self.path, self.iy = path, iy
        self.shape = c.mass.shape[:-3]
        self.pair = energy.parities(self.shape)
        n = len(g["bn"])
        self.grid = a = Chain(n, len(path), closed)
        self.ds = float(c.pre.grid.sgr_dist)
        self.norm = [self.ds * w[:, None] for w in (a.wc, a.wf)]
        self.index = []
        self.rows = []
        for face, pos in enumerate((a.x, a.y)):
            k = np.arange(len(pos))
            block = np.minimum(k // n, len(path) - 1)
            if face and closed:
                block = k // n
                k = k + 1
            self.index.append((k - block * n, np.asarray(path)[block], iy))
            self.rows.append(np.ravel_multi_index((block, k - block * n), (len(path), n + face)))
        self.scale = [self.local(t.mass * t.fm, i) for i, t in enumerate((c, f))]
        self.current = self.local(f.current, 1)
        self.ends = []
        if not closed:
            v = self.local(-f.pre.species.upar, 1)
            j = self.local(np.sqrt(f.weight), 1)
            maps = _mode_response(f.pre, p, np.asarray(f.mass), np.asarray(f.fz))
            for k, sign in ((0, 1), (-1, -1)):
                ix = path[k]
                left, right = maps(ix, iy)[-2:]
                ratio = None
                if p.nlapar:
                    fields = f.pre.fields
                    k2 = np.asarray(fields.kperp_sq).reshape(np.shape(fields.apar_diag))
                    ratio = (k2 / np.asarray(fields.apar_diag))[..., ix, iy].reshape(-1)[k]
                self.ends.append(
                    energy.Boundary(self.pair, left[k], right[k], ratio, v[k], j[k], sign)
                )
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
        return x[..., s, k, y].reshape(-1, len(s)).T

    def velocity_map(self, d, x):
        return (d @ x.reshape(len(x), -1, d.shape[1], self.shape[-1])).reshape(len(x), -1)

    def stream(self, e, o):
        """Return weak rates on centres and faces, and the outward energy flux."""
        a = self.grid
        even = a.q.T @ (self.current * o)
        odd = -self.current * (a.q @ e)
        if self.mirror:
            m = self.norm[1] * self.jf
            odd += m * (a.shift @ (self.turn * self.velocity_map(self.dv, self.jc * e)))
            even -= self.jc * self.velocity_map(self.dv.T, self.turn * (a.shift.T @ (m * o)))
        loss = 0.0
        for t, r, end in zip(a.trace, a.ends, self.ends, strict=True):
            de, do, power = end.penalty(t @ e, r @ o)
            even += t[:, None] * de
            odd += r[:, None] * do
            loss += power
        return (even, odd), loss

    def rates(self, weak):
        return tuple(v / (h * s) for v, h, s in zip(weak, self.norm, self.scale, strict=True))
