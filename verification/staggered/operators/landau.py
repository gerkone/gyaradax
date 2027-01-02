"""Finite-wavenumber gyroaveraged Landau pair form for a closed multi-species plasma."""

import ctypes as ct
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import csr_matrix

from gyaradax.operators.collisions import _collision_pairs
from gyaradax.operators.sbp_landau import _add_rows, _contract, _parity_blocks, _Rings

from ..core.velocity import midpoint_weights, unfold


def weights(nodes, x, radial):
    """Match a local quartic in the cell coordinate, reflecting across the cylindrical axis."""
    step = nodes[1] - nodes[0]
    t = (x - nodes[0]) / step
    n = len(nodes)
    lo = -n if radial else 0
    size = min(5, n - lo)
    centre = np.rint(t).astype(int)
    start = np.clip(centre - size // 2, lo, n - size)
    ix = start[:, None] + np.arange(size)
    a = (ix[:, None, :] - t[:, None, None]) ** np.arange(size)[:, None]
    rhs = np.broadcast_to(np.eye(size)[:, :2], (len(t), size, 2))
    basis = np.linalg.solve(a, rhs)
    idx = np.where(ix < 0, -1 - ix, ix)
    return idx, basis[:, :, 0], basis[:, :, 1] / step


def quartic(v, r, thermal, mass, gradient_scale, *, gauss):
    """Evaluate the same tensor polynomial and its two derivatives at each quadrature point."""
    if len(v) < 3 or len(r) < 2:
        raise ValueError("the invariant space requires three parallel and two radial samples")
    u = np.array([-1.0, 1.0]) / np.sqrt(3) if gauss else np.zeros(1)
    x, y, a, b = np.broadcast_arrays(
        v[:, None, None, None],
        r[None, :, None, None],
        u[None, None, :, None],
        u[None, None, None, :],
    )
    z = x + (v[1] - v[0]) * a / 2
    rho = y + r[0] * b
    measure = (
        mass[:, :, None, None]
        / len(u) ** 2
        * np.exp(((x - z) * (x + z) + (y - rho) * (y + rho)) / thermal**2)
        * rho
        / y
    )
    return polynomial(v, r, z.ravel(), rho.ravel(), thermal, measure.ravel(), gradient_scale)


def polynomial(v, r, z, rho, thermal, measure, gradient_scale):
    """Assemble local value and gradient maps on the same tensor-product support."""
    i, a, d = weights(v, z, False)
    j, b, e = weights(r, rho, True)
    cols = i[:, :, None] * len(r) + j[:, None, :]
    rows = np.arange(len(i) + 1) * cols.shape[1] * cols.shape[2]

    def product(x, y):
        data = x[:, :, None] * y[:, None, :]
        w = csr_matrix((data.ravel(), cols.ravel(), rows), shape=(len(i), len(v) * len(r)))
        w.sum_duplicates()
        w.eliminate_zeros()
        return w

    return _Rings(
        z,
        rho,
        thermal,
        measure,
        value=product(a, b),
        gradient=(product(d * gradient_scale, b), product(a, e * gradient_scale)),
    )


@cache
def _moments():
    """Load the ring integrals from a private temporary CPU build."""
    with TemporaryDirectory() as tmp:
        library = Path(tmp) / "rings.so"
        try:
            subprocess.run(
                [
                    "g++",
                    "-O3",
                    "-std=c++17",
                    "-fPIC",
                    "-shared",
                    str(Path(__file__).with_name("rings.cpp")),
                    "-o",
                    str(library),
                ],
                check=True,
                timeout=60,
            )
            kernel = ct.CDLL(str(library)).moments
        except (OSError, subprocess.SubprocessError, AttributeError) as exc:
            raise ValueError(f"Cannot build or load the Landau ring integral: {exc}") from exc
    ptr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    kernel.argtypes = [ct.c_int] * 3 + [ct.c_double] * 3 + [ptr] * 6
    kernel.restype = None
    return kernel


@cache
def angular(order):
    """Integrate the relative angle after analytic averaging of the common azimuth."""
    nodes, w = np.polynomial.legendre.leggauss(order)
    t = (1 + nodes) / 2
    theta = np.pi * t * t
    data = np.column_stack((np.cos(theta), np.sin(theta), w * t))
    return data, _moments()


def ring_tensor(a, b, tile, qa, qb, order):
    table, kernel = angular(order)
    omit = 32 * np.finfo(float).eps * max(a.thermal, b.thermal)
    n, m = len(a.v[tile]), len(b.v)
    tensor = np.zeros((n, m, 17))
    kernel(n, m, order, omit, qa, qb, a.v[tile], a.r[tile], b.v, b.r, table, tensor)
    return tensor


def local(side, coeff):
    dz, dr = side.gradient
    f = side.value
    a, b, c, d = coeff.T
    result = dz.T @ (dz.multiply(a[:, None]) + dr.multiply(b[:, None]))
    result += dr.T @ (dz.multiply(b[:, None]) + dr.multiply(c[:, None]))
    result += f.T @ f.multiply(d[:, None])
    return result.toarray()


def friction(side, coef):
    v, r = side.v, side.r
    pp, pr, rr = coef.T[:3]
    grad, rad = side.gradient
    f = side.value
    y = grad.T @ f.multiply((pp * v + pr * r)[:, None])
    y += rad.T @ f.multiply((pr * v + rr * r)[:, None])
    return y.toarray()


def pair(a, b, ma, mb, qa, qb, order, exchange):
    """Combine the two local blocks and the signed real mixed block."""
    aa = np.empty((len(a.v), 4))
    bb = np.zeros((len(b.v), 4))
    cross = np.zeros((a.value.shape[1], b.value.shape[1]))
    if exchange:
        ab = np.zeros_like(cross)
        ba = np.zeros_like(cross)
    left = (*a.gradient, a.value / ma)
    right = (*b.gradient, b.value / mb)
    for start in range(0, len(a.v), 64):
        part = slice(start, start + 64)
        tensor = ring_tensor(a, b, part, qa, qb, order)
        tensor *= a.weight[part, None, None] * b.weight[None, :, None]
        aa[part] = tensor[:, :, :4].sum(axis=1)
        bb += tensor[:, :, 4:8].sum(axis=0)
        for i, g in enumerate(left):
            values = sum(tensor[:, :, 8 + 3 * i + j] @ h for j, h in enumerate(right))
            _add_rows(cross, g[part], values)
        if exchange:
            k = tensor[:, :, 8:].reshape(*tensor.shape[:2], 3, 3)
            for i, g in enumerate(left):
                z = k[:, :, i, 0] * b.v + k[:, :, i, 1] * b.r
                _add_rows(ab, g[part], z @ b.value)
            z = sum(
                (k[:, :, 0, i] * a.v[part, None] + k[:, :, 1, i] * a.r[part, None]) @ g
                for i, g in enumerate(right)
            )
            _add_rows(ba, a.value[part], z)
    aa[:, 3] /= ma**2
    bb[:, 3] /= mb**2
    extra = (friction(a, aa), ab, -ba.T, -friction(b, bb)) if exchange else None
    return local(a, aa), local(b, bb), cross, extra


class Pairs:
    """Symmetric Coulomb strengths for evolved species only."""

    def __init__(self, p, order):
        if any(
            getattr(p.physics, "coll_bg_" + k) is not None
            for k in ("mas", "de", "tmp", "signz", "vthrat")
        ):
            raise ValueError("the closed model requires exactly the evolved species")
        if not (
            p.coll_mass_conserve and p.coll_en_scatter and p.coll_pitch_angle and p.coll_friction
        ):
            raise ValueError("closed box, full diffusion and matched drag required")
        if p.coll_mom_conservation or p.coll_ene_conservation:
            raise ValueError("additional model corrections are incompatible with full Landau")
        cols, _, rate = _collision_pairs(p)
        self.species = list(zip(*map(np.asarray, cols), strict=True))
        self.temps = np.array([s[2] for s in self.species])
        self.order = order
        self.entries = []
        for i, a in enumerate(self.species):
            m, z, t, d, vth = a
            if (
                not min(m, t, d) > 0
                or not abs(z) > 0
                or not np.isclose(vth, np.sqrt(t / m), rtol=1.0e-12, atol=0.0)
            ):
                raise ValueError("expected positive Maxwellian temperature and consistent speeds")
            for j in range(i, len(self.species)):
                b = self.species[j]
                ab = float(rate(a, b)[0]) * np.sqrt(2) * t * t / b[3]
                ba = float(rate(b, a)[0]) * np.sqrt(2) * b[2] ** 2 / d
                if not (np.isclose(ab, ba, rtol=2e-13, atol=0.0) and np.isfinite(ab) and ab >= 0):
                    raise ValueError("invalid or nonreciprocal Coulomb strength")
                self.entries.append((i, j, ab / (2 if i == j else 1)))

    def matrix(self, v, r, volume, k_over_b):
        """Assemble the stiffness on z=h/F with the velocity measure at one s sample."""
        if (
            len(r) < 2
            or len(v) < 3
            or not np.allclose(v, -v[::-1])
            or not np.allclose(np.diff(v), v[1] - v[0])
            or not np.allclose(r, (1 + 2 * np.arange(len(r))) * r[0])
            or not np.all(volume > 0)
        ):
            raise ValueError("expected positive midpoint weights on a uniform speed grid")
        count = volume.size
        width = count * len(self.species)
        result = np.zeros((width, width))
        transfer = np.zeros_like(result)
        nodes = []
        for m, z, t, d, _ in self.species:
            speed = np.sqrt(2 * t / m)
            nodes.append(
                [
                    quartic(v * speed, r * speed, speed, d * volume, 1 / m, gauss=q)
                    for q in (False, True)
                ]
            )
        for i, j, scale in self.entries:
            ma, za = self.species[i][:2]
            mb, zb = self.species[j][:2]
            qa = k_over_b * ma / (np.sqrt(2) * za)
            qb = k_over_b * mb / (np.sqrt(2) * zb)
            a, b = slice(count * i, count * (i + 1)), slice(count * j, count * (j + 1))
            va, vb = nodes[i][0].thermal, nodes[j][0].thermal
            orders = [va > vb] if va != vb or i == j else [False, True]
            ta, tb = self.temps[i], self.temps[j]
            delta = 1 / tb - 1 / ta
            for first in orders:
                aa, bb, ab, extra = pair(
                    nodes[i][int(first)],
                    nodes[j][int(not first)],
                    ma,
                    mb,
                    qa,
                    qb,
                    self.order,
                    ta != tb,
                )
                factor = scale / len(orders)
                indices = [(a, a), (a, b), (b, a), (b, b)]
                for ix, block in zip(indices, (aa, -ab, -ab.T, bb), strict=True):
                    result[ix] += factor * block
                if extra is not None:
                    for ix, block in zip(indices, extra, strict=True):
                        transfer[ix] += delta * factor * block
        return (result + result.T) / 2 + transfer


def interpolate_nodes(matrix, limit, species, tolerance=0.005):
    """Bisect in squared wavenumber until the midpoint defect resolves each species pair."""

    def norms(a):
        size = len(a) // species
        return np.linalg.norm(a.reshape(species, size, species, size), axis=(1, 3))

    def refine(x, a, y, b):
        mid = (x + y) / 2
        if not x < mid < y:
            raise ValueError("unresolved Landau interpolation interval")
        exact = matrix(mid)
        scale = np.sqrt(norms(exact).diagonal())
        if np.any(norms((a + b) / 2 - exact) > tolerance * np.outer(scale, scale)):
            yield from refine(x, a, mid, exact)
            yield from refine(mid, exact, y, b)
        else:
            yield y, b

    zero = matrix(0.0)
    yield 0.0, zero
    if limit > 0:
        yield from refine(0.0, zero, limit, matrix(limit))


def tiles(indices):
    """Pack equal node indices together so one matrix serves a tile of mode columns."""
    order = np.argsort(indices)
    nodes, sizes = np.unique(indices, return_counts=True)
    width = min(32, int(sizes.max()))
    counts = (sizes + width - 1) // width
    padding = counts * width - sizes
    gaps = np.cumsum(padding) - padding
    slots = np.empty_like(order)
    slots[order] = np.arange(len(order)) + np.repeat(gaps, sizes)
    modes = np.zeros(counts.sum() * width, dtype=np.int32)
    modes[slots] = np.arange(len(order)) % (len(order) // 2)
    return np.repeat(nodes, counts), modes.reshape(-1, width), slots.reshape(2, -1)


@jax.jit
def contract(blocks, u, nodes, modes, slots, fraction):
    """Apply the two endpoint forms without expanding matrices over modes."""

    def tile(args):
        node, columns = args
        return _contract(blocks[node], u[..., columns])

    values = jax.lax.map(tile, (nodes, modes))
    values = values.transpose(1, 0, 2).reshape(len(u), -1)
    return values[..., slots[0]] * (1 - fraction) + values[..., slots[1]] * fraction


class Table:
    """Forms of one velocity parity at adaptive knots of squared perpendicular wavenumber."""

    def __init__(self, blocks, families, metric, x, y, scale):
        self.blocks = jnp.asarray(np.stack(blocks))
        self.families = families
        self.metric, self.x, self.y = metric, x, y
        self.scale = jnp.asarray(scale)

    def schedule(self):
        """Group modes at trace time using the two bounding knots at each field strength."""
        left, right, fraction = [], [], []
        for (start, knots), metric in zip(self.families, self.metric, strict=True):
            q = squared(metric, self.x, self.y).ravel()
            hi = np.searchsorted(knots, q).clip(max=len(knots) - 1)
            lo = np.maximum(0, hi - 1)
            left.append(start + lo)
            right.append(start + hi)
            span = knots[hi] - knots[lo]
            fraction.append((q - knots[lo]) / np.where(span > 0, span, 1))
        return tiles(np.concatenate(left + right)), np.clip(np.concatenate(fraction), 0, 1)

    def apply(self, u):
        """Apply the form to h/F with velocity flattened first and (s, kx, ky) last."""
        schedule, alpha = self.schedule()
        result = contract(self.blocks, u.reshape(-1, alpha.size), *schedule, alpha)
        return result.reshape(u.shape) * self.scale[:, None, None]

    def dense(self):
        """Return every local matrix with (s, kx, ky) first. For small checks only."""
        n = self.blocks.shape[-1]
        shape = (n, len(self.metric), len(self.x), self.y.size)

        def column(e):
            return self.apply(jnp.broadcast_to(e[:, None, None, None], shape))

        return jax.vmap(column)(jnp.eye(n)).transpose(2, 3, 4, 1, 0)


def squared(metric, x, y):
    yy, xy, xx = metric
    return yy * y * y + 2 * xy * x * y + xx * x * x


class Landau:
    """Precompute the local gyroaveraged pair form of each parity on its own grid."""

    def __init__(self, p, order=32):
        self.pairs = Pairs(p, order)

    def table(self, g, grid, which, *, workers=1):
        v, mu, b, w, f = (np.asarray(g[k]) for k in ("vpgr", "mugr", "bn", "intvp", "ffun"))
        fm = np.asarray(unfold(grid.fm, 1, len(v))).reshape(-1, len(v), len(mu), len(b))[0]
        # the pair form samples local densities, so it keeps the cell volumes
        volume = fm * w[:, None, None] * midpoint_weights(mu)[:, None] * b
        x, y = np.asarray(g["kxrh"])[:, None], np.asarray(g["krho"])[None, :]
        metric = np.asarray(g["little_g"]) / b[:, None] ** 2
        temperature = np.repeat(self.pairs.temps, len(v) * len(mu))
        pairs = np.tile(np.repeat(grid.pairs, len(mu)), len(self.pairs.temps))[:, None]

        def restrict(a):
            # order by increasing speed, with rows that count both signs
            a = _parity_blocks(a, len(v), len(mu))[which]
            shape = len(self.pairs.temps), len(grid.pairs), len(mu)
            order = np.arange(len(a)).reshape(shape)[:, ::-1].ravel()
            return pairs * a[np.ix_(order, order)]

        def family(field):
            rows = np.flatnonzero(b == field)
            radius = np.sqrt(2 * mu * field)
            limit = max(squared(metric[s], x, y).max() for s in rows)

            def matrix(q):
                a = self.pairs.matrix(v, radius, volume[:, :, rows[0]], np.sqrt(q))
                return temperature[:, None] * a

            return [
                (q, restrict(a))
                for q, a in interpolate_nodes(matrix, limit, len(self.pairs.species))
            ]

        angular(self.pairs.order)
        fields = np.unique(b)
        blocks, families = [], {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for field, values in zip(fields, pool.map(family, fields), strict=True):
                knots, matrices = zip(*values, strict=True)
                families[field] = len(blocks), np.asarray(knots)
                blocks.extend(matrices)
        return Table(
            blocks,
            [families[field] for field in b],
            metric,
            x,
            y,
            1 / (b * abs(f)),
        )
