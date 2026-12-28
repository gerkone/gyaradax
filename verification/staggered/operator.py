"""CPU reference for coupled gyrokinetic evolution on staggered open and closed chains."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.backends.jax.spectral import _nl_v_chunks, _pack_full_z2z, _z2z_inputs
from gyaradax.diagnostics.diag import ModeData, mode_residuals
from gyaradax.operators.collisions import collision_term
from gyaradax.operators.poisson import parallel_moment, phi_from_moment
from gyaradax.operators.sbp_parallel import _paired_velocity

from . import energy
from .chain import Band, Transport, chains, face_geometry, interpolate
from .closure import Closure
from .grid import Grid, corrected_weights, unfold


def _apply(matrix, x):
    return jnp.einsum("ab,...bxy->...axy", matrix, x)


def _scatter(values, shape, slots):
    flat = jnp.concatenate([v.reshape(*shape, -1) for v in values], axis=-1)
    return flat[..., slots]


def _centre_to_face(a):
    """Match the constant and linear moments of the interpolation and its SBP adjoint."""
    if a.closed:

        def periodic(x):
            x = jnp.concatenate((x[..., -1:], x, x[..., :2]), axis=-1)
            return (9 * (x[..., 1:-2] + x[..., 2:-1]) - (x[..., :-3] + x[..., 3:])) / 16

        return periodic

    # the first four face weights affect five columns, including the regular stencil tail
    x, y = a.x[:5], a.y[:7]
    cubic = interpolate(a.x[:8], y)[:, :5]
    wc, wf = a.wc[:5].copy(), a.wf[:7].copy()
    wc[4:] = wf[4:] = 1
    centres = np.column_stack((np.ones_like(x), x))
    faces = np.column_stack((np.ones_like(y), y))
    defect = wc[:, None] * centres - cubic.T @ (wf[:, None] * faces)
    u = faces[:4]
    correction = u @ np.linalg.solve(u.T @ (wf[:4, None] * u), defect.T)
    matrix = interpolate(a.x, a.y)
    matrix[:4, :5] += correction
    matrix[-4:, -5:] += correction[::-1, ::-1]
    return Band(matrix)


class Products:
    """Weak perpendicular products on the planes of one grid.

    Modes with different end weights interact through a symmetric form of all three legs. It needs
    the open and the linked part of each leg separately on the four planes next to a mixed end.
    """

    def __init__(self, op, which):
        self.pre = op.c.pre
        self.inputs = _z2z_inputs(self.pre)
        w = op.weights[which]
        planes = np.arange(len(w))

        def common(rows, mask):
            values = w[rows][:, mask]
            if not np.allclose(values, values[:, :1], rtol=1e-14, atol=0):
                raise ValueError("Expected one weight for each kind of line end")
            return values[:, 0][:, None, None]

        self.sides = []
        inner = planes
        for rows, key in ((planes[:4], "ixminus"), (planes[-4:], "ixplus")):
            mask = np.asarray(op.g[key]) < 0
            if mask.any() and not mask.all():
                self.sides.append((rows, mask, common(rows, mask), common(rows, ~mask)))
                inner = np.setdiff1d(inner, rows)
        self.inner, self.weight = inner, common(inner, np.ones(w.shape[1:], dtype=bool))
        # evaluated planes return to their place along the line
        order = np.concatenate((inner, *(rows for rows, *_ in self.sides)))
        self.order = np.argsort(order)
        self.count = len(inner) + 8 * len(self.sides)

    def gradients(self, x):
        """Return both derivatives as one complex field, with separate parts at mixed ends."""
        spectral = self.pre.spectral
        parts = [x[..., self.inner, :, :]]
        for rows, mask, *_ in self.sides:
            parts += [x[..., rows, :, :] * mask, x[..., rows, :, :] * ~mask]
        packed = _pack_full_z2z(
            jnp.concatenate(parts, axis=-3),
            *self.inputs,
            spectral.mrad,
            spectral.mphi,
            spectral.mphiw3,
            x.shape[-1],
            jnp.complex128,
        )
        return jnp.fft.ifft2(packed, norm="forward")

    def __call__(self, *terms):
        """Sum the products of (state gradients, potential gradients, potential factor)."""
        spectral = self.pre.spectral
        size = spectral.mrad, spectral.mphi
        nky = self.pre.grid.ky_b.size
        m = len(self.inner)

        def product(a, b):
            return b.real * a.imag - b.imag * a.real

        def mean(a):
            return a.mean(axis=-3, keepdims=True)

        results = []
        if m:
            real = sum(f * product(a[..., :m, :, :], b[..., :m, :, :]) for a, b, f in terms)
            half = jnp.fft.rfft2(self.weight * real, norm="forward")
            results.append(half[..., spectral.jind, :nky])
        rows = np.asarray(spectral.jind)[:, None]
        cols = np.arange(nky)
        for i, (_, mask, opened, linked) in enumerate(self.sides):
            start = m + 8 * i
            real = 0.0
            for a, b, f in terms:
                ao, al = (a[..., start + j : start + j + 4, :, :] for j in (0, 4))
                bo, bl = (b[..., start + j : start + j + 4, :, :] for j in (0, 4))
                total, change = product(ao + al, bo + bl), opened - linked
                to_open = opened * total - mean(change * product(al, bl))
                to_open -= change * (product(al - mean(al), bo) + product(ao, bl - mean(bl)))
                to_linked = linked * total + mean(change * product(ao, bo))
                to_linked += change * (product(ao - mean(ao), bl) + product(al, bo - mean(bo)))
                real += f * jax.lax.complex(to_open, to_linked)
            # one transform returns the two real fields as its Hermitian parts
            full = jnp.fft.fft2(real, norm="forward")
            here, there = full[..., rows, cols], full[..., -rows % size[0], -cols % size[1]].conj()
            results.append(jnp.where(mask, (here + there) / 2, (here - there) / 2j))
        grid = self.pre.grid
        result = jnp.concatenate(results, axis=-3)[..., self.order, :, :]
        return result.at[..., grid.ixzero, grid.iyzero].set(0.0)


class Bracket:
    """Evaluate the perpendicular bracket on centres and couple opposite parities on faces.

    The potentials depend on parallel velocity only through a factor, so their gradients are
    computed once for all parallel velocities.
    """

    def __init__(self, op):
        self.flutter = op.p.nlapar
        self.weights = op.weights
        self.maps = [(chain, _centre_to_face(chain.grid)) for chain in op.chains]
        self.slots = op.slots[1]
        self.products = [Products(op, i) for i in (0, 1)]
        self.scale, self.back, self.lifts, self.factors = [], [], [], []
        speed = 1.0
        if self.flutter:
            vfac = np.asarray(op.f.pre.fields.apar_chi_vfac)
            speed = vfac / vfac[..., -1:, :, :, :, :]
        for grid, shape, vfac in zip(op.grids, op.shapes, (1.0, speed), strict=True):
            dum = np.asarray(grid.pre.spectral.dum_s)[:, None, None]
            scale = np.cbrt(np.asarray(grid.mass) * dum / np.asarray(grid.fz))
            shape = (*shape[:-2], 1, 1)
            tables = scale, scale / np.asarray(grid.mass), scale * np.asarray(grid.fz) * vfac
            scale, back, lift = (self.columns(np.broadcast_to(x, shape)) for x in tables)
            factor = lift[:, :, :1, :1] / lift[-1:, :, :1, :1]
            if not np.allclose(factor * lift[-1:], lift, rtol=1e-12, atol=0):
                raise ValueError("Expected potentials with a separate factor in parallel velocity")
            self.scale.append(scale)
            self.back.append(back)
            self.lifts.append(lift[-1])
            self.factors.append(factor)

        # each block holds the complex gradients of the states and their products
        spectral = op.c.pre.spectral
        columns = int(np.prod(self.scale[0].shape[1:3]))
        planes = columns * 4 * (2 if self.flutter else 1) * self.products[1].count
        self.blocks = _nl_v_chunks(
            len(self.scale[0]), planes, 8 * int(spectral.mrad) * int(spectral.mphi)
        )

    @staticmethod
    def columns(x):
        """Return the array with axes (velocity, species, magnetic moment, node, kx, ky)."""
        if x.ndim == 5:
            return x[:, None]
        return x.swapaxes(0, 1)

    def faces(self, x):
        """Interpolate along each connected chain and duplicate shared faces."""
        values = [apply(chain.gather(x, 0)) for chain, apply in self.maps]
        return _scatter(values, x.shape[:-3], self.slots)

    def form(self, state, field):
        """Evaluate independent velocity columns in blocks of bounded working memory."""
        centre, face = self.products
        even, odd = (lift * self.columns(u)[-1] for lift, u in zip(self.lifts, field, strict=True))
        fields = [centre.gradients(even), face.gradients(self.faces(even))]
        if self.flutter:
            fields.append(face.gradients(odd))

        def block(x):
            return x.reshape(self.blocks, -1, *x.shape[1:])

        columns = [self.columns(x) for x in state]
        rates = jax.lax.map(
            lambda x: self._form(fields, *x),
            jax.tree.map(block, (columns, self.scale, self.back, self.factors)),
        )
        return tuple(
            (r.reshape(x.shape) if x.ndim == 5 else r.reshape(-1, *r.shape[2:]).swapaxes(0, 1)) / w
            for r, x, w in zip(rates, state, self.weights, strict=True)
        )

    def _form(self, fields, state, scale, back, factors):
        """Apply the even-even term locally and use the transpose for the odd-odd return."""
        centre, face = self.products
        e, o = (s * x for s, x in zip(scale, state, strict=True))
        even = centre((centre.gradients(e), fields[0], factors[0]))
        moving = face.gradients(o)
        terms = [(moving, fields[1], factors[0])]
        if self.flutter:
            terms.append((face.gradients(self.faces(e)), fields[2], factors[1]))
            transpose = jax.linear_transpose(self.faces, e)
            even += transpose(face((moving, fields[2], factors[1])))[0]
        return back[0] * even, back[1] * face(*terms)


class Reference:
    """Evolve the even part on centres and the odd part on faces at nonnegative velocities."""

    losses = "velocity", "ring", "strain"

    def __init__(self, g, p, *, closure, constrain_origin):
        if not _paired_velocity(g):
            raise ValueError("Require reflection-paired nodes and weights")
        if len(g["mugr"]) > 1 and not np.allclose(
            g["intmu"], corrected_weights(g["mugr"]), rtol=1e-12, atol=0
        ):
            raise ValueError("Require the corrected magnetic moment weights from quadrature")
        if not 0 <= closure < np.inf or any((p.sbp_disp, p.disp_vp, p.disp_x, p.disp_y)):
            raise ValueError("Specify only the nonnegative closure strength")
        energy.check_rotation(g, p)
        self.p = p
        full = g, face_geometry(g)
        self.pitch_only = p.collisions and not (p.coll_en_scatter or p.coll_friction)
        carrier = replace(p, collisions=self.pitch_only, non_linear=False)
        self.c, self.f = self.grids = tuple(Grid(x, carrier) for x in full)
        self.g = g = self.c.g
        self.nv = self.c.nv
        self.ds = float(self.c.pre.grid.sgr_dist)
        self.mult = np.where(np.asarray(g["krho"]) == 0, 1.0, 2.0)
        self.active = np.asarray((g["kxrh"][:, None] != 0) | (g["krho"][None, :] != 0))
        self.ix = None
        if not self.active.all() and constrain_origin:
            ((ix, iy),) = np.argwhere(~self.active)
            self.ix = (..., slice(ix, ix + 1), slice(iy, iy + 1))
        groups = {}
        for path, iy, closed in chains(g):
            key = len(path), closed, self.mult[iy], self.active[path[0], iy]
            groups.setdefault(key, []).append((path, iy))
        self.chains = [
            Transport(lines, closed, self.c, self.f, g) for (_, closed, *_), lines in groups.items()
        ]
        n = len(g["bn"])
        self.weights = tuple(np.empty((n + i, *self.active.shape)) for i in (0, 1))
        self.slots = tuple(np.empty_like(w, dtype=int) for w in self.weights)
        offset = [0, 0]
        self.links = []
        for chain in self.chains:
            a = chain.grid
            for path, y in zip(chain.paths, chain.iys, strict=True):
                for b, k in enumerate(path):
                    s = b * n
                    for i, w in enumerate((a.wc, a.wf)):
                        local = (s + np.arange(n + i) - i * int(a.closed)) % len(w)
                        self.slots[i][:, k, y] = offset[i] + local
                        self.weights[i][:, k, y] = w[local]
                    f = self.weights[1][:, k, y]
                    if b or a.closed:
                        f[0] *= 0.5
                    if b + 1 < len(path) or a.closed:
                        f[-1] *= 0.5
                        self.links.append((k, path[(b + 1) % len(path)], y))
                offset[0] += len(a.wc)
                offset[1] += len(a.wf)
        self.ends = energy.Ends(self)
        self.closure = Closure(self, closure) if closure else None
        self._check_links()
        # source turn and mask of the shared face at the start and at the end of each turn
        self.joins = [
            [np.zeros(self.active.shape, dtype=kind) for kind in (int, bool)] for _ in range(2)
        ]
        for k, r, y in self.links:
            for (source, mask), here, other in zip(self.joins, (r, k), (k, r), strict=True):
                source[here, y], mask[here, y] = other, True
        self.rotation = bool(np.any(np.asarray(p.vcor)) or np.any(np.asarray(p.uprim)))
        self.bracket = Bracket(self) if p.non_linear else None
        self.tables = None
        if p.collisions and not self.pitch_only:
            from .landau import Landau

            collision_form = Landau(p)
            self.tables = [
                collision_form.table(geom, grid, i)
                for i, (geom, grid) in enumerate(zip(full, self.grids, strict=True))
            ]

    def _check_links(self):
        fields = [self.f.mass, self.f.current]
        # electrostatic charge and pressure use only the centre gyroaverage
        if self.p.nlapar or self.p.collisions:
            fields.append(self.f.pre.species.bessel)
        for k, r, y in self.links:
            for field in fields:
                t = np.broadcast_to(np.asarray(field), self.shapes[1])
                if not np.allclose(t[..., -1, k, y], t[..., 0, r, y], rtol=1e-10, atol=1e-13):
                    raise ValueError(f"Discontinuous linked face at {k},{r},{y}")

    @property
    def shapes(self):
        return tuple((*t.mass.shape[:-2], *self.active.shape) for t in self.grids)

    def project(self, state):
        """Clear the odd part at zero, identify shared faces and apply the origin constraint."""
        if tuple(np.shape(x) for x in state) != self.shapes:
            raise ValueError(f"Expected staggered centre and face arrays of shape {self.shapes}")
        e, o = (jnp.asarray(x, dtype=jnp.complex128) for x in state)
        o *= (self.f.pairs == 2)[:, None, None, None, None]
        if self.links:
            first, last = o[..., 0, :, :], o[..., -1, :, :]
            iy = np.arange(self.active.shape[1])
            (before, joined), (after, left) = self.joins
            first, last = (
                jnp.where(joined, (first + last[..., before, iy]) / 2, first),
                jnp.where(left, (last + first[..., after, iy]) / 2, last),
            )
            o = jnp.concatenate(
                (first[..., None, :, :], o[..., 1:-1, :, :], last[..., None, :, :]), -3
            )
        if self.ix is None:
            return e * self.active, o * self.active
        return self._origin(e, o, True)

    def _origin(self, e, o, project):
        """Apply the physical zero-plane response or its metric projection."""
        c, f, p = self.c, self.f, self.p
        x, y = e[self.ix], o[self.ix]

        def total(v):
            return jnp.sum(v, axis=tuple(range(v.ndim - 3)))

        volume = 1 / (self.g["bn"] * abs(self.g["ffun"]))[:, None, None]
        q = c.mass * c.fz
        rho = total(q * x)
        if p.adiabatic_electrons:
            if project:
                x -= c.fz * jnp.sum(rho) / jnp.sum(q * c.fz)
            else:
                te = p.tmp_e if p.tmp_e is not None else p.tmp
                ne = p.de_e if p.de_e is not None else p.signz * p.de
                x += c.fz * (te / ne) * (rho / volume - jnp.sum(rho) / jnp.sum(volume))
        else:
            r = c.fm * 2 * self.g["mugr"][:, None, None, None]
            b = p.beta / (2 * volume) if p.nlbpar else 0.0
            if project:
                lift = c.fz + b * r * total(q * r)
                x -= lift * rho / total(q * lift)
                j = -f.mass * f.fz * f.pre.species.upar
                current = total(j * y)
                sigma = total(j * j / f.mass)
                mean = 0 if p.nlapar else jnp.sum((current / sigma)[1:]) / jnp.sum((1 / sigma)[1:])
                y -= j / f.mass * (current - mean) / sigma
            else:
                x -= r * b * total(c.mass * r * x) / (1 + b * total(c.mass * r * r))
        return e.at[self.ix].set(x), o.at[self.ix].set(y)

    def fields(self, e, o):
        """Use the production even field solve at centres and Ampère response on faces."""
        pre = self.c.pre
        fields = pre.fields
        q = parallel_moment(e, fields.field_vp)
        phi = phi_from_moment(q, e, self.p, pre)
        chi = pre.species.bessel * phi
        bpar = apar = None
        if self.p.nlbpar:
            bpar = -jnp.sum(fields.bpar_mu_weight * q, axis=(0, 1, 2)) / fields.phi_diag
            chi += fields.bpar_chi_factor * bpar
        flutter = 0.0
        if self.p.nlapar:
            odd = self.f.pre.fields
            current = parallel_moment(
                o[None] if o.ndim == 5 else o,
                odd.apar_v_weight * odd.apar_gyro_weight,
                axis=(0, 1, 2),
            )[0, 0, 0]
            apar = current / odd.apar_diag
            flutter = odd.apar_chi_vfac * self.f.pre.species.bessel * apar
        return (phi, apar, bpar), chi, flutter

    def lift(self, state):
        """Return h and the gyroaveraged potentials, which may have one parallel velocity."""
        e, o = (x * self.active for x in state)
        (_, apar, _), chi, flutter = self.fields(e, o)
        he, ho = e + self.c.fz * chi, o + self.f.fz * flutter
        if self.p.nlapar:
            f = self.f.pre.fields
            factor = f.apar_chi_vfac * self.f.pre.species.bessel
            moment = parallel_moment(ho, f.apar_v_weight * f.apar_gyro_weight, axis=(0, 1, 2))[
                0, 0, 0
            ]
            delta = (moment - f.kperp_sq * apar) / f.apar_diag
            ho += self.f.fz * factor * delta
            flutter += factor * delta
        else:
            flutter = jnp.zeros_like(o[..., :1, :, :, :, :])
        if self.ix is not None:
            he, ho = self._origin(
                he.at[self.ix].set(state[0][self.ix]), ho.at[self.ix].set(state[1][self.ix]), False
            )
        return (he, ho), (chi, flutter)

    def dual(self, state):
        h, _ = self.lift(state)
        return tuple(
            x * t.mass * w * self.ds * self.mult
            for x, t, w in zip(h, self.grids, self.weights, strict=True)
        )

    def mode_estimate(self, state, iy):
        """Fit one nonzonal linear mode using the actual centre and face quadratures."""
        if self.p.non_linear or not 0 <= iy < self.active.shape[1] or self.mult[iy] == 1:
            raise ValueError("Expected a linear calculation and a nonzero binormal mode")

        def observe(pair):
            h, _ = self.lift(pair)
            fields, _, _ = self.fields(*pair)
            mixed = tuple(x[..., iy] for x in pair)
            lifted = tuple(x[..., iy] for x in h)
            physical = mixed[0], lifted[1]
            names = ("phi", "apar", "bpar")
            signals = {k: v[..., iy] for k, v in zip(names, fields, strict=True) if v is not None}
            return ModeData(mixed, physical, lifted, signals)

        weights = tuple(
            (grid.mass * w)[..., iy] for grid, w in zip(self.grids, self.weights, strict=True)
        )
        return mode_residuals(observe(state), observe(self.rhs(state)), weights)

    def scatter(self, values, parity):
        """Copy unique samples into per-turn slots, including both sides of a shared face."""
        return _scatter(values, self.c.mass.shape[:-3], self.slots[parity])

    def assemble(self, pairs):
        return tuple(self.scatter(v, i) for i, v in enumerate(zip(*pairs, strict=True)))

    def stream(self, z):
        """Return the weak streaming rates and the outward energy flux of the lines per group."""
        states = [[c.gather(x, i) for i, x in enumerate(z)] for c in self.chains]
        rates = [c.interior(*x) for c, x in zip(self.chains, states, strict=True)]
        return self.ends(states, rates)

    def parts(self, state):
        """Separate the physical and numerical rates and their independent power forms."""
        h, field = self.lift(state)
        z = [v / t.fm for v, t in zip(h, self.grids, strict=True)]
        weak, outward = self.stream(z)
        powers = {
            "stream": sum(
                self.mult[c.iys[0]] * x.sum() for c, x in zip(self.chains, outward, strict=True)
            )
        }
        pairs = [c.rates(x) for c, x in zip(self.chains, weak, strict=True)]
        parts = {"stream": self.assemble(pairs)}
        if self.closure:
            rates, lost = self.closure(z, field)
            parts.update(rates)
            powers.update(lost)
        drift = [-1j * t.drift * x for t, x in zip(self.grids, h, strict=True)]
        drive = [1j * t.drive * x for t, x in zip(self.grids, field, strict=True)]
        if self.rotation:
            cross, shear = self.c.cross, self.c.shear
            n = len(self.g["bn"])
            shift = interpolate(np.arange(n) + 0.5, np.arange(n + 1))
            rc, rf = jnp.sqrt(self.c.mass), jnp.sqrt(self.f.mass)

            def back(x):
                return _apply(shift.T, self.weights[1] * x) / self.weights[0]

            drift[0] -= 1j * cross * back(rf * h[1]) / rc
            drift[1] -= 1j * _apply(shift, cross * rc * h[0]) / rf
            drive[1] += 1j * _apply(shift, rc * shear * field[0]) / rf
            if self.p.nlapar:
                drive[0] += 1j * shear * back(rf * self.f.fz * field[1]) / (rc * self.c.fz)
        parts.update(drift=drift, drive=drive)
        if self.bracket is not None:
            parts["bracket"] = self.bracket.form(state, field)
        if self.pitch_only:
            start = self.nv // 2
            parts["collisions"] = tuple(
                collision_term(unfold(v, sign, self.nv), t.collisions)[..., start:, :, :, :, :]
                * t.collision_scale
                for v, t, sign in zip((state[0], h[1]), self.grids, (1, -1), strict=True)
            )
        elif self.tables is not None:
            rate = []
            powers["collisions"] = 0.0
            for t, x, w, table in zip(self.grids, h, self.weights, self.tables, strict=True):
                u = (x / t.fm).reshape(-1, *x.shape[-3:])
                weak = table.apply(u)
                rate.append(-weak.reshape(x.shape) / (t.mass * t.fm))
                powers["collisions"] += jnp.vdot(u, weak * w * self.ds * self.mult).real
            parts["collisions"] = tuple(rate)
        return parts, powers

    def rhs(self, state, *, dissipative=True):
        """Apply the coupled rate and enforce all constraints once per stage."""
        parts, _ = self.parts(state)
        if not dissipative:
            parts = {key: rate for key, rate in parts.items() if key not in self.losses}
        return self.project(tuple(sum(x) for x in zip(*parts.values(), strict=True)))

    def advance(self, state, dt, count, *, measure=None):
        """Take fixed RK4 steps and optionally sample the state before each step."""

        def add(u, k, t):
            return tuple(x + t * y for x, y in zip(u, k, strict=True))

        def stage(carry, weights):
            # the scan compiles the rate once for all four stages
            start, slope, last = carry
            ahead, share = weights
            rate = self.rhs(add(start, last, ahead * dt))
            return (start, add(slope, rate, share), rate), None

        weights = jnp.array([0.0, 0.5, 0.5, 1.0]), jnp.array([1.0, 2.0, 2.0, 1.0])

        def step(u, _):
            zero = tuple(map(jnp.zeros_like, u))
            (_, slope, _), _ = jax.lax.scan(stage, (u, zero, zero), weights)
            return add(u, slope, dt / 6), None if measure is None else measure(u)

        return jax.lax.scan(step, state, None, length=count)
