"""CPU reference for coupled gyrokinetic evolution on staggered open and closed chains."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.backends.jax.spectral import bracket
from gyaradax.diagnostics.diag import ModeData, mode_residuals
from gyaradax.operators.collisions import collision_term
from gyaradax.operators.poisson import parallel_moment, phi_from_moment
from gyaradax.operators.sbp_parallel import _paired_velocity

from . import energy
from .chain import Transport, chains, face_geometry, interpolate
from .grid import Grid, corrected_weights, split


def _apply(matrix, x):
    return jnp.einsum("ab,...bxy->...axy", matrix, x)


def _scatter(values, shape, slots):
    flat = jnp.concatenate(values).T.reshape((*shape, -1))
    return flat[..., slots]


def _centre_to_face(a):
    """Match the constant and linear moments of the interpolation and its SBP adjoint."""
    if a.closed:
        indices = np.arange(-1, a.n + 2)
        return interpolate(indices + 0.5, a.y) @ np.eye(a.n)[indices % a.n]

    # the first four face weights affect five columns, including the regular stencil tail
    x, y = a.x[:5], a.y[:7]
    cubic = interpolate(a.x, y)[:, :5]
    wc, wf = a.wc[:5].copy(), a.wf[:7].copy()
    wc[4:] = wf[4:] = 1
    centres = np.column_stack((np.ones_like(x), x))
    faces = np.column_stack((np.ones_like(y), y))
    defect = wc[:, None] * centres - cubic.T @ (wf[:, None] * faces)
    u = faces[:4]
    correction = u @ np.linalg.solve(u.T @ (wf[:4, None] * u), defect.T)
    shift = a.shift.copy()
    shift[:4, :5] += correction
    shift[-4:, -5:] += correction[::-1, ::-1]
    return shift


class Bracket:
    """Evaluate the perpendicular bracket on centres and couple opposite parities on faces."""

    def __init__(self, op):
        self.pre = op.c.pre
        self.flutter = op.p.nlapar
        self.weights = op.weights
        self.maps = [(chain, _centre_to_face(chain.grid)) for chain in op.chains]
        self.slots = op.slots[1]
        self.ends = []
        for side, key in ((slice(4), "ixminus"), (slice(-4, None), "ixplus")):
            mask = np.asarray(op.g[key]) < 0
            if mask.any() and not mask.all():
                self.ends.append((side, mask))

        self.scale, self.back = [], []
        for grid, w in zip(op.grids, self.weights, strict=True):
            dum = grid.pre.spectral.dum_s[:, None, None]
            scale = jnp.cbrt(grid.mass * dum / grid.fz)
            self.scale.append(scale)
            self.back.append(scale / (grid.mass * w))

    def faces(self, x):
        """Interpolate along each connected chain and duplicate shared faces."""
        values = [matrix @ chain.gather(x, 0) for chain, matrix in self.maps]
        return _scatter(values, x.shape[:-3], self.slots)

    def _local(self, x, y):
        pre = replace(self.pre, spectral=replace(self.pre.spectral, dum_s=jnp.ones(x.shape[-3])))
        return bracket(
            x, jnp.zeros(x.shape[-3:], x.dtype), jnp.ones_like(x), y, pre, mixed_precision=False
        )

    def _weak(self, x, y, w):
        """Use a symmetric three-leg weight where open and linked modes interact."""
        result = w * self._local(x, y)
        for side, opened in self.ends:
            a, b = x[..., side, :, :], y[..., side, :, :]
            change = 0
            for group in (opened, ~opened):
                # the weight difference vanishes on outputs in the same group
                diff = w[side][:, group][:, :1, None] - w[side]
                u, v = a * group, b * group
                xs = jnp.stack((u, u - u.mean(-3, keepdims=True), a * ~group))
                ys = jnp.stack((v, b * ~group, v - v.mean(-3, keepdims=True)))
                pair, left, right = jax.vmap(self._local)(xs, ys)
                change += (diff * pair).mean(-3, keepdims=True) + diff * (left + right)
            result = result.at[..., side, :, :].add(change)
        return result

    def form(self, state, h):
        """Apply the even-even term locally and use the transpose for the odd-odd return."""
        c, f = self.scale
        wc, wf = self.weights
        e, o = c * state[0], f * state[1]
        ce = c * (h[0] - state[0])
        even = self._weak(e, ce, wc)
        odd = self._weak(o, self.faces(ce), wf)
        if self.flutter:
            co = f * (h[1] - state[1])
            odd += self._weak(self.faces(e), co, wf)
            transpose = jax.linear_transpose(self.faces, e)
            even += transpose(self._weak(o, co, wf))[0]
        return self.back[0] * even, self.back[1] * odd


class Loss:
    """Positive spatial and velocity forms on distinct nodes of one parity."""

    def __init__(self, chain, which, geom, grid, p, strength):
        self.chain, self.which, self.strength = chain, which, strength
        self.fold = chain.pair[which]
        a = chain.grid
        w = (a.wc, a.wf)[which]
        if strength:
            rows = np.eye(len(w))
            if a.closed:
                rows = rows[np.arange(len(w) + 4) % len(w)]
            self.rows = np.diff(rows, n=4, axis=0) / 16
            self.factor = energy.coefficients(
                geom,
                grid,
                p,
                chain.pair,
                which,
                chain.path,
                chain.iy,
                a.closed,
                self.rows,
                chain.rows[which],
            )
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
        if not self.strength:
            return jnp.zeros_like(z), 0.0
        v, work = self.factor.form(self.fold.fold(z.T).T, self.rows)
        return -self.strength * self.fold.unfold(v.T).T, self.strength * work

    def velocity(self, z):
        if self.flux is None:
            return jnp.zeros_like(z), 0.0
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


class Reference:
    """Full signed arrays store even centres and odd faces with shared end traces."""

    def __init__(self, g, p, *, strength, constrain_origin):
        if not _paired_velocity(g):
            raise ValueError("Require reflection-paired nodes and weights")
        if len(g["mugr"]) > 1 and not np.allclose(
            g["intmu"], corrected_weights(g["mugr"]), rtol=1e-12, atol=0
        ):
            raise ValueError("Require the corrected magnetic moment weights from quadrature")
        if (
            not np.isfinite(strength)
            or strength < 0
            or any((p.sbp_disp, p.disp_vp, p.disp_x, p.disp_y))
        ):
            raise ValueError("Specify only the nonnegative reference volume strength")
        energy.check_rotation(g, p)
        self.g, self.p = g, p
        fg = face_geometry(g)
        self.pitch_only = p.collisions and not (p.coll_en_scatter or p.coll_friction)
        carrier = replace(p, collisions=self.pitch_only, non_linear=False)
        self.c, self.f = self.grids = Grid(g, carrier), Grid(fg, carrier)
        self.ds = float(self.c.pre.grid.sgr_dist)
        self.mult = np.where(np.asarray(g["krho"]) == 0, 1.0, 2.0)
        self.active = np.asarray((g["kxrh"][:, None] != 0) | (g["krho"][None, :] != 0))
        self.ix = None
        if not self.active.all() and constrain_origin:
            ((ix, iy),) = np.argwhere(~self.active)
            self.ix = (..., slice(ix, ix + 1), slice(iy, iy + 1))
        self.chains = [
            Transport(path, iy, closed, self.c, self.f, p, g) for path, iy, closed in chains(g)
        ]
        n = len(g["bn"])
        self.weights = tuple(np.empty((n + i, *self.active.shape)) for i in (0, 1))
        self.slots = tuple(np.empty_like(w, dtype=int) for w in self.weights)
        offset = [0, 0]
        self.links = []
        self.losses = []
        for chain in self.chains:
            a = chain.grid
            for b, k in enumerate(chain.path):
                y = chain.iy
                s = b * n
                for i, w in enumerate((a.wc, a.wf)):
                    local = (s + np.arange(n + i) - i * int(a.closed)) % len(w)
                    self.slots[i][:, k, y] = offset[i] + local
                    self.weights[i][:, k, y] = w[local]
                f = self.weights[1][:, k, y]
                if b or a.closed:
                    f[0] *= 0.5
                if b + 1 < len(chain.path) or a.closed:
                    f[-1] *= 0.5
                    self.links.append((k, chain.path[(b + 1) % len(chain.path)], y))
            offset[0] += len(a.wc)
            offset[1] += len(a.wf)
            self.losses.append(
                tuple(
                    Loss(chain, i, geom, grid, p, strength)
                    for i, (geom, grid) in enumerate(zip((g, fg), self.grids, strict=True))
                )
            )
        self._check_links(strength)
        self.joins = np.asarray(self.links, dtype=int).reshape(-1, 3).T
        self.rotation = bool(np.any(np.asarray(p.vcor)) or np.any(np.asarray(p.uprim)))
        self.bracket = Bracket(self) if p.non_linear else None
        self.tables = None
        if p.collisions and not self.pitch_only:
            from .landau import Landau

            collision_form = Landau(p)
            self.tables = [
                collision_form.table(geom, t) for geom, t in zip((g, fg), self.grids, strict=True)
            ]

    def _check_links(self, strength):
        fields = [self.f.mass, self.f.current]
        # electrostatic charge and pressure use only the centre gyroaverage
        if self.p.nlapar or self.p.collisions or strength:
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
        """Enforce parity, identify shared faces and apply the origin constraint."""
        if tuple(np.shape(x) for x in state) != self.shapes:
            raise ValueError(f"Expected staggered centre and face arrays of shape {self.shapes}")
        e = split(jnp.asarray(state[0], dtype=jnp.complex128))[0]
        o = split(jnp.asarray(state[1], dtype=jnp.complex128))[1]
        if self.links:
            k, r, y = self.joins
            x = (o[..., -1, k, y] + o[..., 0, r, y]) / 2
            o = o.at[..., -1, k, y].set(x).at[..., 0, r, y].set(x)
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
        """Evaluate even fields at centres and the current response on actual faces."""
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
            flutter = jnp.zeros_like(o)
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

    def parts(self, state):
        """Separate the physical and numerical rates and their independent power forms."""
        h, field = self.lift(state)
        z = [v / t.fm for v, t in zip(h, self.grids, strict=True)]
        groups = {name: [] for name in ("stream", "velocity", "spatial")}
        powers = dict.fromkeys(groups, 0.0)
        for c, loss in zip(self.chains, self.losses, strict=True):
            values = [c.gather(x, i) for i, x in enumerate(z)]
            weak, power = c.stream(*values)
            powers["stream"] += self.mult[c.iy] * power
            groups["stream"].append(c.rates(weak))
            for key in ("velocity", "spatial"):
                pair = []
                for i, (l, x) in enumerate(zip(loss, values, strict=True)):
                    rate, power = getattr(l, key)(x)
                    powers[key] += self.mult[c.iy] * power
                    pair.append(rate / (c.scale[i] * c.norm[i]))
                groups[key].append(pair)
        parts = {key: self.assemble(pairs) for key, pairs in groups.items()}
        dc, cross = split(self.c.drift)
        de, shear = split(self.c.drive)
        drift = [-1j * dc * h[0], -1j * split(self.f.drift)[0] * h[1]]
        drive = [1j * de * field[0], 1j * split(self.f.drive)[0] * field[1]]
        if self.rotation:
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
            parts["bracket"] = self.bracket.form(state, h)
        if self.pitch_only:
            parts["collisions"] = tuple(
                split(collision_term(v, t.pre.collisions))[i] * t.collision_scale
                for i, (v, t) in enumerate(zip((state[0], h[1]), self.grids, strict=True))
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
            del parts["velocity"], parts["spatial"]
        return self.project(tuple(sum(x) for x in zip(*parts.values(), strict=True)))

    def advance(self, state, dt, count, *, measure=None):
        """Take fixed RK4 steps and optionally sample the state before each step."""

        def step(u, _):
            def add(k, t):
                return tuple(x + t * y for x, y in zip(u, k, strict=True))

            a = self.rhs(u)
            b = self.rhs(add(a, dt / 2))
            c = self.rhs(add(b, dt / 2))
            d = self.rhs(add(c, dt))
            slope = tuple(i + 2 * j + 2 * k + l for i, j, k, l in zip(a, b, c, d, strict=True))
            return add(slope, dt / 6), None if measure is None else measure(u)

        return jax.lax.scan(step, state, None, length=count)
