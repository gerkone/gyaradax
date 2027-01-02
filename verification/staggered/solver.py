"""Nodal gyrokinetic solver on the staggered mesh."""

from dataclasses import replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.diagnostics.diag import ModeData, mode_residuals
from gyaradax.operators.collisions import collision_term
from gyaradax.operators.poisson import parallel_moment
from gyaradax.operators.sbp_parallel import _paired_velocity

from .core.geometry import parity_geometry
from .core.mesh import Mesh
from .core.velocity import corrected_weights, unfold
from .operators import energy
from .operators.bracket import Bracket
from .operators.closure import Closure, GXHyperviscosity, Spatial
from .operators.fields import Origin, response
from .operators.grid import Grid
from .operators.transport import transport_lines


class Stage(NamedTuple):
    """Unprojected rates and powers, with the energy variables and weak line terms."""

    rates: dict
    powers: dict
    z: tuple
    weak: list
    outward: list


class Nodal(Mesh):
    """Evolve the even part on centres and the odd part on faces at nonnegative velocities."""

    losses = ("velocity", "spatial", "perpendicular")

    def __init__(
        self,
        g,
        p,
        *,
        closure,
        constrain_origin,
        spatial=0.0,
        workers=1,
        perpendicular: GXHyperviscosity | None = None,
    ):
        if not _paired_velocity(g):
            raise ValueError("Require reflection-paired nodes and weights")
        if len(g["mugr"]) > 1 and not np.allclose(
            g["intmu"], corrected_weights(g["mugr"]), rtol=1e-12, atol=0
        ):
            raise ValueError("Require the corrected magnetic moment weights from quadrature")
        if not (0 <= closure < np.inf and 0 <= spatial < np.inf) or any(
            (p.sbp_disp, p.disp_vp, p.disp_x, p.disp_y)
        ):
            raise ValueError("Use nonnegative staggered strengths and zero production dissipation")
        full = parity_geometry(g, p)
        self.pitch_only = p.collisions and not (p.coll_en_scatter or p.coll_friction)
        carrier = replace(p, collisions=self.pitch_only, non_linear=False)
        self.c, self.f = self.grids = tuple(
            Grid(x, carrier, padded=i == 0 and len(x["bn"]) != len(g["bn"]))
            for i, x in enumerate(full)
        )
        self.g = self.c.g
        self.nv = self.c.nv
        self.odd_mask = (self.f.pairs == 2)[:, None, None, None, None]
        super().__init__(g, constrain_origin, transport_lines(g, self.c, self.f))
        self.p = p
        self.ds = float(g["sgr_dist"])
        self.coriolis = self.shear_drive = self.flutter_drive = None
        if np.any(p.vcor) or np.any(p.uprim):
            rc, rf = (jnp.sqrt(t.mass) for t in self.grids)
            self.inv_rf = 1 / rf
            if np.any(p.vcor):
                self.coriolis = self.c.cross / rc, rf, self.c.cross * rc
            if np.any(p.uprim):
                self.shear_drive = rc * self.c.shear
                if p.nlapar:
                    self.flutter_drive = self.c.shear / (rc * self.c.fz), rf * self.f.fz
        self.origin = Origin(self) if self.ix is not None else None
        energy.check_metric(self)
        self.ends = energy.Ends(self)
        self.closure = Closure(self, closure) if closure else None
        fields = [self.f.mass, self.f.current]
        if p.nlapar or p.collisions:
            fields.append(self.f.pre.species.bessel)
        self.check_links(*fields)
        self.spatial = Spatial(self, spatial) if spatial else None
        self.perpendicular = (
            perpendicular.rates(self)
            if perpendicular is not None and perpendicular.strength
            else None
        )
        self.bracket = Bracket(self) if p.non_linear else None
        self.tables = None
        if p.collisions and not self.pitch_only:
            from .operators.landau import Landau

            collision_form = Landau(p)
            self.tables = [
                collision_form.table(geom, grid, i, workers=workers)
                for i, (geom, grid) in enumerate(zip(full, self.grids, strict=True))
            ]

    def project(self, state):
        """Enforce the velocity, shared-face and Fourier origin constraints."""
        if tuple(np.shape(x) for x in state) != self.shapes:
            raise ValueError(f"Expected staggered centre and face arrays of shape {self.shapes}")
        e, o = (jnp.asarray(x, dtype=jnp.complex128) for x in state)
        e *= self.present
        o = self.join(o * self.odd_mask)
        if self.origin is None:
            return e * self.active, o * self.active
        return self.origin.apply((e, o), project=True)

    def dual(self, state, *, with_phi=False):
        """Pair the energy variables with velocity masses and the spatial quadrature."""
        h, _, phi = self.lift(state)
        weighted = tuple(
            x * grid.mass * w * self.ds * self.mult
            for x, grid, w in zip(h, self.grids, self.weights, strict=True)
        )
        return (weighted, phi) if with_phi else weighted

    def fields(self, state):
        phi, apar, bpar = response(self, *state)[0]
        if self.origin is not None and bpar is not None:
            bpar = bpar.at[self.ix].set(self.origin.compression(state[0][self.ix]))
        return phi, apar, bpar

    def lift(self, state):
        """Return h, the gyroaveraged potentials and phi on active modes."""
        e, o = (x * self.active for x in state)
        (phi, apar, _), chi, flutter = response(self, e, o)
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
        if self.origin is not None:
            he = he.at[self.ix].set(state[0][self.ix])
            ho = ho.at[self.ix].set(state[1][self.ix])
            he, ho = self.origin.apply((he, ho), project=False)
        return (he, ho), (chi, flutter), phi

    def mode_estimate(self, state, iy):
        """Fit one nonzonal linear mode using the actual centre and face quadratures."""
        if self.p.non_linear or not 0 <= iy < self.active.shape[1] or self.mult[iy] == 1:
            raise ValueError("Expected a linear calculation and a nonzero binormal mode")

        def observe(pair):
            h, _, _ = self.lift(pair)
            fields = self.fields(pair)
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

    def stream(self, z):
        """Return the weak streaming rates and the outward energy flux of the lines per group."""
        states = [[c.gather(x, i) for i, x in enumerate(z)] for c in self.chains]
        rates = [c.interior(*x) for c, x in zip(self.chains, states, strict=True)]
        return self.ends(states, rates)

    def numerical(self, state, z):
        """Return the enabled numerical rates and their independent power forms."""
        parts, powers = {}, {}
        if self.closure:
            parts["velocity"], powers["velocity"] = self.closure(state)
        if self.spatial:
            parts["spatial"], powers["spatial"] = self.spatial(z)
        if self.perpendicular is not None:
            parts["perpendicular"] = tuple(
                -r * x for r, x in zip(self.perpendicular, state, strict=True)
            )
            powers["perpendicular"] = sum(
                jnp.sum(r * w * self.ds * self.mult * t.mass * t.fm * (u.conj() * x).real)
                for r, w, t, u, x in zip(
                    self.perpendicular, self.weights, self.grids, z, state, strict=True
                )
            )
        return parts, powers

    def stage(self, state):
        """Evaluate the terms of one stage before the constraint projection."""
        h, field, _ = self.lift(state)
        z = tuple(v / t.fm for v, t in zip(h, self.grids, strict=True))
        weak, outward = self.stream(z)
        powers = {
            "stream": sum(
                self.mult[c.iys[0]] * x.sum() for c, x in zip(self.chains, outward, strict=True)
            )
        }
        pairs = [c.rates(x) for c, x in zip(self.chains, weak, strict=True)]
        parts = {"stream": self.assemble(pairs)}
        losses, work = self.numerical(state, z)
        parts.update(losses)
        powers.update(work)
        drift = [-1j * t.drift * x for t, x in zip(self.grids, h, strict=True)]
        drive = [1j * t.drive * x for t, x in zip(self.grids, field, strict=True)]
        if self.coriolis is not None:
            back, rf, forward = self.coriolis
            drift[0] -= 1j * back * self.to_centres(rf * h[1])
            drift[1] -= 1j * self.inv_rf * self.to_faces(forward * h[0])
        if self.shear_drive is not None:
            drive[1] += 1j * self.inv_rf * self.to_faces(self.shear_drive * field[0])
        if self.flutter_drive is not None:
            back, forward = self.flutter_drive
            drive[0] += 1j * back * self.to_centres(forward * field[1])
        parts.update(drift=drift, drive=drive)
        if self.bracket is not None:
            parts["bracket"] = self.bracket(state, field)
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
            for t, x, w, table in zip(self.grids, z, self.weights, self.tables, strict=True):
                u = x.reshape(-1, *x.shape[-3:])
                collision = table.apply(u)
                rate.append(-collision.reshape(x.shape) / (t.mass * t.fm))
                powers["collisions"] += jnp.vdot(u, collision * w * self.ds * self.mult).real
            parts["collisions"] = tuple(rate)
        return Stage(parts, powers, z, weak, outward)

    def rhs(self, state, *, dissipative=True):
        """Apply the coupled rate and enforce all constraints once per stage."""
        parts = self.stage(state).rates
        if not dissipative:
            parts = {key: rate for key, rate in parts.items() if key not in self.losses}
        return self._combine(parts)

    def _combine(self, parts):
        return self.project(tuple(sum(x) for x in zip(*parts.values(), strict=True)))

    def rk4_stages(self, state, dt, first=None):
        """Return the RK4 update and final two slopes, optionally reusing the first slope."""

        def add(u, k, t):
            return tuple(x + t * y for x, y in zip(u, k, strict=True))

        def stage(carry, weights):
            slope, _, last = carry
            ahead, share = weights
            rate = self.rhs(add(state, last, ahead * dt))
            return (add(slope, rate, share), last, rate), None

        weights = jnp.array([0.0, 0.5, 0.5, 1.0]), jnp.array([1.0, 2.0, 2.0, 1.0])
        if first is None:
            first = tuple(map(jnp.zeros_like, state))
        else:
            weights = tuple(w[1:] for w in weights)
        (slope, third, fourth), _ = jax.lax.scan(stage, (first, first, first), weights)
        return add(state, slope, dt / 6), third, fourth

    def step(self, state, dt, *, first=None):
        """Take one RK4 step from a projected state.

        If supplied, first must be stage(state) for this same projected state.
        """

        slope = None if first is None else self._combine(first.rates)
        return self.rk4_stages(state, dt, slope)[0]

    def advance(self, state, dt, count):
        """Advance the projected state by a fixed number of RK4 steps."""
        return jax.lax.fori_loop(0, count, lambda _, u: self.step(u, dt), self.project(state))
