"""Independent uniform-slab dispersion in kinetic mass coordinates."""

from dataclasses import dataclass, replace
from math import comb

import numpy as np
from scipy.special import i0e, i1e

from verification import wave_theory as wt
from verification.checkerboard_theory import drift_response
from verification.orbit_theory import axis_factors

FIELDS = ("phi", "apar", "bpar")


@dataclass(frozen=True)
class Slab:
    """A wave model and the subset of fields participating in its response."""

    point: wt.Model
    fields: tuple

    def __post_init__(self):
        if (
            not self.fields
            or self.fields[0] != "phi"
            or tuple(f for f in self.point.fields if f in self.fields) != self.fields
        ):
            raise ValueError("Invalid field selection for this wave model")
        if self.point.nu or (self.point.drift and (self.point.drift != 1 or self.point.beta)):
            raise ValueError(
                "Only collisionless slabs and electrostatic unit curvature are supported"
            )

    @property
    def indices(self):
        return [FIELDS.index(f) for f in self.fields]

    def charges(self, harmonic, omega, order=48):
        """Gyroaveraged physical charge of each species per unit total potential."""
        if self.point.drift:
            residual = drift_response(self.point, harmonic, order)(omega)
            polarization = [
                n * z * z / t * (1 - i0e(0.5 * m * t * (self.point.k / z) ** 2))
                for m, z, t, n, *_ in self.point.species
            ]
            return (residual + polarization)[:, None]
        _, moments = wt.response(self.point, omega, order, kpar=harmonic)
        weights = np.array([z * n for _, z, _, n, *_ in self.point.species])
        return weights[:, None] * moments[:: len(wt.MOMENTS), self.indices]

    def dielectric(self, harmonic, omega, order=48):
        """Maxwellian response for a nonnegative harmonic of the unit-transit slab."""
        if harmonic < 0:
            raise ValueError("Use the nonnegative representative of the velocity reflection pair")
        if self.point.drift:
            values = drift_response(self.point, harmonic, order)(omega).sum(axis=0)
            return (values - self.point.adiabatic)[..., None, None]
        matrix, _ = wt.response(self.point, omega, order, kpar=harmonic)
        return matrix[np.ix_(self.indices, self.indices)]


def model(name, *, drive=None, me=0.04, beta=0.01, k=None, te=None):
    """Use the registered wave species, including the three-species acoustic control."""
    if name in ("K4", "K5", "K6", "K7"):
        point = wt.model(name, drive=drive, k=k, te=te, me=me if name in ("K5", "K6") else None)
    elif name in ("K1", "K2", "K3"):
        point = wt.model(name, k=k, te=te, me=None if name == "K1" else me)
    elif name in ("A", "B", "AB", "AB-ITG"):
        point = wt.model("E3", k=0.5 if k is None else k, te=te, me=me, beta=beta)
        if name == "AB-ITG":
            factor = 2.4 if drive is None else drive
            _, critical = wt.marginal(point.k, point.species[1][2])
            ion, electron = point.species
            point = replace(point, species=((*ion[:-1], factor * critical / point.k), electron))
        fields = ("phi",) + tuple(f for tag, f in zip("AB", FIELDS[1:]) if tag in name)
        return Slab(point, fields)
    else:
        raise ValueError(f"Unknown harmonic model {name}")
    return Slab(point, point.fields)


class Discrete:
    """Analytic gyroaverages, cell quadrature and field response of the mixed variable."""

    def __init__(self, slab, nv, nm, vmax):
        point = slab.point
        self.slab = slab
        self.vmax = vmax
        x = ((2 * np.arange(nv) + 1) / nv - 1)[:, None] * vmax
        r = (np.arange(nm) + 0.5) * vmax / nm
        w = 4 * np.pi * r * vmax**2 / (nv * nm) * axis_factors(nm)
        fm = np.exp(-x * x - r * r) / np.pi**1.5
        data = []
        p, c, d = point.adiabatic, 0.0, 0.0
        for sp in point.species:
            m, z, t, n, rn, rt = sp
            v = np.sqrt(t / m) * x
            j, b = wt.gyro(point.k, sp, r * r)
            a = point.k**2 * m * t / (2 * z * z)
            p += n * z * z / t * (1 - i0e(a))
            c += n * z * (i0e(a) - i1e(a))
            d += n * t * (i0e(a) - i1e(a))
            mass = np.sqrt(n * t * w / fm)
            potentials = np.stack(np.broadcast_arrays(j, -2 * v * j, t * b / z), axis=-1)
            lift = (mass * fm * z / t)[..., None] * potentials
            drive = point.k * t / z * (rn + rt * (x * x + r * r - 1.5))
            drift = point.k * point.drift * t / z * (x * x + r * r / 2)
            data.append((mass, np.broadcast_to(v, fm.shape), drive, drift, lift))
        self.mass, self.velocity, self.drive, self.drift, columns = [
            np.stack(a).ravel() for a in zip(*data, strict=True)
        ]
        self.shape = (len(point.species), nv, nm)
        self.fm = fm
        self.charge = columns.reshape(-1, 3)[:, 0]
        self.current = self.charge * self.velocity
        columns = columns.reshape(-1, 3)
        diagonal = np.diag([p, 0.0, 0.0])
        if point.beta:
            diagonal[1, 1] = -2 * point.k**2 / point.beta - np.sum(columns[:, 1] ** 2)
            diagonal[0, 2] = diagonal[2, 0] = -c
            diagonal[2, 2] = -2 * (1 / point.beta + d)
        ix = slab.indices
        self.lift = columns[:, ix]
        self.diagonal = diagonal[np.ix_(ix, ix)]
        self.field = np.linalg.solve(self.diagonal, self.lift.T)
        self.metric = np.eye(len(self.mass)) + self.lift @ self.field
        np.linalg.cholesky(self.metric)

    def velocity_loss(self, j):
        """Eighth differences of h/F with harmonic phase mixing on a uniform slab."""
        ns, nv, nm = self.shape
        order = 8
        if nv <= order:
            return np.zeros_like(self.metric)
        density = self.mass.reshape(self.shape) * self.fm
        shift = np.sqrt(density[:, :-order] * density[:, order:] / comb(2 * order, order))
        v = self.velocity.reshape(self.shape)
        weight = shift * np.sqrt(abs(j * np.diff(v, axis=1)[:, :1]) / 2)
        stencil = np.kron(np.eye(ns), np.kron(np.diff(np.eye(nv), order, axis=0), np.eye(nm)))
        gradient = weight.reshape(-1, 1) * stencil / density.ravel()
        return -(gradient.T @ gradient) @ self.metric

    def resonance(self, j):
        return j * self.velocity + self.drift

    def generator(self, j):
        """Exact parallel derivative with the specified finite velocity quadrature."""
        return -1j * (
            self.resonance(j)[:, None] * self.metric
            - self.drive[:, None] * (self.lift @ self.field)
        )

    def response(self, j, omega):
        """Field residual in the same row normalization as the Maxwellian integral."""
        a = (self.resonance(j) - self.drive) / (omega - self.resonance(j))
        factors = np.array([-1.0, -self.slab.point.beta / 2, -self.slab.point.beta / 2])
        return factors[self.slab.indices, None] * (
            self.diagonal - self.lift.T @ (a[:, None] * self.lift)
        )
