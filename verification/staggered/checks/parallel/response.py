"""Independent uniform-slab dispersion in kinetic mass coordinates."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import block_diag
from scipy.special import i0e, i1e

from verification import wave_theory as wt
from verification.checkerboard_theory import drift_response

FIELDS = ("phi", "apar", "bpar")


def axis_factors(nm):
    """Solve the end correction of the midpoint rule for the weights of the first two cells.

    With cells of width h, the integral of 2 r G(r**2) needs the added weights d of the
    two cells to satisfy sum(d) = -1/12 and sum(d * (r / h)**2) = 7/480 in units of h**2.
    """
    if nm < 2:
        raise ValueError("The axis correction requires two perpendicular cells")
    r = np.array([0.5, 1.5])
    factors = np.ones(nm)
    factors[:2] += np.linalg.solve(np.stack((np.ones(2), r**2)), [-1 / 12, 7 / 480]) / (2 * r)
    return factors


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

    def loss(self, harmonic):
        """Assemble compact damping directly on signed kinetic-mass samples."""
        _, nv, nm = self.shape
        v = (2 * np.arange(nv) + 1 - nv) * self.vmax / nv
        b = np.exp(-(v**2))
        eye = np.eye(nv)
        form = np.zeros_like(eye)
        for parity in (1, -1):
            project = (eye + parity * eye[::-1]) / 2
            # build the even curvature by differencing slopes in squared speed
            start = nv // 2 + int(parity == 1 or nv % 2 == 1)
            for i in range(start, nv - 1):
                ix = slice(i - 1, i + 2)
                axis = v[ix] ** 2 if parity == 1 else v[ix]
                left, right = np.diff(axis)
                taps = np.array([right, -left - right, left]) * (2 / (left + right))
                row = (taps @ project[ix]) / np.sqrt(b)
                weight = 8 / (abs(taps) @ (1 / b[ix])) / (taps[0] * taps[2])
                form += weight * np.outer(row, row) / 16

        return block_diag(
            *[
                -abs(harmonic) * np.sqrt(t / m) * (2 * self.vmax / nv) * np.kron(form, np.eye(nm))
                for m, _, t, *_ in self.slab.point.species
            ]
        )

    def spatial_loss(self, ns, harmonic):
        """Predict the spatial filter from the full signed characteristic matrix."""
        nv = self.shape[1]
        half = np.min(np.diff(self.velocity.reshape(self.shape), axis=1)) / 2

        def speed(v):
            return abs(v) + np.maximum(half - abs(v), 0) ** 2 / (2 * half)

        values, modes = np.linalg.eigh(self.metric)
        root = (modes * np.sqrt(values)) @ modes.T
        inverse = (modes / np.sqrt(values)) @ modes.T
        c, basis = np.linalg.eigh((root * self.velocity) @ root)
        transform = (inverse @ basis) / np.sqrt(speed(self.velocity))[:, None]
        relative = (transform * speed(c)) @ transform.T
        diagonal = speed(self.velocity)
        weight = np.diag(diagonal)
        indices = np.arange(len(diagonal)).reshape(self.shape)
        for parity in (1, -1):
            start = nv // 2 + int(parity < 0 and nv % 2)
            right = indices[:, start:].ravel()
            left = indices[:, ::-1][:, start:].ravel()
            project = np.eye(len(diagonal))[:, right] + parity * np.eye(len(diagonal))[:, left]
            project /= np.linalg.norm(project, axis=0)
            d, q = np.linalg.eigh(project.T @ relative @ project)
            keep = np.argsort(-abs(1 / d - 1))[:3]
            u = np.sqrt(diagonal)[:, None] * (project @ q[:, keep])
            weight += (u * (d[keep] - 1)) @ u.T
        scale = ns / (2 * np.pi) * np.sin(np.pi * harmonic / ns) ** 4
        return -scale * (weight @ self.metric)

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
