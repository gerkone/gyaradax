"""Finite-grid references for parallel operators on linked chains."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import pairwise

import numpy as np
from scipy.linalg import block_diag, eigh, eigvalsh, null_space
from scipy.special import i0e, j0, wofz

from verification import orbit_theory as ot


def _join():
    """Solve the constrained minimum-norm problem directly in skew entries."""
    w = np.array([367, 451, 285, 433, 433, 285, 451, 367]) / 384
    x = np.arange(8) - 3.5
    i, j = np.triu_indices(8, 1)
    basis = np.zeros((len(i), 8, 8))
    basis[np.arange(len(i)), i, j] = np.sqrt(w[i] * w[j])
    basis -= basis.swapaxes(1, 2).copy()
    powers = x[:, None] ** np.arange(4)
    slopes = np.column_stack((np.zeros(8), np.ones(8), 2 * x, 3 * x**2))
    target = (w[:, None] - 1) * slopes
    # cubic residual of the optimal linked rows in cell units
    target[:, 3] += w * np.array([105, 15, -45, -75, -75, -45, 15, 105]) / 221
    design = (basis @ powers).reshape(len(i), -1).T
    solution = np.linalg.lstsq(design, target.ravel(), rcond=None)[0]
    return np.einsum("i,ijk->jk", solution, basis)


@dataclass
class Chain:
    """Norm and derivative of one closure on cells ordered along the field, unit length per block."""

    ns: int
    blocks: int = 1
    closed: bool = True
    closure: str = "sbp_4_2_linked"

    def __post_init__(self):
        if self.ns < 8 or self.blocks < 1:
            raise ValueError("Expected at least one block with at least eight cells")
        if self.closure not in ("sbp_4_2_linked", "native"):
            raise ValueError(f"No reference for the closure {self.closure}")
        if self.closure == "native" and not self.closed:
            raise ValueError("The native open ends have no discrete energy balance")
        self.size = self.ns * self.blocks
        self.trace = np.zeros((2, self.size))
        if self.closure == "native":
            self.norm = np.full(self.size, 1 / self.ns)
            return
        edge = np.array([433, 285, 451, 367]) / 384
        self.norm = np.tile(np.r_[edge, np.ones(self.ns - 8), edge[::-1]], self.blocks) / self.ns
        if not self.closed:
            self.trace[0, :3] = np.array([15, -10, 3]) / 8
            self.trace[1] = self.trace[0, ::-1]

    @cached_property
    def q(self):
        """Construct ND from centred differences, moment constraints and physical traces."""
        eye = np.eye(self.size)
        upper = sum(a * np.roll(eye, k, axis=1) for k, a in [(1, 2 / 3), (2, -1 / 12)])
        if not self.closed:
            upper = np.triu(upper)
            i, j = np.triu_indices(4, 1)
            upper[i, j] = np.array([985, -316, 51, 705, -200, 597]) / 768
            upper[-1 - j, -1 - i] = upper[i, j]
        q = upper - upper.T + self.trace.T @ np.diag([-0.5, 0.5]) @ self.trace
        if self.closure == "native":
            return q
        correction = _join()
        for start in range(0 if self.closed else self.ns, self.size, self.ns):
            idx = (start + np.arange(-4, 4)) % self.size
            q[np.ix_(idx, idx)] += correction
        return q

    def form(self, method):
        return VOLUME_FORMS["native" if self.closure == "native" else method]

    def difference(self, order):
        eye = np.eye(self.size)
        if self.closed:
            eye = np.vstack((eye, eye[:order]))
        return np.diff(eye, n=order, axis=0)

    @cached_property
    def spurious(self):
        """N-orthonormal basis of the closed-chain kernel orthogonal to constants."""
        if not self.closed:
            raise ValueError("The periodic nullspace test needs a closed chain")
        root = np.sqrt(self.norm)
        a = np.vstack((self.q / root, root))
        return null_space(a, rcond=1e-12) / root[:, None]

    @cached_property
    def roughness(self):
        d = self.difference(3)
        return d.T @ d

    @cached_property
    def max_roughness(self):
        k = self.size - 1
        return eigvalsh(self.roughness, np.diag(self.norm), subset_by_index=[k, k])[0]

    def diagnostics(self, u):
        """Sum over energy coordinates, with the last axis in physical chain order."""
        u = np.asarray(u)
        if u.ndim == 0 or u.shape[-1] != self.size:
            raise ValueError("Expected a complete chain on the last axis")
        u = u.reshape(-1, self.size)
        power = np.sum(abs(u) ** 2 * self.norm)
        if not np.isfinite(power) or power <= 0:
            raise ValueError("Undefined fractions for empty or nonfinite profiles")
        work = np.sum(
            abs(np.diff(u, n=3, axis=-1, append=u[:, :3] if self.closed else u[:, :0])) ** 2
        )
        out = {"chi6_sbp": work / (self.max_roughness * power)}
        if self.closed:
            grid = np.sum(abs(u) ** 2)
            band = abs(np.fft.fftfreq(self.size)) >= 3 / 8
            spectrum = np.fft.fft(u, norm="ortho")
            out.update(
                chi6=work / (64 * grid),
                high=np.sum(abs(spectrum[:, band]) ** 2) / grid,
                null=np.sum(abs((u * self.norm) @ self.spurious) ** 2) / power,
            )
        return out


class Polarizations:
    """P4 waves normalized to unit g*Mh with both field responses included."""

    def __init__(self, axis_correction=False):
        meta = {
            "case": "P4",
            "ns": 16,
            "nvpar": 2,
            "nmu": 4,
            "vpmax": 2.0,
            "axis_correction": axis_correction,
        }
        waves = ot.packet_waves(meta)
        self.c = np.array([w[0] for w in waves])
        g = np.column_stack([w[1].ravel() for w in waves])
        fields = np.array([w[2:] for w in waves]).T
        mu = ot.grid(meta)[2]
        fm = np.exp(-1 - 2 * mu) / np.pi**1.5
        weight = np.sqrt(2 * mu)
        if axis_correction:
            weight *= ot.axis_factors(len(mu))
        root = np.tile(np.sqrt(weight / fm), 4)[:, None]
        v = np.repeat([-1.0, 1.0, -5.0, 5.0], 4)[:, None]
        # v h = c g on a travelling characteristic
        h = g * self.c / v
        scale = np.sqrt(np.sum(root**2 * g * h, axis=0))
        self.g = g / scale
        self.fields = fields / scale
        self.project = (root**2 * h / scale).T
        np.testing.assert_allclose(self.project @ self.g, np.eye(4), atol=1e-13)
        self.speed = abs(v)
        odd = (h.reshape(2, 2, 4, 4) - h.reshape(2, 2, 4, 4)[:, ::-1]) / 2
        even = (g.reshape(2, 2, 4, 4) + g.reshape(2, 2, 4, 4)[:, ::-1]) / 2
        self.f = root * (even + odd).reshape(g.shape) / scale
        self.physical = self.f / root

    def matrices(self, chain, form):
        """Return the norm-weighted central stage with SAT, volume loss and face loss."""
        c = self.c
        left, right = chain.trace
        a, b = np.outer(left, left), np.outer(right, right)
        central = -np.kron(np.diag(c), chain.q)
        central -= np.kron(np.diag(c.clip(min=0)), a)
        central += np.kron(np.diag(c.clip(max=0)), b)
        matrix = form.wave_power(self)
        d = chain.difference(form.order)
        return central, np.kron(matrix, d.T @ d), np.kron(np.diag(abs(c)), a + b)


def carrier(chain):
    """Use the exact extra null vector when present, otherwise the highest harmonic."""
    if chain.spurious.shape[1]:
        return chain.spurious[:, 0]
    return np.exp(2j * np.pi * (chain.size // 2) * np.arange(chain.size) / chain.size)


def kinetic_modes(chain):
    """Pair each target harmonic with its derivative eigenvalue and normalized profile."""

    yield "constant", 0, 0.0, np.ones(chain.size)
    if chain.spurious.shape[1]:
        yield "null", chain.size // 2, 0.0, carrier(chain)
    k, basis = eigh(-1j * chain.q, np.diag(chain.norm))
    for label, harmonic in (("resolved", 1), ("edge", (chain.size - 1) // 2)):
        target = np.exp(2j * np.pi * harmonic * np.arange(chain.size) / chain.size)
        index = np.argmax(abs(basis.conj().T @ (chain.norm * target)) * (abs(k) > 1e-10))
        yield label, harmonic, k[index], basis[:, index]


def charge_response(k, me, nv, nm, vmax, axis_correction=False):
    """Independent velocity quadrature, polarization and charge in kinetic energy coordinates."""
    v = (2 * (np.arange(nv) + 0.5) / nv - 1) * vmax
    u = (np.arange(nm) + 0.5) * vmax / nm
    fm = np.exp(-(v[:, None] ** 2) - u**2) / np.pi**1.5
    weight = 4 * np.pi * u * vmax**2 / (nv * nm)
    if axis_correction:
        weight *= ot.axis_factors(nm)
    mass = np.array([1.0, me])
    b = 0.5 * np.asarray(k)[..., None] ** 2 * mass
    polar = (1 - i0e(b)).sum(axis=-1)
    gyro = j0(np.sqrt(2 * b[..., None]) * u) * np.array([[1], [-1]])
    charge = gyro[..., None, :] * np.sqrt(fm * weight)
    return v, u, np.sqrt(fm / weight), charge, polar


def electrostatic_stage(chain, form, k, me, scale, strength):
    """CB6 and CB9. Return field and RHS matrices in cell-major kinetic coordinates.

    The two signs of parallel velocity share one perpendicular node per species.
    The local energy Hessian is I + b b^T / P, with charge row b and polarization P.
    """

    n = chain.size
    _, _, _, b, polar = charge_response(k, me, 2, 1, 2.0)
    b = b.reshape(n, 4)
    h = np.eye(4) + b[:, :, None] * b[:, None, :] / polar[:, None, None]
    v = np.array([-1, 1, -1 / np.sqrt(me), 1 / np.sqrt(me)])
    metric = block_diag(*h)
    field = block_diag(*(b / polar[:, None]))
    central = -np.kron(chain.q, np.diag(v)) @ metric
    volume = form.electrostatic(chain.difference(form.order), h, v)
    factor = scale / np.repeat(chain.norm, 4)[:, None]
    return b, polar, field, factor * central, factor * strength * volume


def _raw(d, h, v):
    return np.kron(d.T @ d, np.diag(abs(v))) / 12


def _curvature(d, h, v):
    return block_diag(*np.linalg.inv(h)) @ _raw(d, h, v)


def _characteristic(d, h, v):
    """Average adjacent absolute flux matrices in kinetic coordinates at each midpoint."""
    flux = []
    for local in h:
        w, u = np.linalg.eigh(local)
        root = (u * np.sqrt(w)) @ u.T
        inv = (u / np.sqrt(w)) @ u.T
        lam, basis = np.linalg.eigh((root * v) @ root)
        lift = inv @ basis
        flux.append((lift * abs(lam)) @ lift.T)
    # forward third differences have their midpoint between cells i+1 and i+2
    average = (np.roll(flux, -1, axis=0) + np.roll(flux, -2, axis=0)) / 2
    d = np.kron(d, np.eye(len(v)))
    return d.T @ block_diag(*average) @ d @ block_diag(*h) / 64


@dataclass(frozen=True)
class VolumeForm:
    """Unit-strength weak forms on P4 polarizations and electrostatic kinetic coordinates."""

    order: int
    wave_power: Callable
    electrostatic: Callable
    nyquist_rates: Callable | None = None


VOLUME_FORMS = {
    "native": VolumeForm(
        2,
        lambda w: w.project @ (w.speed * w.physical) / 12,
        _raw,
        lambda n, me, d: (4 / 3) * d * n / (2 * np.pi) * np.array([1, 1 / np.sqrt(me)]),
    ),
    "curvature": VolumeForm(2, lambda w: w.f.T @ (w.speed * w.f) / 12, _curvature),
    "upwind": VolumeForm(3, lambda w: np.diag(abs(w.c)) / 64, _characteristic),
}


@lru_cache(maxsize=32)
def drift_response(point, kpar, order):
    """Integrate the CB7 Maxwellian analytically in v_parallel above the real axis."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    y = (np.arange(48)[:, None] + (nodes + 1) / 2).ravel()
    weight = np.tile(weights / 2, 48) * np.exp(-y)
    species = []
    for mass, charge, temp, density, rn, rt in point.species:
        a = point.k * temp / charge
        b = kpar * np.sqrt(temp / mass)
        gyro = j0(point.k * np.sqrt(mass * temp * y) / charge)
        species.append((a, b, rn, rt, density * charge**2 / temp, weight * gyro**2))

    def response(w):
        w = np.asarray(w)[..., None]
        terms = []
        for a, b, rn, rt, scale, quadrature in species:
            gap = np.sqrt(b**2 + 4 * a * (w - a * y / 2))
            integral = rt
            for pole in (-gap, gap):
                v = (pole - b) / (2 * a)
                side = np.sign(v.imag)
                z = side * 1j * np.sqrt(np.pi) * wofz(side * v)
                integral = integral - (w - a * (rn + rt * (v**2 + y - 1.5))) * z / pole
            terms.append(scale * (integral @ quadrature - 1))
        return np.array(terms)

    return response


CB7_FLOOR = 0.04


@lru_cache(maxsize=128)
def growing_drift(point, kpar):
    """Count and locate the isolated growing CB7 branch by the argument principle."""
    from verification.common import dispersion_zero, winding

    low = 1j * CB7_FLOOR
    corners = (-12 + low, 12 + low, 12 + 6j, -12 + 6j, -12 + low)

    def integrate(order, spacing):
        response = drift_response(point, kpar, order)
        contour = np.concatenate(
            [
                np.linspace(a, b, int(np.ceil(abs(b - a) / spacing)), endpoint=False)
                for a, b in pairwise(corners)
            ]
        )

        def sample(w):
            return np.concatenate(
                [response(w[i : i + 64]).sum(axis=0) for i in range(0, len(w), 64)]
            )

        return winding(sample, contour)

    coarse, guess = integrate(12, 0.04)
    refined, _ = integrate(24, 0.04)
    count, fine_guess = integrate(24, 0.02)
    if not coarse == refined == count:
        raise ValueError(f"Inconsistent CB7 counts {coarse}, {refined}, {count}")
    if count != 1:
        return count, None, None
    roots = []
    for order, initial in ((12, guess), (24, fine_guess)):
        response = drift_response(point, kpar, order)

        def residual(pair, response=response):
            value = response(complex(*pair)).sum()
            return value.real, value.imag

        root = complex(*dispersion_zero(residual, [initial.real, initial.imag]))
        if not (-12 < root.real < 12 and CB7_FLOOR < root.imag < 6):
            raise ValueError("CB7 root outside the counted region")
        roots.append(root)
    if abs(roots[1] - roots[0]) > 1e-8:
        raise ValueError("Unresolved CB7 Maxwellian quadrature")
    # convert the electron field residual to the gyroaveraged physical charge
    electron = response(root)[1] + 1 - i0e(point.species[1][0] * point.k**2 / 2)
    return count, root, electron


def growing_roots(poles, residues):
    """Isolate competing roots of 1 - sum(residue / (w - pole)) with real poles.

    Cover the upper half-plane in descending strips. The linear Taylor polynomial
    on a disk enclosing each box either excludes zeros or isolates one by Rouché's
    theorem. Subdivide inconclusive boxes. Keep all roots at least half as fast
    as the fastest, independently of any initial guess.
    """
    from verification.common import dispersion_zero

    p, a = poles.ravel(), residues.ravel()
    if not (a.min() < 0 < a.max()):
        raise ValueError("No growing root for single-sign residues")
    weights = abs(a)
    bound = np.max(abs(p)) + weights.sum()
    roots = []

    def equation(pair):
        residual = 1 - np.sum(a / (complex(*pair) - p))
        return residual.real, residual.imag

    def resolved(c, dx, dy):
        """Exclude an empty box or record the sole zero of its enclosing disk."""
        # inflate the disk so that roots on box corners lie strictly inside
        radius = np.hypot(dx, dy) * 1.125
        if radius >= c.imag:
            distance = np.maximum(abs(c.real - p) - dx, c.imag - dy)
            return np.sum(weights / distance) < 1

        delta = c - p
        term = a / delta
        value = 1 - term.sum()
        derivative = term / delta
        slope = derivative.sum()
        error = radius**2 * np.sum(abs(derivative)) / (c.imag - radius)
        if abs(value) > radius * abs(slope) + error:
            return True
        if radius * abs(slope) <= abs(value) + error:
            return False
        if any(abs(w - c) <= radius for w in roots):
            return True
        guess = c - value / slope
        w = complex(*dispersion_zero(equation, [guess.real, guess.imag]))
        if abs(w - c) > radius:
            return False
        roots.append(w)
        return True

    upper = bound
    remaining = 100_000
    while True:
        lower = upper / 2
        boxes = [(0.75j * upper, bound, upper / 4)]
        while boxes:
            remaining -= 1
            if remaining < 0:
                raise ValueError("Kinetic root search exhausted its subdivision budget")
            c, dx, dy = boxes.pop()
            if resolved(c, dx, dy):
                continue
            if max(dx, dy) < 1e-12 * bound:
                raise ValueError("Unresolved kinetic root cluster")
            if dx >= dy:
                dx /= 2
                offset = dx
            else:
                dy /= 2
                offset = 1j * dy
            boxes.extend([(c - offset, dx, dy), (c + offset, dx, dy)])
        roots.sort(key=lambda w: -w.imag)
        if roots and lower <= roots[0].imag / 2:
            return [w for w in roots if w.imag >= roots[0].imag / 2]
        upper = lower


def kinetic_roots(point, kpar, v, u, b, polar):
    """CB7 growing frequencies and the fastest unit-potential distribution."""
    me = point.species[1][0]
    z = np.array([1, -1])[:, None, None]
    energy = v[:, None] ** 2 + u**2
    drift = point.k * point.drift * z * (v[:, None] ** 2 + u**2 / 2)
    resonance = drift + kpar * v[None, :, None] / np.sqrt(np.array([1, me]))[:, None, None]
    drive = point.k * z * np.array([s[5] for s in point.species])[:, None, None] * (energy - 1.5)

    numerator = b * (resonance - drive)
    roots = growing_roots(resonance, b * numerator / polar)
    return roots, numerator / (roots[0] - resonance)
