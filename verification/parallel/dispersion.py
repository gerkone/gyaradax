"""Upper half-plane counts, complex field response and the slab ITG boundary."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from verification import common, wave_theory


@dataclass(frozen=True)
class Window:
    """Rectangle in frequency divided by max(1, harmonic), above the real poles."""

    width: float = 6.0
    floor: float = 0.04
    top: float = 4.0

    def __post_init__(self):
        if not (
            0 < self.floor < self.top
            and self.width > 0
            and np.isfinite([self.width, self.floor, self.top]).all()
        ):
            raise ValueError("Invalid upper half-plane window")

    def contains(self, w):
        return (abs(w.real) < self.width) & (w.imag > self.floor) & (w.imag < self.top)

    @classmethod
    def for_slab(cls, slab):
        """Include the fastest species transit scale without moving the growth floor."""
        speed = max(np.sqrt(t / m) for m, _, t, *_ in slab.point.species)
        return cls(width=6 * speed, top=4 * speed)

    def contour(self, steps):
        # cluster near the origin to retain ion-scale resolution in electron-scale windows
        x = np.sinh(np.linspace(-np.arcsinh(self.width), np.arcsinh(self.width), steps + 1))
        y = np.sinh(np.linspace(np.arcsinh(self.floor), np.arcsinh(self.top), steps + 1))
        return np.concatenate(
            [
                x[:-1] + 1j * self.floor,
                self.width + 1j * y[:-1],
                x[:0:-1] + 1j * self.top,
                -self.width + 1j * y[:0:-1],
            ]
        )


def coverage(w, j, box):
    """Count in the window and retain significant growing branches beyond its edges."""
    z = w / max(1, j)
    inside = box.contains(z)
    outside = w[(z.imag >= box.floor) & ~inside]
    return int(inside.sum()), outside


def continuum(slab, j, box):
    """Check independent contour and velocity refinements, refining an isolated zero."""
    scale = max(1, j)

    def determinant(w, order):
        return np.linalg.det(slab.dielectric(j, scale * w, order))

    def sample(w, order):
        if slab.point.drift:
            return np.concatenate([determinant(w[i : i + 64], order) for i in range(0, len(w), 64)])
        return np.array([determinant(z, order) for z in w])

    def integrate(order, steps):
        return common.winding(lambda w: sample(w, order), box.contour(steps))

    low, _ = integrate(24, 256)
    mid, _ = integrate(48, 256)
    count, moment = integrate(48, 512)
    counts = [low, mid, count]
    if len(set(counts)) != 1:
        raise ValueError(f"Inconsistent Maxwellian root counts {counts}")
    if count != 1:
        return count, None

    def residual(pair):
        z = determinant(complex(*pair), 48)
        return z.real, z.imag

    root = complex(*common.dispersion_zero(residual, [moment.real, moment.imag]))
    if not box.contains(root) or abs(determinant(root, 96)) > 1.0e-8:
        raise ValueError("Unresolved isolated continuum root")
    return count, root * scale


def channel_error(actual, reference, scale):
    """Worst relative entry error with a roundoff floor in energy-scaled coordinates."""
    denominator = np.maximum(abs(reference), np.sqrt(np.finfo(float).eps) * scale)
    return np.max(abs(actual - reference) / denominator)


def vacuum_matrix(ref):
    """Field matrix with the continuum skin susceptibility."""
    vacuum = ref.diagonal.copy()
    if "apar" in ref.slab.fields:
        from scipy.special import i0e

        p = ref.slab.point
        vacuum[1, 1] = -2 * p.k**2 / p.beta - 2 * sum(
            n * z * z / m * i0e(0.5 * m * t * (p.k / z) ** 2) for m, z, t, n, *_ in p.species
        )
    return vacuum


def polarization_errors(ref, actual, vector):
    """Compare complex ratios relative to the strongest energy-scaled reference field."""
    energy = abs(np.diag(vacuum_matrix(ref)))
    pivot = np.argmax(energy * abs(vector) ** 2)
    if actual[pivot] == 0:
        raise ValueError(f"Missing polarization anchor {ref.slab.fields[pivot]}")
    measured = actual / actual[pivot]
    target = vector / vector[pivot]
    scale = np.sqrt(energy[pivot] / energy)
    return {
        name: channel_error(x, y, unit)
        for name, x, y, unit in zip(ref.slab.fields, measured, target, scale, strict=True)
    }


def frequency_response(ref, measured, j, omega):
    """Inject an external gyrokinetic potential into each field channel at fixed frequency."""
    a = ref.resonance(j) - ref.drive
    forcing = -1j * a[:, None] * ref.lift
    identity = np.eye(len(ref.mass))

    def deposit(state):
        return (ref.charge[:, None] * state).reshape(ref.shape[0], -1, state.shape[1]).sum(axis=1)

    def solve(matrix):
        state = np.linalg.solve(-1j * omega * identity - matrix, forcing)
        return np.eye(len(ref.slab.fields)) + measured.fields @ state, deposit(state)

    rows = np.array([-1.0, -ref.slab.point.beta / 2, -ref.slab.point.beta / 2])[ref.slab.indices]
    rhs = rows[:, None] * ref.diagonal
    discrete = np.linalg.solve(ref.response(j, omega), rhs)
    charge = deposit((a / (omega - ref.resonance(j)))[:, None] * (ref.lift @ discrete))
    actual, free_charge = solve(measured.conservative)
    total, damped_charge = solve(measured.total)
    target = ref.slab.dielectric(j, omega)
    vacuum = vacuum_matrix(ref)
    maxwell = np.linalg.solve(target, rows[:, None] * vacuum)
    continuum_charge = ref.slab.charges(j, omega) @ maxwell
    energy = np.abs(np.diag(vacuum))
    field_scale = np.sqrt(energy[None, :] / energy[:, None])
    susceptibility = np.array([n * z * z / t for _, z, t, n, *_ in ref.slab.point.species])
    charge_scale = np.sqrt(susceptibility[:, None] * energy[None, :])
    return {
        "omega": omega,
        "species_charge": {
            "continuum": continuum_charge,
            "discrete": charge,
            "measured": free_charge,
            "damped": damped_charge,
        },
        "charge_identity": np.linalg.norm(free_charge - charge) / (1 + np.linalg.norm(charge)),
        "charge_velocity_error": channel_error(charge, continuum_charge, charge_scale),
        "charge_total_error": channel_error(damped_charge, continuum_charge, charge_scale),
        "identity": np.linalg.norm(actual - discrete) / np.linalg.norm(discrete),
        "velocity_error": channel_error(discrete, maxwell, field_scale),
        "total_error": channel_error(total, maxwell, field_scale),
        "continuum": maxwell,
        "discrete": discrete,
        "measured": actual,
        "damped": total,
    }


def boundary(slab, j, base, unit_drive, loss, margin):
    """Find the first bracketed significant growing mode on a predeclared K4 drive scan."""
    point = slab.point
    zeta, critical = wave_theory.marginal(point.k, 1 / point.adiabatic)

    def growth(ratio):
        return np.linalg.eigvals(base + j * ratio * unit_drive + loss).real.max() / j

    ratios = np.array([0.0, 0.5, 0.9, 0.97, 1.0, 1.03, 1.1, 1.5, 2.0])
    values = np.array([growth(r) for r in ratios])
    above = values > margin
    crossings = np.flatnonzero(np.diff(above))
    result = {
        "ratios": ratios,
        "growth_per_harmonic": values,
        "critical_drive": j * critical,
        "marginal_frequency": j * zeta,
        "margin": margin,
    }
    if len(crossings) != 1 or above[0]:
        return dict(result, unresolved="No unique onset in the sampled drive range")
    i = crossings[0]
    root = brentq(lambda r: growth(r) - margin, ratios[i], ratios[i + 1], xtol=1.0e-8)
    return dict(result, onset_ratio=root, relative_shift=root - 1)
