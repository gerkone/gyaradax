"""Upper half-plane counts, complex field response and the slab ITG boundary."""

from dataclasses import dataclass
from itertools import pairwise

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

    def contour(self, steps):
        a, b = self.width, 1j * self.floor
        c = 1j * self.top
        return np.concatenate(
            [
                np.linspace(x, y, steps, endpoint=False)
                for x, y in pairwise((b - a, b + a, c + a, c - a, b - a))
            ]
        )


def continuum(slab, j, box):
    """Check independent contour and velocity refinements, refining an isolated zero."""
    scale = max(1, j)

    def determinant(w, order):
        return np.linalg.det(slab.dielectric(j, scale * w, order))

    counts = []
    for order, steps in ((24, 256), (48, 256), (48, 512)):
        contour = box.contour(steps)
        if slab.point.drift:
            values = np.concatenate(
                [determinant(contour[i : i + 64], order) for i in range(0, len(contour), 64)]
            )
        else:
            values = np.array([determinant(w, order) for w in contour])
        count, moment = common.winding(values, contour)
        counts.append(count)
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
    # the Maxwellian drive uses the continuum skin susceptibility
    vacuum = ref.diagonal.copy()
    if "apar" in ref.slab.fields:
        from scipy.special import i0e

        p = ref.slab.point
        vacuum[1, 1] = -2 * p.k**2 / p.beta - 2 * sum(
            n * z * z / m * i0e(0.5 * m * t * (p.k / z) ** 2) for m, z, t, n, *_ in p.species
        )
    maxwell = np.linalg.solve(target, rows[:, None] * vacuum)
    continuum_charge = ref.slab.charges(j, omega) @ maxwell
    return {
        "omega": omega,
        "species_charge": {
            "continuum": continuum_charge,
            "discrete": charge,
            "measured": free_charge,
            "damped": damped_charge,
        },
        "charge_identity": np.linalg.norm(free_charge - charge) / (1 + np.linalg.norm(charge)),
        "charge_velocity_error": np.linalg.norm(charge - continuum_charge)
        / (1 + np.linalg.norm(continuum_charge)),
        "charge_total_error": np.linalg.norm(damped_charge - continuum_charge)
        / (1 + np.linalg.norm(continuum_charge)),
        "identity": np.linalg.norm(actual - discrete) / np.linalg.norm(discrete),
        "velocity_error": np.linalg.norm(discrete - maxwell) / np.linalg.norm(maxwell),
        "total_error": np.linalg.norm(total - maxwell) / np.linalg.norm(maxwell),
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
