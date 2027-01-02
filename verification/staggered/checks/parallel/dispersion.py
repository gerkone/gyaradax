"""Upper half-plane roots and complex field response of the Maxwellian slab."""

import numpy as np

from verification import common

# smallest growth per harmonic counted as a root, the Landau poles lie below the real axis
FLOOR = 0.04
# external frequencies per harmonic
FREQUENCIES = (0.5 + 0.5j, 1 + 0.5j, 2 + 0.5j)


def contour(slab, steps):
    """Return a closed path above the real poles out to the fastest species transit rate."""
    speed = max(np.sqrt(t / m) for m, _, t, *_ in slab.point.species)
    width, top = 6 * speed, 4 * speed
    # cluster near the origin to retain ion-scale resolution in electron-scale windows
    x = np.sinh(np.linspace(-np.arcsinh(width), np.arcsinh(width), steps + 1))
    y = np.sinh(np.linspace(np.arcsinh(FLOOR), np.arcsinh(top), steps + 1))
    return np.concatenate(
        [
            x[:-1] + 1j * FLOOR,
            width + 1j * y[:-1],
            x[:0:-1] + 1j * top,
            -width + 1j * y[:0:-1],
        ]
    )


def continuum(slab, j):
    """Count the growing roots with independent refinements and polish a single one."""
    scale = max(1, j)

    def determinant(w, order):
        return np.linalg.det(slab.dielectric(j, scale * w, order))

    def sample(w, order):
        if slab.point.drift:
            return np.concatenate([determinant(w[i : i + 64], order) for i in range(0, len(w), 64)])
        return np.array([determinant(z, order) for z in w])

    def integrate(order, steps):
        return common.winding(lambda w: sample(w, order), contour(slab, steps))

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
    if root.imag <= FLOOR or abs(determinant(root, 96)) > 1.0e-8:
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


def frequency_response(ref, rate, field, j, omega):
    """Inject an external gyrokinetic potential into each field channel at fixed frequency.

    Args:
        ref: Independent finite velocity slab.
        rate: Generator in mass coordinates.
        field: Field solve in mass coordinates.
        j: Parallel harmonic.
        omega: Complex frequency of the external potential.

    Returns:
        Largest relative errors of the total field and of the charge of every species.
    """
    forcing = -1j * (ref.resonance(j) - ref.drive)[:, None] * ref.lift
    state = np.linalg.solve(-1j * omega * np.eye(len(ref.mass)) - rate, forcing)
    total = np.eye(len(ref.slab.fields)) + field @ state
    charge = (ref.charge[:, None] * state).reshape(ref.shape[0], -1, state.shape[1]).sum(axis=1)

    rows = np.array([-1.0, -ref.slab.point.beta / 2, -ref.slab.point.beta / 2])[ref.slab.indices]
    vacuum = vacuum_matrix(ref)
    maxwell = np.linalg.solve(ref.slab.dielectric(j, omega), rows[:, None] * vacuum)
    energy = np.abs(np.diag(vacuum))
    field_scale = np.sqrt(energy[None, :] / energy[:, None])
    susceptibility = np.array([n * z * z / t for _, z, t, n, *_ in ref.slab.point.species])
    charge_scale = np.sqrt(susceptibility[:, None] * energy[None, :])
    return {
        "response": channel_error(total, maxwell, field_scale),
        "species_charge": channel_error(charge, ref.slab.charges(j, omega) @ maxwell, charge_scale),
    }
