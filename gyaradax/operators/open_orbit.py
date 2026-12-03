"""Energy-balanced streaming and trapping on one open, cell-centered kinetic chain."""

import jax.numpy as jnp
import numpy as np
from scipy.linalg import eigh

from gyaradax.core.state import GKPre
from gyaradax.operators.orbit import centered_derivative, weighted_adjoint


def without_native_orbit(pre, undamped):
    """Remove streaming, parallel field force and trapping, keeping the damping tables."""
    return GKPre({**dict(pre.items()), "s_upar_tab": pre["s_upar_tab"] - undamped["s_upar_tab"],
                  "s_t7_tab": jnp.zeros_like(pre["s_t7_tab"]), "utrap": jnp.zeros_like(pre["utrap"])})


def _trace(x, edge, inner):
    return 1.5 * x[..., edge, :, :] - 0.5 * x[..., inner, :, :]


def _lift(x, edge, inner, value):
    return x.at[..., edge, :, :].add(1.5 * value).at[..., inner, :, :].add(-0.5 * value)


def _sbp_derivative(x, weights):
    """Apply N^-1 (Q + B/2) with the linear face trace on a uniform grid."""
    q = centered_derivative(x, -3, 1., None)
    for edge, inner, normal in ((0, 1, -1), (-1, -2, 1)):
        q = q.at[..., edge, :, :].add(-normal * x[..., inner, :, :] / 6)
        q = q.at[..., inner, :, :].add(normal * x[..., edge, :, :] / 6)
        q = _lift(q, edge, inner, normal * _trace(x, edge, inner) / 2)
    return q / weights


def _energy_factors(pre, mass, responses, shape):
    """Factor M^(1/2) H M^(-1/2) - I into the local field columns and moment rows."""
    def cells(x):
        return np.moveaxis(np.broadcast_to(np.asarray(x), shape), 3, 0).reshape(shape[3], -1)

    m = np.sqrt(cells(mass))
    columns = np.stack([m * cells(column) for column, _ in responses], axis=-1)
    rows = np.stack([cells(row) / m for _, row in responses], axis=-1)
    if "apar_weight" in pre:
        skin = (m * cells(pre["g2f_factor"]))[..., None]
        current = (cells(pre["apar_weight"] / pre["apar_diag"]) / m)[..., None]
        columns = np.concatenate((columns, skin + columns @ (rows.swapaxes(1, 2) @ skin)), axis=-1)
        rows = np.concatenate((rows, current), axis=-1)

    # The field map is the identity off the span of these few vectors at each cell.
    triangular = np.linalg.qr(np.concatenate((columns, rows), axis=-1), mode="r")
    left, right = np.split(triangular, 2, axis=-1)
    reduced = left @ right.swapaxes(1, 2)
    skew_norm = np.linalg.norm(reduced - reduced.swapaxes(1, 2), axis=(1, 2))
    relative_skew = skew_norm / np.maximum(1., np.linalg.norm(reduced, axis=(1, 2)))
    if np.any(relative_skew > 2e-13):
        raise ValueError(f"Cell field response has relative skew {relative_skew.max():.3e}")
    if np.min(np.linalg.eigvalsh(reduced)) <= -1:
        raise ValueError("The cell free energy is not positive definite")
    return columns, rows


def _incoming_penalty(columns, rows, velocity, edge, inner, normal):
    """Return the positive characteristic face form in the scaled trace coordinates."""
    energy = (np.eye(columns.shape[1]) + 1.5 * (columns[edge] @ rows[edge].T)
              - .5 * (columns[inner] @ rows[inner].T))
    if not np.allclose(energy, energy.T, rtol=1e-10, atol=2e-13):
        raise ValueError("The face field response is not self-adjoint in kinetic quadrature")
    values, basis = eigh(energy)
    if values[0] <= 0:
        raise ValueError("The extrapolated face energy is not positive definite")
    root = (basis * np.sqrt(values)) @ basis.T
    speeds, modes = eigh((root * (normal * velocity)) @ root)
    from_trace = ((modes.T @ basis) / np.sqrt(values)) @ basis.T
    incoming = np.sqrt(np.maximum(speeds, 0))[:, None] * from_trace
    return jnp.asarray(incoming.T @ incoming)


class OpenOrbit:
    """One linear nonzonal harmonic with local field solves and zero incoming characteristics."""

    def __init__(self, pre, mass, maxwell_response):
        shape = np.broadcast_shapes(pre["bessel"].shape, mass.shape, pre["upar"].shape)
        ns = shape[-3]
        classes = np.asarray(pre["par_stencil_class"])
        if (len(shape) != 6 or shape[-2:] != (1, 1) or ns < 5
                or not np.array_equal(classes.ravel(), [0, 1] + [2] * (ns - 4) + [3, 4])):
            raise ValueError("OpenOrbit requires one open kinetic chain with at least five cells")
        if not np.all(np.isfinite(mass) & (np.asarray(mass) > 0)):
            raise ValueError("OpenOrbit requires positive kinetic quadrature")
        weights = np.ones(ns)
        weights[[0, 1, -2, -1]] = np.array([25, 23, 23, 25]) / 24
        maxwell_response = jnp.broadcast_to(maxwell_response, shape)
        self.weights = jnp.asarray(weights[:, None, None] * pre["sgr_dist"])
        self.metric = mass * self.weights
        # U(s) = a(s) V with a positive scalar and a constant signed velocity diagonal V.
        speed = pre["upar"]
        scale = jnp.max(abs(speed), axis=(0, 1, 2), keepdims=True)
        self.velocity = speed[..., :1, :, :] / scale[..., :1, :, :]
        if not np.allclose(speed, scale * self.velocity, rtol=2e-13, atol=0.) or np.any(np.asarray(scale) <= 0):
            raise ValueError("OpenOrbit requires a fixed orientation and separable streaming speed")
        self.amplitude = jnp.sqrt(scale * mass)
        self.mass = mass
        self.maxwell = maxwell_response
        self.gyro = pre["bessel"]
        self.gyro_b = pre["bpar_chi_factor"] if "bpar_weight" in pre else None
        u = self.maxwell * self.gyro
        q = -pre["phi_weight"] / pre["phi_diag"]
        axes = (0, 1, 2)
        a = 1 + jnp.sum(q * u, axis=axes)
        responses = [(u, q)]
        if self.gyro_b is not None:
            v = self.maxwell * self.gyro_b
            r = -pre["bpar_weight"] / pre["phi_diag"]
            responses.append((v, r))
            b = jnp.sum(q * v, axis=axes)
            c = jnp.sum(r * u, axis=axes)
            d = 1 + jnp.sum(r * v, axis=axes)
            det = a * d - b * c
        else:
            det = a
        if not np.all(np.isfinite(det) & (abs(det) > 1e-12)):
            raise ValueError("Singular local orbit field inverse")

        columns, rows = _energy_factors(pre, mass, responses, shape)
        velocity = np.broadcast_to(np.asarray(self.velocity), shape)[..., 0, 0, 0].ravel()
        self.faces = [
            (edge, inner, normal,
             _incoming_penalty(columns, rows, velocity, edge, inner, normal))
            for edge, inner, normal in ((0, 1, -1), (-1, -2, 1))
        ]

        field_gradient = -speed * _sbp_derivative(maxwell_response, self.weights)

        def remainder(h):
            qh = jnp.sum(q * h, axis=axes)
            if self.gyro_b is None:
                psi = self.gyro * qh / a
            else:
                rh = jnp.sum(r * h, axis=axes)
                psi = (self.gyro * (d * qh - b * rh) + self.gyro_b * (a * rh - c * qh)) / det
            f = h - maxwell_response * psi
            return field_gradient * psi + pre["utrap"] * centered_derivative(f, -5, pre["dvp"], None)

        self.remainder = remainder

    def conjugate(self, f, phi, bpar=None):
        psi = self.gyro * phi
        if self.gyro_b is not None:
            psi = psi + self.gyro_b * bpar
        return f + self.maxwell * psi

    def face_losses(self, h):
        """Return (outgoing flux, weak inflow loss) at each face in energy/time units."""
        x = self.amplitude * h
        losses = []
        for edge, inner, normal, incoming in self.faces:
            trace = _trace(x, edge, inner)
            inward = jnp.vdot(trace.ravel(), incoming @ trace.ravel()).real / 2
            signed = normal * jnp.vdot(trace, self.velocity[..., 0, :, :] * trace).real / 2
            losses.append(jnp.stack([inward - signed, inward]))
        return jnp.stack(losses)

    def __call__(self, h):
        x = self.amplitude * h
        derivative = self.velocity * _sbp_derivative(x, self.weights)
        for edge, inner, _, incoming in self.faces:
            trace = _trace(x, edge, inner)
            penalty = (incoming @ trace.ravel()).reshape(trace.shape)
            derivative = derivative - _lift(jnp.zeros_like(x), edge, inner, penalty) / self.weights
        adjoint = weighted_adjoint(self.remainder, self.metric, h)
        return self.amplitude / self.mass * derivative + (self.remainder(h) - adjoint) / 2
