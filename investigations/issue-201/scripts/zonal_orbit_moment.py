"""The finite-radial-wavenumber invariant P(F_M J0) on a circular Miller surface."""

import numpy as np
from scipy.special import j0, roots_legendre


def orbit_moment(geom, eps, k, nodes=96):
    """Return exp(i phase) times the orbit mean of J0 exp(-i phase), without F_M."""
    b, vel, mu = map(np.asarray, (geom["bn"], geom["vpgr"], geom["mugr"]))
    br = np.asarray(geom["rfun"]) * b
    c = b * np.asarray(geom["dfun"])[:, 0] / np.asarray(geom["gfun"])
    np.testing.assert_allclose(br, br.mean(), atol=3e-9, rtol=0)
    np.testing.assert_allclose(c, c.mean(), atol=1e-10)
    np.testing.assert_allclose(np.asarray(geom["little_g"])[:, 2], 1., atol=1e-12)

    # Integrate each half orbit on the actual Miller B(theta). Time along
    # either passing leg has measure dtheta/|v_parallel| on this surface.
    x, w = roots_legendre(nodes)
    alpha = (x + 1) * np.pi / 4
    local_phase = k * c.mean() * vel[:, None] / b
    values = np.empty((len(vel), len(mu), len(b)), dtype=complex)
    for m, moment in enumerate(mu):
        energy = vel[:, None] ** 2 + 2 * moment * b
        pitch = 2 * moment * br.mean() / energy
        trapped = pitch > 1 - eps
        turning = np.arccos(np.clip((pitch - 1) / eps, -1, 1))
        theta = np.where(trapped[..., None], turning[..., None] * np.sin(alpha), 2 * alpha)
        jac = np.where(trapped[..., None], turning[..., None] * np.cos(alpha), 2.)
        h = 1 + eps * np.cos(theta)
        field = br.mean() / h
        # Evaluate h-pitch without subtracting nearly equal numbers at a turning point.
        half_angle = turning[..., None] / 2
        distance = np.where(
            trapped[..., None],
            2*eps*np.sin(half_angle + theta/2)*np.sin(half_angle - theta/2),
            (1 - eps - pitch[..., None]) + 2*eps*np.cos(theta/2)**2,
        )
        speed = np.sqrt(energy[..., None] * distance / h)
        phase = k * c.mean() * speed / field
        factor = np.where(trapped[..., None], np.cos(phase),
                          np.exp(-1j * np.sign(vel)[:, None, None] * phase))
        measure = w * jac / speed
        gyro = j0(k * np.sqrt(2 * moment / field))
        values[:, m] = np.exp(1j * local_phase) * (
            np.sum(measure * gyro * factor, axis=-1) / measure.sum(axis=-1)
        )
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite orbit integral at the trapped/passing boundary")
    return values
