"""Finite-wavenumber stationary moment on a symmetric single-well Miller surface."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import j0, roots_legendre


def miller_well(geom):
    """Interpolate the half-turn field and radial metric and recover the drift-phase coefficient."""
    s, b = map(np.asarray, (geom["sgrid"], geom["bn"]))
    np.testing.assert_allclose(s, (np.arange(len(s)) + .5)/len(s) - .5, atol=1e-14)
    half = slice(len(s)//2, None)
    # Even, periodic surface profiles are smooth functions of -cos(2 pi s),
    # including at both midplanes where the cell-centred grid may lack nodes.
    xgrid = -np.cos(2*np.pi*s[half])

    def profile(samples):
        samples = np.asarray(samples)
        np.testing.assert_allclose(samples, samples[::-1], atol=2e-6, rtol=2e-6)
        return CubicSpline(xgrid, ((samples + samples[::-1])/2)[half])

    field = profile(b)
    radial_metric = profile(geom["little_g"][:, 2])
    if np.min(field(np.linspace(-1, 1, 4*len(b)), 1)) <= 0:
        raise ValueError("The bounce integral requires one monotone magnetic well per half turn")

    # Axisymmetry gives B D^psi = C gfun. Avoid division at the midplanes.
    mirror = np.asarray(geom["gfun"])
    drift = b*np.asarray(geom["dfun"])[:, 0]
    c = np.dot(mirror, drift)/np.dot(mirror, mirror)
    np.testing.assert_allclose(drift, c*mirror, atol=5e-5*np.max(abs(drift)), rtol=0)
    # ffun * B is constant on the Miller s grid, so dt is proportional to B ds / |v|.
    transit = b*np.asarray(geom["ffun"])
    np.testing.assert_allclose(transit, transit.mean(), rtol=1e-10)

    return field, radial_metric, c


def orbit_moment(geom, k, nodes=96):
    """Project J0 onto the zero transit/bounce harmonic in radial drift-phase coordinates."""
    field, radial_metric, c = miller_well(geom)
    b, vel, mu = map(np.asarray, (geom["bn"], geom["vpgr"], geom["mugr"]))
    xi, weights = roots_legendre(nodes)
    alpha = (xi + 1)*np.pi/4
    local_phase = k*c*vel[:, None]/b
    values = np.empty((len(vel), len(mu), len(b)), dtype=complex)
    for m, moment in enumerate(mu):
        energy = vel[:, None]**2 + 2*moment*b
        if moment == 0:
            # At zero magnetic moment v is constant and J0 is unity.
            target = np.full_like(energy, np.inf)
        else:
            target = energy/(2*moment)
        # On the separatrix the transit-time average is the value at the
        # high-field stagnation point (logarithmically divergent period).
        separatrix = np.isclose(target, field(1.), atol=0., rtol=4*np.finfo(float).eps)
        trapped = target < field(1.)
        lo, hi = np.full_like(energy, -1.), np.ones_like(energy)
        for _ in range(52):
            mid = (lo + hi)/2
            below = field(mid) < target
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        turn = np.arccos(-(lo + hi)/2)
        angle = np.where(trapped[..., None], turn[..., None]*np.sin(alpha), 2*alpha)
        jac = np.where(trapped[..., None], turn[..., None]*np.cos(alpha), 2.)
        x = -np.cos(angle)
        bn = field(x)
        speed_sq = energy[..., None] - 2*moment*bn
        # A trapped quadrature node may approach its bounce point to roundoff.
        # Evaluate B(turn)-B(x) there with the local derivative and a stable cosine difference.
        gap = 2*np.sin((turn[..., None]+angle)/2)*np.sin((turn[..., None]-angle)/2)
        near = trapped[..., None] & (gap < 1e-8)
        speed_sq = np.where(near, 2*moment*field(x, 1)*gap, speed_sq)
        resting = (energy == 0) | (target <= field(-1.))
        singular = resting | separatrix
        speed = np.sqrt(np.where(singular[..., None], 1., speed_sq))
        phase = k*c*speed/bn
        factor = np.where(trapped[..., None], np.cos(phase),
                          np.exp(-1j*np.sign(vel)[:, None, None]*phase))
        measure = weights*jac*bn/speed
        gyro = j0(k*np.sqrt(2*moment*radial_metric(x)/bn))
        mean = np.sum(measure*gyro*factor, axis=-1)/np.where(singular, 1., measure.sum(axis=-1))
        mean = np.where(separatrix, j0(k*np.sqrt(2*moment*radial_metric(1.)/field(1.))), mean)
        values[:, m] = np.where(resting, j0(k*np.sqrt(2*moment*radial_metric(-1.)/field(-1.))),
                                np.exp(1j*local_phase)*mean)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite Miller transit or bounce integral")
    return values
