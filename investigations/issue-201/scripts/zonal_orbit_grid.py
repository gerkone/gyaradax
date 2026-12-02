"""Finite-orbit evolution of the collisionless circular Miller density launch (CPU)."""
import argparse
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, lu_factor, lu_solve
from scipy.special import i0e, j0, roots_genlaguerre, roots_legendre

from zonal_reference import CASES, gyaradax_setup


def field_basis(theta, modes):
    harmonics = theta[..., None] * np.arange(1, modes + 1)
    return np.concatenate([np.ones_like(theta[..., None]), np.cos(harmonics),
                           np.sin(harmonics)], axis=-1)


def orbit_nodes(pitch, trapped, eps, n):
    """Return full-period theta, signed pitch cosine, and integral of dtheta/|xi|."""
    # Tabulate travel time on a quarter bounce or half transit. Midpoints
    # avoid the removable 0/0 at the turning point in the trapped integrand.
    panels = max(2048, 8*n)
    u = (np.arange(panels) + .5) / panels
    turn = np.arccos((pitch - 1)/eps) if trapped else np.pi
    if trapped:
        alpha = u * np.pi/2
        theta = turn*np.sin(alpha)
        h = 1 + eps*np.cos(theta)
        # 1 - sin(alpha) evaluated without endpoint cancellation.
        gap = turn * 2*np.sin((np.pi/2 - alpha)/2)**2
        xi = np.sqrt(2*eps*np.sin((turn+theta)/2)*np.sin(gap/2)/h)
        density = turn * np.pi/2 * np.cos(alpha)/xi
    else:
        theta = turn*u
        density = turn / np.sqrt(1 - pitch/(1 + eps*np.cos(theta)))
    edges = np.r_[0., np.cumsum(density)/panels]
    cycle = np.arange(n)/n
    if trapped:
        segment = 1 - np.abs((4*cycle + 1) % 4 - 2)
        sign = np.where((cycle < .25) | (cycle >= .75), 1., -1.)
        period = 4*edges[-1]
    else:
        segment = 2*((cycle + .5) % 1 - .5)
        sign = 1.
        period = 2*edges[-1]
    u_node = np.interp(np.abs(segment)*edges[-1], edges, np.linspace(0, 1, panels+1))
    angle = turn * (np.sin(u_node*np.pi/2) if trapped else u_node)
    theta = np.sign(segment)*angle
    xi = np.sqrt(np.maximum(0., 1 - pitch/(1 + eps*np.cos(theta))))
    if trapped:
        xi[np.abs(segment) == 1] = 0.
    return theta, sign*xi, period


@dataclass
class OrbitGrid:
    # Coordinates are unitary FFT coefficients of sqrt(weight) exp(-i chi) f/F_M.
    response: np.ndarray
    eigenvalue: np.ndarray
    susceptibility: np.ndarray
    surface_average: np.ndarray
    n: int

    def stationary(self):
        blocks = self.response.reshape(-1, self.n, len(self.surface_average))
        mean = blocks[:, 0]
        varying = blocks[:, 1:].reshape(-1, len(self.surface_average))
        charge = mean.conj().T @ mean[:, 0]
        return np.linalg.solve(self.susceptibility + varying.conj().T @ varying, charge)


def build(energy_count, pitch_count, n, modes, damping, energy_rule="laguerre"):
    _, eps, k = CASES["long"]
    geom, _ = gyaradax_setup("long", fine=True)
    b = np.asarray(geom["bn"])
    br_surface = b * np.asarray(geom["rfun"])
    drift_primitive = b * np.asarray(geom["dfun"])[:, 0] / np.asarray(geom["gfun"])
    br, c = br_surface.mean(), drift_primitive.mean()
    np.testing.assert_allclose(br_surface, br, rtol=0, atol=3e-9)
    np.testing.assert_allclose(drift_primitive, c, rtol=0, atol=1e-10)
    # ds/dtheta = R/(2 pi), ffun = bups/B on the circular Miller surface.
    angular_speed = float(2*np.pi*np.mean(b*geom["ffun"])/br)
    if energy_rule == "speed":
        # Uniform speed spacing resolves the transit phase, proportional to
        # sqrt(E) t. The omitted Maxwellian mass above seven thermal speeds is < 5e-21.
        dv = 7/energy_count
        v = (np.arange(energy_count) + .5)*dv
        energy = v**2
        we = 2*dv*energy*np.exp(-energy)
    elif energy_rule == "laguerre":
        energy, we = roots_genlaguerre(energy_count, .5)
    else:
        raise ValueError(f"unknown energy quadrature {energy_rule!r}")
    nodes, weights = roots_legendre(pitch_count)
    xi_grid = 2*np.pi*np.fft.fftfreq(n)
    symbol = (-1j*(8*np.sin(xi_grid)-np.sin(2*xi_grid))/6
              - 16*damping*np.sin(xi_grid/2)**4)
    response, eigenvalue = [], []
    total = 0.
    for low, high, trapped in [(0., 1-eps, False), (1-eps, 1+eps, True)]:
        for x, w in zip(nodes, weights):
            alpha = (x+1)*np.pi/4
            pitch = low + (high-low)*np.sin(alpha)**2
            wp = w*(high-low)*np.pi/4*np.sin(2*alpha)
            theta, xi, period = orbit_nodes(pitch, trapped, eps, n)
            h = 1 + eps*np.cos(theta)
            field = br/h
            speed = np.sqrt(energy[:, None])
            gyro = j0(k*speed*np.sqrt(pitch/h)/field)
            mass = we*wp*period
            for sign in ([1] if trapped else [1, -1]):
                phase = k*c*speed*sign*xi/field
                lift = (np.sqrt(mass[:, None]/n)*np.exp(-1j*phase)*gyro)[..., None]
                lift = lift*field_basis(sign*theta, modes)
                response.append(np.fft.fft(lift, axis=1, norm="ortho"))
                eigenvalue.append(symbol * (n*angular_speed*speed/period))
                total += mass.sum()

    theta = np.linspace(-np.pi, np.pi, 2048, endpoint=False)
    h = 1 + eps*np.cos(theta)
    basis = field_basis(theta, modes)
    avg = h @ basis / len(h)
    gamma = i0e(.5*(k*h/br)**2)
    q = basis.T @ ((h*(2-gamma)/len(h))[:, None]*basis) - np.outer(avg, avg)
    r = np.concatenate(response).reshape(-1, len(avg)) / np.sqrt(total)
    return OrbitGrid(r, np.concatenate(eigenvalue).ravel(), q, avg, n)


def evolve(grid, dt, steps):
    """Implicit midpoint with a field-sized solve after eliminating the orbit harmonics."""
    r, q = grid.response, grid.susceptibility
    deposit = np.ascontiguousarray(r.conj().T)
    q_factor = cho_factor(q)
    f = r[:, 0].copy()
    initial_means = f[::grid.n].copy()
    field = cho_solve(q_factor, deposit @ f)
    normalization = grid.surface_average @ field
    target = grid.surface_average @ grid.stationary() / normalization

    def energy(state, potential):
        return .5*(np.vdot(state, state) + np.vdot(potential, q @ potential)).real

    initial_energy = energy(f, field)
    trace = np.empty((steps+1, 3))
    trace[0] = [0., 1., 1.]
    if steps == 0:
        return target.real, trace

    # Midpoint delta = (dt K/2)/(1-dt K/2) (f + R phi_mid).
    z = .5*dt*grid.eigenvalue
    inverse = 1/(1-z)
    gain = z*inverse
    field_factor = lu_factor(q - deposit @ (gain[:, None]*r))
    for step in range(1, steps+1):
        mid = lu_solve(field_factor, deposit @ (inverse*f))
        f += 2*gain*(f + r @ mid)
        field = cho_solve(q_factor, deposit @ f)
        trace[step] = [step*dt, (grid.surface_average @ field / normalization).real,
                       energy(f, field)/initial_energy]
    np.testing.assert_array_equal(f[::grid.n], initial_means)
    return target.real, trace


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name, default in [('energy', 8), ('pitch', 12), ('nodes', 16), ('modes', 3)]:
        p.add_argument('--'+name, type=int, default=default)
    p.add_argument('--energy-rule', choices=['laguerre', 'speed'], default='laguerre')
    p.add_argument('--damping', type=float, default=.1)
    p.add_argument('--dt', type=float, default=.125)
    p.add_argument('--steps', type=int, default=800)
    p.add_argument('--trace', help="CSV output path")
    a = p.parse_args()
    if min(a.energy, a.pitch) < 1 or a.nodes < 5 or a.modes < 0 or a.steps < 0 or a.dt <= 0 or a.damping < 0:
        p.error("invalid grid, damping, or integration interval")
    grid = build(a.energy, a.pitch, a.nodes, a.modes, a.damping, a.energy_rule)
    target, trace = evolve(grid, a.dt, a.steps)
    print(f"stationary={target:.10f} final={trace[-1,1]:.10f} "
          f"max_energy_rise={np.diff(trace[:,2]).max(initial=0.):.3e}")
    if a.trace:
        np.savetxt(a.trace, trace, delimiter=",", header="time,normalized_field,normalized_energy", comments="")
