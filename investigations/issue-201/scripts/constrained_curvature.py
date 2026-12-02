"""Dense verification of constrained curvature on a small circular Miller orbit grid."""
import argparse

import numpy as np
from scipy.linalg import cho_factor, cho_solve, orth, solve

from zonal_orbit_grid import build


def verify(energies, pitches, nodes, modes):
    grid = build(energies, pitches, nodes, modes, damping=0.1)
    response = grid.response
    q = grid.susceptibility
    identity = np.eye(len(response))
    metric = identity + response @ solve(q, response.conj().T, assume_a="pos")
    factor = cho_factor(metric)
    curvature = np.sqrt(-grid.eigenvalue.real)
    orbit_means = identity[:, ::nodes]
    stationary = cho_solve(factor, orbit_means)

    # Every drift-phase-corrected orbit mean is invariant. Remove just the
    # curvature directions these equilibria occupy, in the loss quadrature.
    # B annihilates the bare orbit means. Woodbury therefore evaluates B S
    # directly from the small field solve without differencing nearby states.
    stationary_potential = solve(q + response.conj().T @ response,
                                 response[::nodes].conj().T, assume_a="pos")
    stationary_curvature = -(curvature[:, None] * response) @ stationary_potential
    basis = orth(stationary_curvature)
    residual = np.diag(curvature) - (basis @ basis.conj().T) * curvature
    damping = -cho_solve(factor, residual.conj().T @ residual)
    transport = (1j * grid.eigenvalue.imag[:, None]) * metric
    generator = transport + damping
    scale = np.linalg.norm(generator)
    right_error = np.linalg.norm(generator @ stationary) / (scale*np.linalg.norm(stationary))
    left_error = np.linalg.norm(orbit_means.T @ generator) / (scale*np.linalg.norm(orbit_means))
    work_error = np.linalg.norm(metric @ damping + residual.conj().T @ residual)
    work_error /= np.linalg.norm(residual.conj().T @ residual)
    np.testing.assert_array_less([left_error, right_error, work_error], 1e-10)

    launch = response[:, 0]
    potential = solve(q, response.conj().T, assume_a="pos")
    measure = grid.surface_average @ potential
    reference = grid.surface_average @ grid.stationary() / (measure @ launch)
    # Implicit midpoint for the full initial state, without supplying a residual
    # value or subtracting its known stationary component from the trajectory.
    dt = 0.5
    advance = solve(identity - 0.5*dt*generator, identity + 0.5*dt*generator)
    late = np.linalg.matrix_power(advance, 80000) @ launch
    field = measure @ late / (measure @ launch)
    moment_change = np.linalg.norm((late-launch)[::nodes]) / np.linalg.norm(launch[::nodes])
    print(f"orbit states {stationary.shape[1]}, curvature rank removed {basis.shape[1]}, "
          f"raw curvature rank {np.count_nonzero(curvature)}")
    print(f"left defect {left_error:.3e}, right defect {right_error:.3e}, "
          f"work defect {work_error:.3e}, relative orbit moment change {moment_change:.3e}")
    print(f"matched stationary field {reference.real:.10f}, "
          f"field at 40000 {field.real:.10f}, absolute difference {abs(field-reference):.3e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in [("energies", 4), ("pitches", 4), ("nodes", 8), ("modes", 2)]:
        parser.add_argument("--"+name, type=int, default=default)
    args = parser.parse_args()
    verify(**vars(args))
