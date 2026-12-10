"""Conservation, Maxwellian moments and steady parallel transport at Z=1."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import eigvalsh, solve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prototypes"))
import landau
from landau import assemble, species_grid


def run(nv, nr, ratio, extent, angles, cut, sub=1):
    start = perf_counter()
    species = []
    for mass in (1, 1 / ratio):
        end = extent / np.sqrt(mass)
        v = (2 * (np.arange(nv) + 0.5) / nv - 1) * end
        r = (np.arange(nr) + 0.5) / nr * end
        # Fraction of the parallel cell inside the curved test domain.
        edge = np.sqrt(np.maximum(0, end**2 - cut*r*r))
        dv = 2 * end / nv
        width = np.minimum(v[:, None] + dv/2, edge) - np.maximum(v[:, None] - dv/2, -edge)
        species.append(species_grid(mass, 1, v, r, np.clip(width/dv, 0, 1)))
    e, i = species
    # Retain K_ee separately to measure the self-isotropization rate.
    K = assemble(species, [[0, 1], [1, 1]], angles, sub)
    Kee = assemble([e], [[1]], angles, sub)
    K[:len(e.v), :len(e.v)] += Kee
    assembly = perf_counter() - start
    weight = np.r_[e.weight, i.weight]
    root = np.sqrt(weight)
    E = [s.mass*(s.v**2 + s.r**2)/2 for s in species]
    p_e = np.r_[e.mass*e.v, np.zeros_like(i.v)]
    p_i = np.r_[np.zeros_like(e.v), i.mass*i.v]
    energy_e = np.r_[E[0]-1.5, np.zeros_like(i.v)]
    energy_i = np.r_[np.zeros_like(e.v), E[1]-1.5]
    stress = e.mass*(e.v**2 - e.r**2/2)
    expected_drag = (2/3)*np.sqrt(2/np.pi)/np.sqrt(1/e.mass + 1/i.mass)
    expected_energy = 3*expected_drag/(e.mass+i.mass)
    expected_stress = 12/(5*np.sqrt(np.pi*e.mass))
    A = K / root[:, None] / root
    invariants = np.column_stack((p_e+p_i, energy_e+energy_i,
                                  np.r_[np.ones_like(e.v), np.zeros_like(i.v)],
                                  np.r_[np.zeros_like(e.v), np.ones_like(i.v)]))
    Q, _ = np.linalg.qr(root[:, None]*invariants)
    spectrum = eigvalsh(A)
    scale = spectrum[-1]
    drive = root*np.r_[e.v, -i.v]  # choose the field sign for positive electron flow
    augmented = np.block([[A, Q], [Q.T, np.zeros((4, 4))]])
    response = solve(augmented, np.r_[drive, np.zeros(4)], assume_a="sym")[:len(weight)]
    current = drive @ response
    heat = (root[:len(e.v)]*(E[0]-2.5)*e.v) @ response[:len(e.v)]
    drag = p_e @ K @ p_e
    exchange = energy_e @ K @ energy_e
    # Time four dense applications to real and imaginary parts, per spatial cell.
    # A warm CPU matrix can fit in cache. This excludes every other RK operation.
    parts = np.column_stack((drive, response))
    K @ parts
    samples = []
    for _ in range(7):
        start = perf_counter()
        for _ in range(4):
            K @ parts
        samples.append(perf_counter() - start)
    result = dict(grid=[nv,nr], angles=angles, sub=sub, axis=landau.AXIS, coarse_cutoff=landau.COARSE_CUTOFF, extent=extent, mass_ratio=ratio, cut=cut,
                  dofs=len(weight), matrix_bytes=K.nbytes, assembly_seconds=assembly,
                  four_apply_seconds=float(np.median(samples)), spectral_radius=scale,
                  symmetry=np.linalg.norm(A-A.T)/np.linalg.norm(A),
                  null_residual=np.linalg.norm(A@Q, ord=2)/scale,
                  null_eigenvalues=(spectrum[:4]/scale).tolist(),
                  first_damped_eigenvalue=spectrum[4]/scale,
                  electron_drag_over_theory=drag/expected_drag,
                  ion_recoil_over_theory=-(p_i @ K @ p_e)/expected_drag,
                  energy_exchange_over_theory=exchange/expected_energy,
                  ion_heating_over_theory=-(energy_i @ K @ energy_e)/expected_energy,
                  self_isotropization_over_theory=(stress @ Kee @ stress)/expected_stress,
                  conductivity=current*(2/3)*np.sqrt(2/np.pi), thermal_force=heat/current,
                  drive_null_fraction=np.linalg.norm(Q.T@drive)/np.linalg.norm(drive),
                  steady_residual=np.linalg.norm(A@response-drive)/np.linalg.norm(drive))
    if not np.allclose(
        [result["ion_recoil_over_theory"], result["ion_heating_over_theory"]],
        [result["electron_drag_over_theory"], result["energy_exchange_over_theory"]],
        rtol=1e-9, atol=1e-12,
    ):
        raise AssertionError("species exchange failed to balance")
    if (result["null_residual"] > 1e-12 or result["symmetry"] > 1e-12
            or max(abs(spectrum[:4])) > scale*1e-11 or spectrum[4] <= scale*1e-12
            or result["steady_residual"] > 1e-8):
        raise AssertionError(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", nargs=2, type=int, default=(32, 12))
    parser.add_argument("--angles", type=int, default=32)
    parser.add_argument("--mass-ratio", type=float, default=0.000272)
    parser.add_argument("--extent", type=float, default=6)
    parser.add_argument("--cut", type=float, default=0)
    parser.add_argument("--sub", type=int, default=1)
    parser.add_argument("--axis", action="store_true")
    parser.add_argument("--coarse-cutoff", action="store_true")
    args = parser.parse_args()
    landau.AXIS = args.axis
    landau.COARSE_CUTOFF = args.coarse_cutoff
    print(json.dumps(run(*args.grid, args.mass_ratio, args.extent, args.angles, args.cut, args.sub)))
