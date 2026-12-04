"""Score the strong-drive KBM scan against theory and matched field profiles."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import eigh_tridiagonal


def reduced_mode(ky, beta_i=0.0075, points=512, turns=5):
    """Lowest eigenpair of the published Eq. 13 quadratic form, in cs/R units."""
    theta = np.linspace(-np.pi * turns, np.pi * turns, turns * points + 1)
    spacing = theta[1] - theta[0]
    q = 1.4
    pressure_gradient = 2 * beta_i * 37.22
    alpha = q**2 * pressure_gradient

    def shear(z):
        return 0.786 * z - alpha * np.sin(z)

    def b(z):
        return ky**2 * (1 + shear(z) ** 2)

    z = theta[1:-1]
    field = 1 / (1 + 0.18 * np.cos(z))
    weight = b(z) / field
    curvature = ky * (np.cos(z) + shear(z) * np.sin(z) + pressure_gradient / (2 * field**2))
    omega_pi = ky * 37.22
    # Zero boundary values. The finite-volume stiffness uses face-centred b.
    edges = 2 * b((theta[1:] + theta[:-1]) / 2) / (beta_i * q**2 * spacing**2)
    diagonal = (edges[:-1] + edges[1:] - 4 * omega_pi * curvature / field) / weight
    off_diagonal = -edges[1:-1] / np.sqrt(weight[1:] * weight[:-1])
    eig, vec = eigh_tridiagonal(diagonal, off_diagonal, select="i", select_range=(0, 0))
    phi = np.pad(vec[:, 0] / np.sqrt(weight), 1)
    return np.sqrt(-eig[0] - (omega_pi / 2) ** 2), theta, phi


def overlap(a, b):
    return min(1.0, abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b)))


def scan(data, output):
    rows = []
    for ky in (0.05, 0.1, 0.2):
        theory_growth, theta, theory_phi = reduced_mode(ky)
        for points in (16, 32, 64):
            pair = {}
            for model in ("native", "corrected"):
                k = str(ky).lstrip("0")
                with np.load(data / f"{model}-{points}-{k}.npz") as run:
                    rate, err = run["rate"][-1], run["residual"][-1]
                    fields, z = run["fields"][-1], run["theta"]
                if model == "native" and ky == 0.05 and points >= 32:
                    # Multiple growing eigenpairs share the trace. Match the KBM by
                    # its smooth profile against the independent reduced eigenfunction.
                    candidates = []
                    for path in data.glob(f"resolved-{points}-t*-pole*.npz"):
                        with np.load(path) as pole:
                            f = pole["fields"]
                            score = overlap(f[0], np.interp(z, theta, theory_phi))
                            if score > 0.9:
                                candidates.append(
                                    (float(pole["residual"]), complex(pole["rate"]), f)
                                )
                    err, rate, fields = min(candidates, key=lambda entry: entry[0])
                assert err < 1.0e-6
                rate *= np.sqrt(2.0)
                pair[model] = fields
                rows.append(
                    {
                        "ky_rhos": ky,
                        "points_per_turn": points,
                        "model": model,
                        "gamma": rate.real,
                        "omega": rate.imag,
                        "omega_half_pi": 18.61 * ky,
                        "omega_ratio": rate.imag / (18.61 * ky),
                        "reduced_gamma": theory_growth,
                        "kinetic_residual": err,
                        "phi_overlap_reduced": overlap(fields[0], np.interp(z, theta, theory_phi)),
                    }
                )
            for row in rows[-2:]:
                for j, name in enumerate(("phi", "apar", "bpar")):
                    row[f"{name}_overlap_pair"] = overlap(pair["native"][j], pair["corrected"][j])
    with output.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    scan(args.data, args.output)
