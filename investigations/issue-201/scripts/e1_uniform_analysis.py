"""Measure the straight-slab E1 scan and refined weak-wave controls."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from e1_slab_pole import slab_pole


def envelope_pole(time, signal, width, first, last):
    """Fit log amplitude and unwrapped phase of the positive-frequency wave."""
    carrier = 191.5
    centers = np.linspace(first, last, round((last-first)/0.05) + 1)
    amplitude = []
    for center in centers:
        mask = np.abs(time - center) <= width / 2
        weights = np.cos(np.pi * (time[mask] - center) / width)**12
        amplitude.append(np.average(signal[mask] * np.exp(1j * carrier * time[mask]), weights=weights))
    gamma = np.polyfit(centers, np.log(np.abs(amplitude)), 1)[0]
    offset = np.polyfit(centers, np.unwrap(np.angle(amplitude)), 1)[0]
    return complex(carrier - offset, gamma)


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("traces", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--native", action="store_true",
                        help="Analyze the uncorrected slab scan and its refined native.npz control")
    args = parser.parse_args()
    scan_method = "native" if args.native else "charge-row"
    prefix = "e1-uniform-native" if args.native else "e1-uniform"
    sys.path.insert(0, str(args.archive / "scripts/validation"))
    import electromagnetic as em
    from kinetic import uniform_dispersion

    beta = em.E1["betas"][1]
    kde = em.E1["kde"][0]
    rows = []
    controls = [("slab", "zero"), ("slab", "charge-row"), ("slab", "inverse-r"), ("circular", "charge-row")]
    if args.native:
        controls = [("slab", "native")]
    with np.load(args.traces / f"{scan_method}.npz") as reference:
        times = reference["t"]
        dt = reference["dt"]
    for geometry, method in controls:
        expected, _, _ = slab_pole(beta, kde, "theory" if method == "zero" else method)
        filename = f"{method}.npz" if geometry == "slab" else f"circular-{method}.npz"
        with np.load(args.traces / filename) as trace:
            assert trace["geometry"] == geometry and trace["control"] == method
            np.testing.assert_array_equal(trace["dt"], dt)
            np.testing.assert_array_equal(trace["t"], times)
            if geometry == "slab":
                np.testing.assert_allclose([trace["kpar"], trace["kperp"]], [1., kde*np.sqrt(beta/em.ME)])
            for field in ("apar", "phi"):
                for width in (0.45, 0.5, 0.6):
                    for first, last in ((0.4, 1.1), (0.4, 0.9), (0.6, 1.1)):
                        pole = envelope_pole(trace["t"], trace[field], width, first, last)
                        assert np.isfinite(pole)
                        rows.append(dict(geometry=geometry, control=method, dt=float(trace["dt"]), field=field,
                                         width=width, first=first, last=last, omega=pole.real,
                                         gamma=pole.imag, omega_slab_ref=expected.real, gamma_slab_ref=expected.imag))
    write_rows(args.results / f"{prefix}-controls.csv", rows)

    species = [(s["mass"], s["z"], s["temp"], s["dens"]) for s in em.SPECIES]
    rows = []
    for i, beta in enumerate(em.E1["betas"]):
        roots = em.kaw_theory_curve(em.E1["kde"], beta)
        for j, (kde, root) in enumerate(zip(em.E1["kde"], roots)):
            kx = kde*np.sqrt(beta/em.ME)
            residual = abs(uniform_dispersion(root, kx, 1., beta, species)) / kx**2
            assert residual < 1e-8, (beta, kde, root, residual)
            with np.load(args.traces / f"{i}-{j}.npz") as trace:
                assert trace["geometry"] == "slab" and trace["control"] == scan_method
                np.testing.assert_allclose([trace["kpar"], trace["kperp"], trace["beta"], trace["kde"]],
                                           [1., kde*np.sqrt(beta/em.ME), beta, kde], rtol=1e-13)
                assert all(np.isfinite(trace[key]).all() for key in ("apar", "phi", "t"))
                omega, gamma = em.fit_kaw(trace["t"], trace["apar"])
                assert np.isfinite([omega, gamma]).all()
                rows.append(dict(beta=beta, kde=kde, dt=float(trace["dt"]), omega=omega, gamma=gamma,
                                 omega_theory=root.real, gamma_theory=root.imag,
                                 dispersion_residual=residual, scored=abs(root.imag/root.real) >= 1e-3))
    write_rows(args.results / f"{prefix}-scan.csv", rows)


if __name__ == "__main__":
    main()
