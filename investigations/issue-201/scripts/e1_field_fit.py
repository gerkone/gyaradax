"""Measure both field residues of the positive-frequency wave in the saved E1 traces."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("controls", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.archive.resolve() / "scripts/validation"))
    from common import matrix_pencil
    from electromagnetic import ME, fit_kaw

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["beta", "kde", "method", "t0", "omega", "gamma", "force_over_x_re", "force_over_x_im"])
    for beta in (ME, 0.1*ME):
        for kde in (0.03, 0.045597332, 0.069303891, 0.1):
            tag = f"E1_{beta:.6g}_{kde:.8g}.npz"
            traces = {s: args.archive / s / tag for s in ("plain", "inverse_r")}
            if beta == 0.1*ME and kde == 0.03:
                traces.update({s: args.controls / f"{s}.npz" for s in ("charge-row", "zero")})
            for method, path in traces.items():
                with np.load(path) as data:
                    t, phi, apar = (data[key] for key in ("t", "phi", "apar"))
                    x = float(data["kperp"])**2
                    theta = 2*np.pi/64
                    k = float(data["kpar"]) * (8*np.sin(theta)-np.sin(2*theta))/(6*theta)
                for t0 in (0.10, 0.12, 0.16):
                    _, gamma = fit_kaw(t, apar, t0)
                    # All selected weak waves use the entire pre-recurrence window.
                    assert 10/abs(gamma) > t[-1]-t0
                    mask = t >= t0
                    tt = t[mask] - t[mask][0]
                    poles, _ = matrix_pencil(apar[mask], np.mean(np.diff(tt)), 4)
                    residues = np.linalg.lstsq(np.exp(-1j*tt[:, None]*poles),
                                               np.column_stack((phi[mask], apar[mask])), rcond=None)[0]
                    idx = np.argmax(np.where(poles.real > 0, abs(residues[:, 1]), 0.))
                    omega = poles[idx]
                    h = (1 - 2*omega/k * residues[idx, 1]/residues[idx, 0])/x
                    writer.writerow([beta, kde, method, t0, omega.real, omega.imag, h.real, h.imag])


if __name__ == "__main__":
    main()
