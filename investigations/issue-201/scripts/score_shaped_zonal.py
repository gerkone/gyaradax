"""Score the two Z3 scans and the elongation-two controls against the orbit integral."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from zonal_miller_orbit import orbit_level
from zonal_reference import Z3_ELONGATION


def score(directory, stream):
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("kappa", "run", "mean_phi_80_150", "orbit_reference", "max_moment_drift",
                     "transport_moment_error", "damping_moment_error", "transport_stationary_error",
                     "damping_stationary_error"))
    for case, kappa in Z3_ELONGATION.items():
        runs = [("Z3 deck", "False-z3-deck-d0.01-t150-dt0.00625-skew-moment-curvature"),
                ("unit damping", "True-t150-skew-moment-curvature")]
        if kappa == 2:
            runs.extend([("refined unit damping", "True-v320-s64-t150-skew-moment-curvature"),
                         ("unprotected unit damping", "True-t150-skew-moment-observe")])
        reference = orbit_level(48, 512, 96, 8, case)
        for label, suffix in runs:
            level = orbit_level(48, 512, 96, 8, case, maxwellian_launch=True) if label == "Z3 deck" else reference
            with np.load(directory / f"corrected-{case}-{suffix}.npz") as a:
                t = a["t"]
                np.testing.assert_equal(t[[0, -1]], [0, 150])
                use = t >= 80
                mean = np.trapezoid(a["y"][use].real, t[use])/70
                drift = np.max(abs(a["moment"]-1))
                checks = [a.get(op+"_"+metric+"_error", "") for metric in ("moment", "stationary")
                          for op in ("transport", "damping")]
                if "curvature" in suffix:
                    np.testing.assert_array_less(drift, 1e-10)
                writer.writerow((kappa, label, mean, level, drift, *checks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    score(parser.parse_args().directory, sys.stdout)
