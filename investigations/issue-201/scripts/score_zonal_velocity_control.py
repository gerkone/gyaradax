"""Compare coarsening the velocity grid with widening only the mirror stencil."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np


def score(coarse_path, archive):
    with np.load(coarse_path) as coarse:
        t, coarse_y = coarse["t"], coarse["y"]

    def trace(name):
        with np.load(archive / name) as data:
            np.testing.assert_array_equal(data["t"][: len(t)], t)
            return data["y"][: len(t)]

    fine = trace("off-long-True-v320-s48-t200.npz")
    wide = trace("off-long-True-v320-s48-mirror2.npz")
    references = {
        "192x640x48": trace("off-long-True-v640-s192-m48-t200.npz"),
        "384x1280x24": trace("off-long-True-v1280-s384.npz"),
    }
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["start", "end", "grid_mean", "stencil_mean", "grid_rms", "stencil_rms",
         "unexplained_rms", "trace_cosine", *[f"error_share_vs_{r}" for r in references]]
    )
    for start, end in [(40, 60), (60, 80), (80, 100), (40, 100)]:
        active = (t >= start) & (t <= end)
        grid = (coarse_y - fine)[active]
        stencil = (wide - fine)[active]
        # Trapezoidal signed means match the archived window scores. RMS and inner
        # products give every saved complex field sample equal weight.
        means = [np.trapezoid(x.real, t[active]) / (end - start) for x in (grid, stencil)]
        rms = [np.linalg.norm(x) / np.sqrt(len(x)) for x in (grid, stencil, grid - stencil)]
        cosine = np.vdot(grid, stencil).real / (np.linalg.norm(grid) * np.linalg.norm(stencil))
        shares = []
        for ref in references.values():
            power = np.abs(coarse_y - ref) ** 2
            # Assign shared window endpoints once, to the preceding window.
            selection = active if start == 40 else (active & (t > start))
            shares.append(power[selection].sum() / power[(t >= 40) & (t <= 100)].sum())
        writer.writerow([start, end, *means, *rms, cosine, *shares])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coarse_path", type=Path, help="undamped 48x160x24 trace")
    parser.add_argument("archive", type=Path, help="directory containing the velocity controls")
    args = parser.parse_args()
    score(args.coarse_path, args.archive)
