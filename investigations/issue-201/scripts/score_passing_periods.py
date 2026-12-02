"""Measure the late zonal field produced by three periods of barely passing damping."""
import argparse
import csv
from pathlib import Path

import numpy as np


def score(archive, destination):
    with destination.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["ns", "nvpar", "mean_start", "mean_end", "source_0_to_5",
                         "source_5_to_10", "source_10_onward", "passing_sum",
                         "other_pitch", "native_minus_off"])
        for ns, nv, suffix in [(48, 160, ""), (48, 320, "-v320"), (96, 160, "-s96")]:
            with np.load(archive / f"passing-periods{suffix}.npz") as data:
                t, y = data["t"], data["y"]
                np.testing.assert_array_equal(data["passing_source_edges"], [0, 5, 10, 100])
            np.testing.assert_array_equal(y[t <= 5, 4], 0.)
            np.testing.assert_array_equal(y[t <= 10, 5], 0.)
            for start in [40, 60, 80]:
                end = start + 20
                window = (t >= start) & (t <= end)
                mean = np.trapezoid(y[window].real, t[window], axis=0) / (end - start)
                passing = mean[3:6]
                writer.writerow([ns, nv, start, end, *passing, passing.sum(),
                                 mean[[1, 2, 6, 7]].sum(), mean[1:].sum()])


def plot(csv_path, figure):
    import matplotlib.pyplot as plt

    with csv_path.open() as table:
        rows = [r for r in csv.DictReader(table) if r["mean_start"] == "80"]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(6.8, 3.8), layout="constrained")
    periods = [("source_0_to_5", "0–5"), ("source_5_to_10", "5–10"),
               ("source_10_onward", "10–100")]
    for j, (key, label) in enumerate(periods):
        values = [1e3 * float(row[key]) for row in rows]
        bars = ax.bar(x + .25*(j-1), values, .24, label=label)
        ax.bar_label(bars, fmt="%+.2f", padding=3, fontsize=8)
    ax.axhline(0., color="0.35", lw=.8)
    ax.set_xticks(x, [f"{r['ns']} × {r['nvpar']}" for r in rows])
    ax.set_xlabel("Field-line cells × parallel velocities")
    ax.set_ylabel("Signed change in late potential (×10⁻³)")
    ax.legend(title="Time of damping source", ncol=3, frameon=False)
    ax.margins(y=.18)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(figure, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    score(args.archive, args.destination)
    if args.figure:
        plot(args.destination, args.figure)
