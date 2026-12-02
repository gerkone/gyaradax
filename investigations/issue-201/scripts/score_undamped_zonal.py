"""Tabulate undamped grid controls and signed finite-difference source budgets."""
import argparse
import csv
from pathlib import Path

import numpy as np


def score(archive, reference, destination):
    paths = sorted(archive.glob("off-long-True-*.npz"))
    paths.extend(reference/name for name in ("off-long-True.npz", "off-long-True-s96.npz"))
    paths.extend(archive/name for name in ("stream-source.npz", "mirror-source.npz"))
    with destination.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["trace", "observable", "start", "end", "mean"])
        for path in paths:
            with np.load(path) as a:
                t, y = a["t"], a["y"].real
            labels = ["potential"]
            if path.stem.endswith("-source"):
                labels.extend(["advection_near_boundary", "advection_elsewhere"])
                if path.stem == "stream-source":
                    labels.append("parallel_electric_field")
            else:
                y = y[:, None]
            assert len(labels) == y.shape[1] and np.isfinite(y).all()
            windows = [(start, start+20) for start in range(40, int(t[-1]), 20)]
            if t[-1] >= 200:
                windows.append((80, 200))
            for start, end in windows:
                window = (t >= start) & (t <= end)
                means = np.trapezoid(y[window], t[window], axis=0)/(end-start)
                for label, mean in zip(labels, means):
                    writer.writerow([path.stem, label, start, end, mean])


def plot_budget(archive, figure):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.1, 3.8), layout="constrained")
    colors = ["#245787", "#cd7450", "#303640"]
    labels = ["Advection near boundary", "Other contributions¹", "Net change"]
    centers = np.array([0., 1.15])
    values = []
    for source in ("stream", "mirror"):
        with np.load(archive/f"{source}-source.npz") as a:
            window = a["t"] >= 80
            means = np.trapezoid(a["y"][window, 1:].real, a["t"][window], axis=0)/20
        values.append([means[0], means[1:].sum(), means.sum()])
    ax.axhline(0, color="#656b74", lw=.9)
    for i, series in enumerate(np.array(values).T):
        bars = ax.bar(centers+(i-1)*.23, series*1e3, width=.2, color=colors[i], label=labels[i])
        ax.bar_label(bars, fmt="%+.2f", padding=3, fontsize=9)
    ax.set_xticks(centers, ["Coarsen field-line derivative", "Coarsen mirror-force derivative"])
    ax.set_ylabel("Change in late zonal potential (×10⁻³)")
    ax.set_ylim(-6.7, 4.)
    ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle("Undamped orbit-advection errors have opposite signs", weight="bold")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.), ncol=3, frameon=False, fontsize=8)
    fig.supxlabel("¹ Includes the parallel electric-field contribution (−0.00000038) in the spatial control.", fontsize=8)
    fig.savefig(figure, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    score(args.archive, args.reference, args.destination)
    if args.figure:
        plot_budget(args.archive, args.figure)
