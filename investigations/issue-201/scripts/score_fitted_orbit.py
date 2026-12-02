"""Compare fixed-grid orbit experiments with the two independent refined traces."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def score(archive, reference, results):
    references = []
    for name in ("off-long-True-v640-s192-m48-t200", "off-long-True-v1280-s384"):
        with np.load(reference / (name + ".npz")) as data:
            references.append((data["t"], data["y"]))
    rows = []
    for path in sorted(archive.glob("*-dt*.npz")):
        variant, dt = path.stem.rsplit("-dt", 1)
        with np.load(path) as data:
            t, y = data["t"], data["y"]
        with (archive / (path.stem + ".csv")).open() as source:
            metrics = {row["metric"]: float(row["value"]) for row in csv.DictReader(source)}
        row = dict(variant=variant, dt=float(dt), last_time=t[-1], **metrics)
        for start in (40, 60, 80):
            end = start + 20
            select = (t >= start) & (t <= end)
            row[f"mean_{start}_{end}"] = (
                np.trapezoid(y[select].real, t[select]) / 20 if t[-1] >= end else None
            )
        for label, (tr, yr) in zip(("192x640x48", "384x1280x24"), references, strict=True):
            np.testing.assert_array_equal(t, tr[: len(t)])
            interval = (t >= 40) & (t <= 100)
            row["rms_40_100_vs_" + label] = (
                np.mean(abs(y[interval] - yr[: len(t)][interval]) ** 2) ** 0.5
                if t[-1] >= 100
                else None
            )
        rows.append(row)
    with (results / "zonal-fitted-orbit.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    chosen = [
        ("production", "Current fourth order"),
        ("local", "Local fit"),
        ("completed", "Fit + energy balance¹"),
        ("sixth-unfitted", "Sixth order + energy balance¹"),
    ]
    selected = {r["variant"]: r for r in rows if r["dt"] == 0.00625}
    fig, ax = plt.subplots(
        1, 2, figsize=(8.6, 3.8), layout="constrained", gridspec_kw={"width_ratios": [1.15, 1]}
    )
    index = np.arange(len(chosen))
    colors = ["#505462", "#ba552b", "#99507a", "#137c82"]
    ax[0].set_yticks(index, [label for _, label in chosen])
    ax[1].set_yticks(index, [])
    for i, (name, _) in enumerate(chosen):
        row = selected[name]
        value = 100 * row["transition_all_t8"]
        ax[0].scatter(value, i, color=colors[i], s=35)
        ax[0].annotate(
            f"{value:.3g}%",
            (value, i),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
        )
        value = row["rms_40_100_vs_192x640x48"]
        if value is None:
            ax[1].text(0.00432, i, "Stopped at t = 25", va="center", fontsize=9, color=colors[i])
            continue
        ax[1].scatter(value, i, color=colors[i], s=35)
        ax[1].annotate(
            f"{value:.5f}",
            (value, i),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
        )
    ax[0].set_xscale("log")
    ax[0].set_xlim(0.1, 6.6)
    ax[1].set_xlim(0.00428, 0.00484)
    ax[0].set_xlabel("Relative distribution change at t = 8 (%)")
    ax[1].set_xlabel("RMS potential difference, t = 40–100")
    ax[0].set_title("Held-out orbit probe")
    ax[1].set_title("Difference from refined trace")
    for axis in ax:
        axis.set_ylim(3.55, -0.55)
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="y", alpha=0.18)
    fig.supxlabel(
        "¹ Both enforce the five stationary moments with a correction within each magnetic-moment plane.",
        fontsize=8,
    )
    fig.savefig(results / "zonal-fitted-orbit.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "reference", "results"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    score(args.archive, args.reference, args.results)
