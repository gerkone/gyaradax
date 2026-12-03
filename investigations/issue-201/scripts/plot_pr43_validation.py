"""Rebuild the PR 43 benchmark comparison from the recorded measurements."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

RESULTS = Path(__file__).resolve().parents[1] / "results"
SOLVERS = {
    "rerun": ("Gyaradax rerun", "#007570", "o"),
    "native": ("Native Gyaradax", "#33588c", "s"),
    "CGYRO": ("CGYRO", "#b94c19", "^"),
}
FAMILIES = {
    "C1": "Zonal decay", "S1": "Slowing down", "S2": "Moments & relaxation",
    "Z1": "Aspect ratio", "Z2": "Radial wavenumber", "Z3": "Elongation",
    "Z4": "GAM", "K1": "Ion acoustic", "E1": "Shear Alfvén",
}


def read(name):
    with (RESULTS / name).open() as stream:
        return list(csv.DictReader(stream))


def main():
    rows = read("pr43-validation.csv")
    scores = {family: {} for family in FAMILIES}
    for r in rows:
        if r["verdict"] in ("pass", "FAIL"):
            values = scores[r["family"]].setdefault(r["solver"], {})
            values[r["observable"], r["point"]] = (
                abs(float(r["signed_error_percent"])) / float(r["tolerance_percent"])
            )
    for r in read("pr43-s2.csv"):
        if r["absolute_tolerance"]:
            values = scores["S2"].setdefault(r["solver"], {})
            values[r["operator"], r["observable"]] = abs(float(r["value"])) / float(r["absolute_tolerance"])

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#273848", "text.color": "#192d3b"})
    fig = plt.figure(figsize=(12, 6.8))
    grid = fig.add_gridspec(2, 2, left=.18, right=.97, top=.80, bottom=.11,
                            width_ratios=(1.03, 1), wspace=.34, hspace=.82)
    scores_ax = fig.add_subplot(grid[:, 0])
    scores_ax.axvspan(.024, 1, color="#eaf4ef")
    scores_ax.axvline(1, color="#5c7767", lw=1.2)
    for i, family in enumerate(FAMILIES):
        groups = scores[family]
        common = set.intersection(*(set(values) for values in groups.values()))
        for offset, (solver, (_, color, marker)) in zip([-.21, 0, .21], SOLVERS.items()):
            if solver in groups:
                worst = max(groups[solver][key] for key in common)
                scores_ax.scatter(worst, i + offset, marker=marker, color=color, s=43)
    scores_ax.set(yticks=range(9), yticklabels=[f"{k}   {v}" for k, v in FAMILIES.items()],
                  xscale="log", xlim=(.024, 52), ylim=(8.62, -.62),
                  xlabel="Largest absolute error / allowed error")
    scores_ax.set_xticks([.03, .1, .3, 1, 3, 10, 30], labels=["0.03", "0.1", "0.3", "1", "3", "10", "30"])
    scores_ax.grid(axis="x", alpha=.13)
    scores_ax.set_title("A   Matched, scored points", loc="left", fontweight="bold")
    scores_ax.tick_params(axis="y", length=0)

    decay = fig.add_subplot(grid[0, 1])
    for i, (solver, (_, color, marker)) in enumerate(SOLVERS.items()):
        selected = [r for r in rows if r["solver"] == solver and r["observable"].startswith("C1:")]
        x = np.arange(len(selected))
        theory = np.array([float(r["reference"]) for r in selected])
        if i == 0:
            tol = np.array([float(r["tolerance_percent"]) / 100 for r in selected])
            decay.bar(x, 2 * theory * tol, .72, bottom=theory * (1 - tol), color="#e0e6ea")
        decay.scatter(x + .13 * (i - 1), [float(r["value"]) for r in selected], color=color, marker=marker)
    decay.set(xticks=x, xticklabels=["0.1 / .001", "0.1 / .002", "0.2 / .001", "0.2 / .002"],
              xlabel="Inverse aspect ratio / collision frequency", ylabel="Decay time  νt")
    decay.set_title("B   C1 decay and XCD tolerance bands", loc="left", fontweight="bold")

    zonal = fig.add_subplot(grid[1, 1])
    control = read("pr43-shaped-control.csv")
    for r in control:
        index = 0 if "observe" in r["trace"] else 2 if "v320" in r["trace"] else 1
        zonal.scatter(index, float(r["mean_phi_80_150"]), s=62, color=["#616d76", "#007570", "#007570"][index])
    zonal.axhline(.18069162605999253, color="#555", ls="--", lw=1)
    zonal.text(.03, .180, "Orbit reference", va="top", fontsize=9)
    zonal.set(xticks=range(3), xticklabels=["Disabled", "Enabled", "Enabled, refined"],
              xlim=(-.36, 2.36), ylim=(.151, .188), ylabel="Mean residual potential",
              xlabel="Stationary-moment constraint")
    zonal.set_title("C   Shaped Z3 control  ·  κ = 2", loc="left", fontweight="bold")
    fig.text(.055, .949, "Gyaradax validation with the repaired collision stencil", fontsize=21, weight="bold")
    handles = [Line2D([], [], linestyle="", marker=m, color=c, label=n) for n, c, m in SOLVERS.values()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.05, .924),
               frameon=False, ncol=3, handletextpad=.3)
    fig.savefig(RESULTS / "pr43-validation.png", dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    main()
