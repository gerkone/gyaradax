"""Score orbit-moment controls on shared sample times and make the benchmark figure."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read(folder, stem):
    with np.load(folder / (stem + ".npz")) as data:
        return dict(data)


def mean(values, times, start, end):
    selected = (times >= start) & (times <= end)
    assert times[selected][0] == start and times[selected][-1] == end
    return np.trapezoid(values[selected].real, times[selected]) / (end - start)


def score(archive, reference, baselines, results):
    density = read(reference, "off-long-True-v640-s192-m48-t200")
    second = read(reference, "off-long-True-v1280-s384")
    stem = "corrected-long-True"
    full = read(archive, stem + "-moment-full")
    observe = read(archive, stem + "-moment-observe")
    for model, original in [("off", baselines), ("corrected", baselines / "zonal-verified")]:
        name = f"{model}-long-True"
        np.testing.assert_allclose(read(archive, name + "-moment-observe")["y"],
                                   read(original, name)["y"], atol=1e-10, rtol=0)
    half = read(archive, stem + "-dt0.003125-moment-full")
    print("Maximum field change on halving dt", max(abs(full["y"] - half["y"])))

    cases = []
    for side in ["observe", "damping", "transport", "input", "output", "full"]:
        cases.append((f"long-{side}", read(archive, stem + "-moment-" + side), density, second))
    for label, name in [("long-off", "off-long-True-moment-observe"),
                        ("long-t200", stem + "-t200-moment-full"),
                        ("long-v320-t200", stem + "-v320-t200-moment-full")]:
        cases.append((label, read(archive, name), density, second))
    for case in ["orbit", "candy-q1.5"]:
        ref = read(archive, f"off-{case}-True-v320-s96-m48")
        name = f"corrected-{case}-True"
        cases.append((case + "-observe", read(baselines / "zonal-verified", name), ref, None))
        cases.append((case + "-full", read(archive, name + "-moment-full"), ref, None))
        if case == "candy-q1.5":
            for grid in ("", "-v320"):
                cases.append((case + grid + "-t200", read(archive, name + grid + "-t200-moment-full"),
                              ref, None))
    flow = read(archive, "off-long-True-v640-s192-m48-flow")
    flow_second = read(archive, "off-long-True-v320-s96-m48-flow")
    density_second = read(reference, "off-long-True-v320-s96-m48-t200")

    def difference(response, common):
        t = response["t"]
        np.testing.assert_array_equal(t, common["t"][:len(t)])
        return {"t": t, "y": response["y"] - common["y"][:len(t)]}

    for control, common in [("full", full), ("observe", observe)]:
        measurement = read(archive, stem + "-flow-moment-" + control)
        cases.append(("flow-launch-" + control, measurement, flow, flow_second))
        cases.append(("flow-alone-" + control, difference(measurement, common),
                      difference(flow, density), difference(flow_second, density_second)))

    with (archive / "stationary.csv").open() as stream:
        stationary = {(r["case"], r["flow_launch"] == "True"): float(r["level"])
                      for r in csv.DictReader(stream) if int(r["harmonics"]) == 12}
    rows = []
    for label, data, ref, ref2 in cases:
        t, y = data["t"], data["y"]
        case = next((name for name in ("orbit", "candy-q1.5") if label.startswith(name)), "long")
        target = stationary[case, label.startswith("flow")]
        if label.startswith("flow-alone"):
            target -= stationary[case, False]
        row = dict(case_control=label, matched_stationary=target)
        for start, end in [(40, 60), (60, 80), (80, 100), (80, 200)]:
            row[f"mean_{start}_{end}"] = mean(y, t, start, end) if t[-1] >= end else None
        for key, r in [("reference", ref), ("second_reference", ref2)]:
            row["rms_40_100_" + key] = None
            if r is not None:
                window = (t >= 40) & (t <= 100)
                use = (r["t"] >= 40) & (r["t"] <= 100)
                np.testing.assert_array_equal(t[window], r["t"][use])
                row["rms_40_100_" + key] = np.mean(abs(y[window] - r["y"][use])**2)**.5
        row["mean_moment_80_100"] = (mean(data["moment"], t, 80, 100)
                                     if "moment" in data else None)
        row["max_moment_drift"] = max(abs(data["moment"] - 1)) if "moment" in data else None
        row["stationary_field_fraction"] = (data["stationary_field_fraction"].real.item()
                                            if "stationary_field_fraction" in data else None)
        rows.append(row)
    with (results / "zonal-orbit-moment.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(2, 1, figsize=(7.1, 4.7), sharex=True, layout="constrained")
    colors = ("#383838", "#b65724", "#09766f")
    for label, data, color in zip(("Refined undamped", "Corrected damping", "Full projection"),
                                  (density, observe, full), colors, strict=True):
        t = data["t"]
        plot = (t >= 40) & (t <= 100)
        axes[0].plot(t[plot], data["y"][plot].real, color=color, label=label, lw=1.35)
        if "moment" in data:
            axes[1].plot(t[plot], data["moment"][plot].real, color=color, lw=1.35)
    axes[0].set_ylabel("Normalized potential")
    axes[0].legend(ncol=3, fontsize=8)
    axes[1].set_ylabel("Orbit moment / initial")
    axes[1].set_xlabel(r"Time $(R/v_{\mathrm{thi}})$")
    for axis in axes:
        axis.grid(alpha=.22)
        axis.set_xlim(40, 100)
    fig.savefig(results / "zonal-orbit-moment.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "reference", "baselines", "results"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    score(args.archive, args.reference, args.baselines, args.results)
