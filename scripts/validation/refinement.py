"""One-axis comparisons of independent, paired Cyclone turbulence histories."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from scripts.validation.calibrate import blocks, trace
from scripts.validation.minimum import TURN

# Exploratory equivalence margins relative to the finer grid.
MARGINS = {"heat": 0.20, "nonzonal": 0.20, "band": 0.25, "fraction": 0.25}


def compare_settings(a, b):
    """Match the physical setup and initial phases. Vary just one axis."""
    grid, fine = a["geometry"], b["geometry"]
    if grid.keys() != fine.keys() or any(a[k] != b[k] for k in ("seed", "rlt", "samples")):
        raise ValueError("Unmatched histories")
    if a["seed"] is None or not np.isclose(
        a["dt"] * a["stride"], b["dt"] * b["stride"], rtol=1e-13, atol=0
    ):
        raise ValueError("Expected paired seeds and matched sampling")
    axes = []
    for key in ("ns", "nvpar", "nmu"):
        if grid[key] != fine[key]:
            if grid[key] > fine[key]:
                raise ValueError("Put the finer grid second")
            axes.append(key)
    if "ns" in axes and grid["ns"] > fine["ns"] * TURN / np.pi:
        raise ValueError("Reference must resolve the entire coarse band")
    if grid["nkx"] != fine["nkx"] or grid["nky"] != fine["nky"]:
        if grid["nkx"] > fine["nkx"] or grid["nky"] > fine["nky"]:
            raise ValueError("Put the finer grid second")
        axes.append("perpendicular")
    if not np.isclose(grid["krhomax"] / (grid["nky"] - 1), fine["krhomax"] / (fine["nky"] - 1)):
        raise ValueError("Changed perpendicular box size")
    for key in grid.keys() - {"ns", "nvpar", "nmu", "nkx", "nky", "krhomax"}:
        if grid[key] != fine[key]:
            raise ValueError(f"Unmatched {key}")
    if a["dt"] != b["dt"]:
        if a["dt"] < b["dt"]:
            raise ValueError("Put the finer timestep second")
        axes.append("dt")
    if a["strength"] != b["strength"]:
        axes.append("strength")
    if len(axes) != 1:
        raise ValueError("Vary exactly one axis")
    return axes[0]


def measurements(data, ns, start, count):
    b = blocks(data, ns, start, count)
    heat, energy, band = (b[k].mean() for k in ("heat", "total", "high"))
    if min(heat, energy, band) <= 0:
        raise ValueError("Expected positive mean heat and energies")
    return {
        "heat": heat,
        "nonzonal": energy,
        "band": band,
        "fraction": band / energy,
        "heat_per_energy": heat / energy,
        "zonal": data["zonal"][data["t"] > start].mean(),
        "min_nl_limit": data["nl_limit"].min(),
        "heat_blocks": b["heat"].tolist(),
        "energy_blocks": b["total"].tolist(),
        "band_blocks": b["high"].tolist(),
    }


def equivalence(x, y, margin):
    """Paired one-sided t tests at both limits. Seeds are the replication units."""
    x, y = np.asarray(x), np.asarray(y)
    if len(x) < 3 or x.shape != y.shape or not np.all(np.isfinite([x, y])) or np.min(y) <= 0:
        raise ValueError("Need at least three finite pairs with positive reference values")
    factor = student.ppf(0.95, len(x) - 1) / np.sqrt(len(x))

    def lower(difference):
        return difference.mean() - factor * difference.std(ddof=1)

    above = lower(x - (1 - margin) * y)
    below = lower((1 + margin) * y - x)
    return {
        "mean": x.mean(),
        "reference": y.mean(),
        "ratio": x.mean() / y.mean(),
        "margin": margin,
        "lower_clearance": above,
        "upper_clearance": below,
        "equivalent": bool(min(above, below) > 0),
    }


def compare(left, right, ns, strengths, seeds, start, count):
    if len(set(seeds)) != len(seeds) or len(seeds) < 3:
        raise ValueError("Use at least three distinct seeds")
    pairs = []
    settings = None
    for seed in seeds:
        pair = []
        meta = []
        for directory, n, eps in zip((left, right), ns, strengths, strict=True):
            data = trace(directory / f"seed{seed}", n, eps)
            m = data["meta"]
            if m["seed"] != seed:
                raise ValueError("Seed mismatch")
            meta.append(m)
            pair.append(measurements(data, ns[0], start, count))
            del data
        axis = compare_settings(*meta)
        fixed = [{k: v for k, v in m.items() if k not in ("seed", "device")} for m in meta]
        if settings is not None and settings != fixed:
            raise ValueError("Changed setup between seeds")
        settings = fixed
        pairs.append({"seed": seed, "sample": pair[0], "reference": pair[1]})
    results = {
        key: equivalence(
            [p["sample"][key] for p in pairs], [p["reference"][key] for p in pairs], margin
        )
        for key, margin in MARGINS.items()
    }
    return {
        "axis": axis,
        "start": start,
        "blocks": count,
        "settings": settings,
        "pairs": pairs,
        "results": results,
        "equivalent": all(r["equivalent"] for r in results.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ns", type=int, nargs=2, default=(24, 24))
    parser.add_argument("--strengths", type=float, nargs=2, default=(0.1, 0.1))
    parser.add_argument("--seeds", type=int, nargs="+", default=(11, 23, 37))
    parser.add_argument("--start", type=float, default=160)
    parser.add_argument("--blocks", type=int, default=8)
    a = parser.parse_args()
    report = compare(a.sample, a.reference, a.ns, a.strengths, a.seeds, a.start, a.blocks)
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["results"], indent=2))
