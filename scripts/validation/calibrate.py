"""Matched resolved-wave checks and offline selection for the ITG strength scan."""

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.stats import linregress
from scipy.stats import t as student

from scripts.validation import campaign, common, theory
from scripts.validation.minimum import STRENGTHS, TURN

WAVES = ("K4", "E2-high", "E4")


def waves(directory, ns, label, strengths):
    import jax

    # Match the campaign models and increase the step counts for the finer grids.
    options = next(opt for name, opt, _ in campaign.plan() if name == f"{label}/s24-upwind0")
    options.ns = ns
    steps = campaign.STEPS[label] * (2 if ns > 36 else 1)
    for eps in strengths:
        options.strength = eps
        path = directory / label / f"n{ns}-e{eps:g}.npz"
        if path.exists():
            data = common.load_npz(path)
        else:
            data = theory.run_wave(options, substeps=steps)
            data["meta"].update(
                device=jax.devices()[0].device_kind, jax=jax.__version__, substeps=steps
            )
            common.save_npz(path, **data)
            data = common.load_npz(path)
        campaign.verify(data, options, steps)
        results = campaign.score_trace(path.with_suffix(".json"), data)
        print(ns, label, eps, results[1]["measured"], flush=True)


@dataclass(frozen=True)
class Tolerances:
    wave: float = 0.10
    flux: float = 0.20
    excess: float = 0.25

    def __post_init__(self):
        if not all(np.isfinite(v) and v >= 0 for v in asdict(self).values()):
            raise ValueError("Expected finite nonnegative tolerances")


def blocks(data, ns, start, count):
    """Batch means after burn-in. Rebin the fine spectrum to the coarse passband."""
    f = data["frequencies"]
    band = (f >= ns * TURN / np.pi) & (f < ns)
    keep = data["t"] > start
    if count < 3 or keep.sum() < count or keep.sum() % count:
        raise ValueError("Choose at least three equal, complete time blocks")

    def batch(x):
        return x[keep].reshape(count, -1).mean(axis=1)

    power = data["spectrum"][:, band].sum(axis=1)
    return {"heat": batch(data["heat"]), "high": batch(power), "total": batch(data["nonzonal"])}


def estimate(b, key):
    """Mean and first-order standard error of a mean or ratio of means."""
    x = b[key]
    y = b["total"] if key == "high" else np.ones_like(x)
    mean = x.mean() / y.mean()
    se = (x - mean * y).std(ddof=1) / (np.sqrt(len(x)) * y.mean())
    if not (np.isfinite(se) and mean > 0):
        raise ValueError("Expected finite, positive average transport and band fraction")
    return mean, se


def comparison(sample, reference, key):
    """Approximate pointwise 90% interval for a ratio, on a log scale."""
    x, sx = estimate(sample, key)
    y, sy = estimate(reference, key)
    # Use the smaller of the two batch degrees of freedom.
    df = min(len(sample[key]), len(reference[key])) - 1
    radius = student.ppf(0.95, df) * np.hypot(sx / x, sy / y)
    return {
        key: x,
        key + "_se": sx,
        key + "_ref": y,
        key + "_ref_se": sy,
        key + "_ratio": x / y,
        key + "_lo": x / y * np.exp(-radius),
        key + "_hi": x / y * np.exp(radius),
    }


def accumulation(b):
    """Report a one-sided drift check on successive high-band fractions."""
    fractions = b["high"] / b["total"]
    if np.ptp(fractions) == 0:
        return {"high_slope": 0.0, "high_slope_lo": 0.0}
    fit = linregress(np.linspace(0.0, 1.0, len(fractions)), fractions)
    low = fit.slope - student.ppf(0.95, len(fractions) - 2) * fit.stderr
    return {"high_slope": fit.slope, "high_slope_lo": low}


def passes(row, tol, *, interval):
    """No monotonicity assumption across tested coefficients."""
    heat_low = row["heat_lo" if interval else "heat_ratio"]
    heat_high = row["heat_hi" if interval else "heat_ratio"]
    high = row["high_hi" if interval else "high_ratio"]
    return bool(
        row["strength"] >= row["threshold"]
        and row["wave_shift"] <= tol.wave
        and row["high_slope_lo"] <= 0
        and high <= 1 + tol.excess
        and 1 - tol.flux <= heat_low <= heat_high <= 1 + tol.flux
    )


def select(rows, tol):
    def accepted(interval):
        return sorted(row["strength"] for row in rows if passes(row, tol, interval=interval))

    point = accepted(False)
    supported = accepted(True)
    return {
        "candidates": point,
        "minimum": min(point, default=None),
        "supported": supported,
        "minimum_supported": min(supported, default=None),
    }


def wave_shifts(directory, ns, eps):
    shifts = {}
    for label in WAVES:

        def score(strength, label=label):
            path = directory / label / f"n{ns}-e{strength:g}.json"
            d = json.loads(path.read_text())
            m = d["meta"]
            if (
                m["disp_par"] != strength
                or m["grid"]["ns"] != ns
                or m["sbp_damping"] != "upwind"
                or m["model"]["case"] != label[:2]
                or (label == "E2-high" and m["model"]["beta"] != 10.0)
                or m["parallel_closure"] != "sbp_4_2_linked"
            ):
                raise ValueError(f"Mismatched wave trace {path}")
            return m, {x["observable"]: x for x in d["results"][:2]}

        meta, measured = score(eps)
        control, off = score(0.0)
        if any(meta[k] != control[k] for k in ("grid", "model", "dt", "fit_start", "precision")):
            raise ValueError("Unmatched control")
        for key in ("omega", "gamma"):
            observable = off[key]
            # Use the damping magnitude as the frequency scale for the aperiodic E2.
            scale = max(abs(observable["reference"]), abs(off["gamma"]["reference"]))
            shifts[label + "_" + key] = (
                abs(measured[key]["measured"] - observable["measured"]) / scale
            )
    if not np.isfinite(list(shifts.values())).all():
        raise ValueError("Nonfinite wave comparison")
    return dict(wave_shift=max(shifts.values()), **shifts)


def trace(directory, ns, eps):
    data = common.load_npz(directory / f"n{ns}-e{eps:g}.npz")
    meta = data["meta"]
    if meta["geometry"]["ns"] != ns or meta["strength"] != eps:
        raise ValueError("Unexpected grid or strength")
    t = data["t"]
    if len(t) != meta["samples"] or not np.allclose(
        t, np.arange(1, len(t) + 1) * meta["stride"] * meta["dt"]
    ):
        raise ValueError("Incomplete sampling window")
    for key, value in data.items():
        if key != "meta" and not np.isfinite(value).all():
            raise ValueError(f"Nonfinite {key}")
    np.testing.assert_allclose(data["spectrum"].sum((1, 2)), data["nonzonal"], rtol=1e-10)
    np.testing.assert_allclose(data["metric_error"] / data["nonzonal"], 0, atol=1e-10)
    band = data["frequencies"] >= ns * TURN / np.pi
    np.testing.assert_allclose(data["spectrum"][:, band].sum(axis=1), data["high"], rtol=1e-9)
    if data["nl_limit"].min() < meta["dt"] or data["sink"].min() < -1e-10:
        raise ValueError("Check nonlinear timestep or upwind power sign")
    return data


def matched(data, reference):
    def settings(m):
        return {k: v for k, v in m["geometry"].items() if k != "ns"}, m["rlt"], m["dt"], m["stride"]

    if settings(data["meta"]) != settings(reference["meta"]) or not np.array_equal(
        data["t"], reference["t"]
    ):
        raise ValueError("Unmatched turbulence reference")


def budget(data, start):
    keep = data["t"] > start

    def mean(k):
        return data[k][keep].mean()

    return {
        "zonal": mean("zonal"),
        "particle": mean("particle"),
        "nonzonal": mean("nonzonal"),
        "linear_high": mean("linear_high"),
        "nonlinear_high": mean("nonlinear_high"),
        "sink_high": mean("sink_high"),
        "sink": mean("sink"),
        "nl_limit": data["nl_limit"].min(),
        "heat_first": np.array_split(data["heat"][keep], 2)[0].mean(),
        "heat_last": np.array_split(data["heat"][keep], 2)[1].mean(),
    }


def summarize(directory, slab, grids, ref_n, ref_eps, start, count, tol, name, extra):
    if max(grids) > ref_n * TURN / np.pi:
        raise ValueError("Reference must resolve the entire coarse band")
    meta = json.loads(slab.read_text())
    limits = {r["ns"]: r for r in meta["rows"]}
    reference = trace(directory / "cbc", ref_n, ref_eps)
    rows, choices = [], {}
    for ns in grids:
        ref = blocks(reference, ns, start, count)
        group = []
        for eps in sorted(set(STRENGTHS).union(e for n, e in extra if n == ns)):
            data = trace(directory / "cbc", ns, eps)
            matched(data, reference)
            b = blocks(data, ns, start, count)
            row = dict(
                ns=ns,
                strength=eps,
                threshold=limits[ns]["threshold"],
                **comparison(b, ref, "heat"),
                **comparison(b, ref, "high"),
                **budget(data, start),
                **accumulation(b),
                **wave_shifts(directory / "waves", ns, eps),
            )
            row.update(
                accepted=passes(row, tol, interval=False), supported=passes(row, tol, interval=True)
            )
            group.append(row)
        choices[ns] = select(group, tol)
        rows.extend(group)
    with (directory / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "tolerances": asdict(tol),
        "start": start,
        "blocks": count,
        "reference": reference["meta"],
        "slab": {k: v for k, v in meta.items() if k != "rows"},
        "selections": choices,
    }
    (directory / f"{name}.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(choices, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    wave = commands.add_parser("waves")
    wave.add_argument("directory", type=Path)
    wave.add_argument("--ns", type=int, required=True)
    wave.add_argument("--strengths", type=float, nargs="+", default=STRENGTHS)
    wave.add_argument("--wave", choices=WAVES, required=True)
    summary = commands.add_parser("select")
    summary.add_argument("directory", type=Path)
    summary.add_argument("slab", type=Path)
    summary.add_argument("--grids", type=int, nargs="+", default=[12, 18, 24, 36, 48])
    summary.add_argument("--ref-n", type=int, default=96)
    summary.add_argument("--ref-eps", type=float, default=0.3)
    summary.add_argument("--start", type=float, default=80.0)
    summary.add_argument("--blocks", type=int, default=8)
    summary.add_argument("--name", default="selection")
    summary.add_argument(
        "--extra", action="append", type=float, nargs=2, metavar=("NS", "EPS"), default=[]
    )
    for k, v in asdict(Tolerances()).items():
        summary.add_argument("--" + k, type=float, default=v)
    a = parser.parse_args()
    if a.action == "waves":
        waves(a.directory, a.ns, a.wave, a.strengths)
    else:
        summarize(
            a.directory,
            a.slab,
            a.grids,
            a.ref_n,
            a.ref_eps,
            a.start,
            a.blocks,
            Tolerances(a.wave, a.flux, a.excess),
            a.name,
            a.extra,
        )
