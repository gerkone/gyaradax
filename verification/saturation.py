"""Score saved heat fluxes against a nonlinear.json over its full physical window.

Supply an absolute equivalence margin in the diagnostics' heat-flux units before
examining the traces. Species order, grid, normalization and run provenance must
be matched by the caller. Spectral shape scores are descriptive. No spectral
equivalence criterion is assumed. ADF and KPSS require optional statsmodels.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from verification.statistics import (
    load_run,
    spectrum_scores,
    standard_error,
    stationarity_test,
    window_mask,
)


def heat_score(sim, ref, margin):
    """Approximate 95% Welch interval for independent stationary run means.

    Use the archived conservative N/(2 tau) effective sample sizes. The Welch
    variance estimate requires at least two effective samples in each series.
    """
    if not np.isfinite(margin) or margin <= 0:
        raise ValueError("An absolute positive finite margin is required")
    result = {"status": "inconclusive", "margin": margin}
    for key, values in (("simulation", sim), ("reference", ref)):
        if not len(values) or not np.isfinite(values).all():
            return dict(result, reason=f"empty or nonfinite {key} heat flux")
        mean, se, tau, n = standard_error(values)
        result[key] = dict(
            mean=mean,
            se=se,
            tau=tau,
            n_eff=n,
            samples=len(values),
            stationarity=stationarity_test(values),
        )
    a, b = result["simulation"], result["reference"]
    delta = a["mean"] - b["mean"]
    result["difference"] = delta
    if not all(x["stationarity"]["is_stationary"] for x in (a, b)):
        return dict(result, reason="stationarity unconfirmed")
    if min(a["n_eff"], b["n_eff"]) < 2 or min(a["se"], b["se"]) <= 0:
        return dict(result, reason="insufficient independent variation")
    va, vb = a["se"] ** 2, b["se"] ** 2
    df = (va + vb) ** 2 / (va**2 / (a["n_eff"] - 1) + vb**2 / (b["n_eff"] - 1))
    half = float(t.ppf(0.975, df) * np.sqrt(va + vb))
    result["ci95"] = [delta - half, delta + half]
    if abs(delta) + half < margin:
        result["status"] = "equivalent"
    elif abs(delta) - half > margin:
        result["status"] = "different"
    else:
        result["reason"] = "interval overlaps equivalence boundary"
    return result


def compare_saturation(run, ref, margin):
    """Require full coverage, matched diagnostics and evidence for each species."""
    if not np.isfinite(margin) or margin <= 0:
        raise ValueError("An absolute positive finite margin is required")
    window = ref["average"]["window"]
    result = dict(status="inconclusive", window=window, margin=margin, heat={}, spectra={})
    if run is None:
        return dict(result, reason="missing fluxes.npz")
    rt, st = np.asarray(ref["time"]), np.asarray(run["time"])
    for times in (rt, st):
        if (
            times.ndim != 1
            or not times.size
            or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)
            or not window[0] < window[1]
            or times[0] > window[0] + 1e-6
            or times[-1] < window[1] - 1e-6
        ):
            return dict(result, reason="invalid or incomplete physical time window")
    rm, sm = window_mask(rt, window), window_mask(st, window)
    species = ref["species"]
    if (
        not species
        or len(set(species)) != len(species)
        or run["fluxes"].shape != (len(st), len(species), 3)
    ):
        return dict(result, reason="flux shape or species mismatch")
    for i, name in enumerate(species):
        heat = np.asarray(ref["fluxes"][name]["heat"])
        if heat.shape != rt.shape:
            return dict(result, reason=f"{name} reference time mismatch")
        result["heat"][name] = heat_score(run["fluxes"][sm, i, 1], heat[rm], margin)
    for axis in ("kx", "ky"):
        key = axis + "_spec"
        sim, reference = run.get(key), np.asarray(ref.get(axis + "_spectrum"))
        if (
            sim is None
            or sim.ndim != 2
            or sim.shape[0] != len(st)
            or not sim.shape[1]
            or reference.shape != (len(rt), sim.shape[1])
            or not np.array_equal(run.get(key + "_time", st), st)
            or not sm.any()
            or not rm.any()
            or not np.isfinite(sim[sm]).all()
            or not np.isfinite(reference[rm]).all()
        ):
            return dict(result, reason=f"missing or incompatible {axis} spectra")
        scores = spectrum_scores(sim[sm].mean(0), reference[rm].mean(0))
        result["spectra"][axis] = scores
        if not np.isfinite(scores["ks_stat"]):
            return dict(result, reason=f"undefined {axis} spectral shape")
    statuses = {score["status"] for score in result["heat"].values()}
    if "inconclusive" not in statuses:
        result["status"] = "different" if "different" in statuses else "equivalent"
    return result


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--margin", type=float, required=True, help="Absolute heat-flux margin")
    args = parser.parse_args()
    if not np.isfinite(args.margin) or args.margin <= 0:
        parser.error("--margin must be finite and positive")
    try:
        result = compare_saturation(
            load_run(args.run), json.loads(args.reference.read_text()), args.margin
        )
    except (OSError, KeyError, ValueError, IndexError, TypeError) as error:
        result = dict(status="inconclusive", reason=str(error), margin=args.margin)
    result.update(run=str(args.run), reference=str(args.reference))
    print(json.dumps(_json_safe(result), indent=2, allow_nan=False))
    if result["status"] != "equivalent":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
