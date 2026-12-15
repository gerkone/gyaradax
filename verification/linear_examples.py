"""Diagnostic linear scans in GKW units. Run from the checkout root.

    python -m verification.linear_examples plan
    python -m verification.linear_examples run smoke --output /tmp/linear
    python -m verification.linear_examples run kinetic
    python -m verification.linear_examples run em
    python -m verification.linear_examples re-score tem-k0.70

Run a family or any point printed by plan. EM runs require the original
$GKW_EM_DATA_ROOT/em_apar_waltz/input.dat (default root tests/data/gkw_cases).
Each point saves a manifest, raw NPZ and diagnostic JSON. Replay checks the
source revision and trace checksum. Smoke uses only eight windows and never
contributes to a scan. No fit uncertainty or convergence is inferred.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from verification import study_io
from verification.linear_run import EM, run

OUTPUT = study_io.ROOT / "notebooks/data/linear_examples"
# Archived gkw_debug3.x, em_apar_waltz, 200 windows of 50 steps at dt=0.001.
# Columns are beta, growth and frequency. No interpolation across branches.
GKW = np.array(
    [
        [0.0001, 0.5825, 0.6987],
        [0.001, 0.5567, 0.7185],
        [0.002, 0.5220, 0.7451],
        [0.003, 0.4776, 0.7827],
        [0.004, 0.4213, 0.8473],
        [0.005, 0.3744, 0.8791],
        [0.006, -0.1277, 2.1466],
        [0.007, 0.5284, 2.0766],
        [0.008, 0.7924, 1.9292],
        [0.009, 0.9830, 1.8245],
        [0.010, 1.1248, 1.7385],
    ]
)
CBC = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
KINETIC = ("drift", "tem", "cbc-adiabatic", "cbc-kinetic")


@dataclass(frozen=True)
class Point:
    name: str
    scan: str
    coordinate: float
    windows: int = 200
    steps: int = 20


def plan():
    for scan in KINETIC:
        grid = CBC
        if scan == "drift":
            grid = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
        elif scan == "tem":
            grid = (*CBC, 0.8)
        for k in grid:
            yield Point(f"{scan}-k{k:.2f}", scan, k)
    for beta in (0.001, 0.003, 0.005, 0.007, 0.009, 0.010):
        yield Point(f"waltz-b{beta:.3f}", "waltz", beta, windows=600)
    for beta in (0.001, 0.005, 0.009):
        yield Point(f"eigenmode-b{beta:.3f}", "eigenmode", beta, steps=50)
    yield Point("smoke", "tem", 0.7, windows=8)


def eigenmode(data):
    """Divide both complex profiles by the midplane potential, as in GKW."""
    s, phi, apar = (np.asarray(data[key]) for key in ("s", "phi", "apar"))
    if s.ndim != 1 or not s.size or phi.shape != s.shape or apar.shape != s.shape:
        raise ValueError("Expected both fields on the same s grid")
    mid = phi[len(s) // 2]
    if not np.isfinite([s, phi, apar]).all() or abs(mid) <= 1e-30:
        raise ValueError("Cannot normalize the eigenmode at the midplane")
    return s, phi / mid, apar / mid


def score(point, data):
    """Signed phase slope in v_th,i/R and final solver growth window."""
    if point.scan == "eigenmode":
        _, phi, apar = eigenmode(data)
        return {"phi_max": float(abs(phi).max()), "apar_max": float(abs(apar).max())}
    t, z, growth = (np.asarray(data[key]) for key in ("t", "midplane", "growth"))
    if any(x.shape != (point.windows,) or not np.isfinite(x).all() for x in (t, z, growth)):
        raise ValueError("Incomplete linear trace")
    start = t[-1] * (0.75 if point.scan == "waltz" else 0.5)
    fit = t > start
    if np.any(np.diff(t) <= 0) or fit.sum() < 2 or np.any(z[fit] == 0):
        raise ValueError("Unresolved phase fit")
    omega = float(np.polyfit(t[fit], np.unwrap(np.angle(z))[fit], 1)[0])
    result = {
        "omega": omega,
        "gamma": float(growth[-1]),
        "fit_start": float(start),
        "end": float(t[-1]),
    }
    if point.scan == "drift":
        # Preserve the notebook's positive diamagnetic guide at R/L_n=1.
        result.update(guide=point.coordinate, omega_minus_guide=omega - point.coordinate)
    elif point.scan == "waltz":
        (ref,) = GKW[GKW[:, 0] == point.coordinate]
        for key, value in zip(("gamma", "omega"), ref[1:], strict=True):
            result[f"gkw_{key}"] = float(value)
            result[f"{key}_absolute_error"] = float(abs(result[key] - value))
    return result


def load_scan(scan, root=OUTPUT):
    """Replay a complete scan in planned order. Smoke data cannot fill missing points."""
    if scan not in KINETIC + EM:
        raise ValueError(f"Unknown scan {scan}")
    version = study_io.revision()
    rows = []
    profiles = []
    hashes = set()
    for point in plan():
        if point.scan != scan or point.name == "smoke":
            continue
        data = study_io.load(root, point, version)
        if scan in EM:
            hashes.add(data["meta"]["input_sha256"])
        values = score(point, data)
        if scan == "eigenmode":
            profiles.append(eigenmode(data))
        rows.append(dict(coordinate=point.coordinate, **values))
    if len(hashes) > 1:
        raise ValueError("Mixed Waltz inputs")
    columns = {key: np.array([row[key] for row in rows]) for key in rows[0]}
    if profiles:
        columns["fields"] = profiles
    return columns


def cbc_growth_ratio(adiabatic, kinetic):
    """Compare matched wavenumbers only where the adiabatic mode grows."""
    if not np.array_equal(adiabatic["coordinate"], kinetic["coordinate"]):
        raise ValueError("Mismatched CBC wavenumbers")
    baseline = adiabatic["gamma"]
    return np.divide(
        kinetic["gamma"], baseline, out=np.full(baseline.shape, np.nan), where=baseline > 0
    )


def main(argv=None):
    points = {p.name: p for p in plan()}
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=("plan", "run", "re-score"))
    parser.add_argument("selection", nargs="?", choices=("em", "kinetic", *KINETIC, *EM, *points))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    if args.action != "plan" and not args.selection:
        parser.error("select a family, scan or point")
    if args.selection in points:
        selected = [points[args.selection]]
    else:
        scans = {"em": EM, "kinetic": KINETIC}.get(args.selection, (args.selection,))
        selected = [
            p
            for p in points.values()
            if not args.selection or (p.scan in scans and p.name != "smoke")
        ]
    if args.action == "plan":
        for point in selected:
            print(point.name)
        return
    version = study_io.revision()
    for point in selected:
        try:
            if args.action == "run":
                study_io.save(args.output, point, run(point), version)
            data = study_io.load(args.output, point, version)
            values = score(point, data)
        except (OSError, ValueError, KeyError) as exc:
            parser.exit(1, f"{point.name} incomplete: {exc}\n")
        study_io.write_json(
            args.output / f"{point.name}.json",
            {"case": point.name, "status": "diagnostic", "results": values, "revision": version},
        )
        print(point.name, values, flush=True)


if __name__ == "__main__":
    main()
