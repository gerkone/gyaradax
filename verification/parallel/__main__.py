"""Run harmonic, metric and nonlinear verification on the common staggered reference."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import jax
import numpy as np

from gyaradax.core.jax_config import enable_x64
from gyaradax.diagnostics.telemetry import _git_revision

from . import dispersion, geometry, harmonics, response, triads


def encode(value):
    if isinstance(value, complex):
        return [value.real, value.imag]
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(type(value).__name__)


def refinement(previous, current, keys):
    """Require at least third order for smooth data until the roundoff floor."""
    ratio = current["ns"] / previous["ns"]
    current["from_ns"] = previous["ns"]
    if "reason" in previous:
        current["checks"]["refinement resolved"] = False
        return
    orders = {}
    for k in keys:
        a, b = previous[k], current[k]
        orders[k] = (np.log(a) - np.log(b)) / np.log(ratio) if min(a, b) > 0 else None
        current["checks"]["refine " + k] = b <= max(1.0e-12, a / ratio**3)
    current["observed_order"] = orders


def run(args, n, name):
    grid = {"ns": n, "nvpar": args.nvpar, "nmu": args.nmu, "vpmax": args.vpmax}
    if name in ("passive", "coupled"):
        result = geometry.transit(grid, args.warp, coupled=name == "coupled")
        result["checks"]["transit rate"] = result["error"] < args.tolerance
        return result, ["error", "upper_error"]
    if name.startswith("triad"):
        return triads.triads(n, zonal="zonal" in name, em=name.endswith("AB")), ["smooth_error"]
    slab = response.model(
        name, drive=args.drive, me=args.mass, beta=args.beta, k=args.k, te=args.te
    )
    box = dispersion.Window(*args.window) if args.window else dispersion.Window.for_slab(slab)
    result = harmonics.survey(
        slab,
        grid,
        args.spatial_damping,
        args.velocity_damping,
        box,
        args.frequency,
        args.tolerance,
        args.margin,
    )
    result["slab"] = asdict(slab)
    result["window"] = asdict(box)
    return result, []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "names",
        nargs="+",
        choices=(
            "K1",
            "K2",
            "K3",
            "K4",
            "K5",
            "K6",
            "K7",
            "A",
            "B",
            "AB",
            "AB-ITG",
            "passive",
            "coupled",
            "triad-zonal-ES",
            "triad-zonal-AB",
            "triad-sideband-ES",
            "triad-sideband-AB",
        ),
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ns", action="append", type=int)
    parser.add_argument("--nvpar", type=int, default=12)
    parser.add_argument("--nmu", type=int, default=4)
    parser.add_argument("--vpmax", type=float, default=4.0)
    parser.add_argument("--k", type=float, help="perpendicular wavenumber")
    parser.add_argument("--te", type=float, help="electron to ion temperature ratio")
    parser.add_argument("--mass", type=float, default=0.04)
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument(
        "--drive", type=float, help="K4 to K7 drive in wave units, AB-ITG in K4 units"
    )
    parser.add_argument("--spatial-damping", type=float, default=0.1)
    parser.add_argument("--velocity-damping", type=float, default=1.0)
    parser.add_argument("--warp", type=float, default=0.4)
    parser.add_argument(
        "--frequency",
        type=complex,
        action="append",
        help="complex external frequency in transit units",
    )
    parser.add_argument("--window", nargs=3, type=float, metavar=("WIDTH", "FLOOR", "TOP"))
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.01,
        help="error limit for transit rates, response, roots and onset",
    )
    parser.add_argument(
        "--margin", type=float, default=1.0e-6, help="K4 significant growth per harmonic"
    )
    args = parser.parse_args()
    args.ns = args.ns or [12]
    args.frequency = args.frequency or [0.5 + 0.5j, 1 + 0.5j, 2 + 0.5j]
    positive = [args.nmu, args.vpmax, args.mass, args.beta, args.tolerance, args.margin]
    positive.extend(v for v in (args.drive, args.k, args.te) if v is not None)
    if not (
        np.isfinite(positive).all()
        and min(positive) > 0
        and args.nvpar >= 2
        and abs(args.warp) < 1
        and 0 <= args.spatial_damping < np.inf
        and 0 <= args.velocity_damping < np.inf
        and min(args.ns) >= 8
        and all(np.isfinite(w) and w.imag > 0 for w in args.frequency)
    ):
        parser.error(
            "Expected positive finite scales, Im(frequency)>0, |warp|<1, damping>=0, ns>=8 and nvpar>=2"
        )
    try:
        if args.window:
            dispersion.Window(*args.window)
    except ValueError as exc:
        parser.error(str(exc))
    for parity in (0, 1):
        sizes = [n for n in args.ns if n % 2 == parity]
        if sizes != sorted(set(sizes)):
            parser.error("Increase --ns within each parity")
    enable_x64()
    args.out.mkdir(exist_ok=True, parents=True)
    settings = {k: v for k, v in vars(args).items() if k not in ("names", "ns", "out")}
    failed = False
    previous = {}
    revision = _git_revision()
    for name in args.names:
        for n in args.ns:
            key = name, n % 2
            try:
                result, keys = run(args, n, name)
                result["ns"] = n
                result["refinement_checked"] = bool(keys and key in previous)
                if result["refinement_checked"]:
                    refinement(previous[key], result, keys)
                json.dumps(result, default=encode, allow_nan=False)
            except (AssertionError, FloatingPointError, np.linalg.LinAlgError, ValueError) as exc:
                result = {"reason": str(exc) or type(exc).__name__, "checks": {"resolved": False}}
            passed = all(result["checks"].values())
            result.update(
                ns=n,
                case=name,
                revision=revision,
                operator="staggered",
                settings=settings,
                device=jax.devices()[0].device_kind,
                jax=jax.__version__,
                precision="fp64",
                status="pass" if passed else "fail",
            )
            previous[key] = result
            failed |= not passed
            if name.startswith("triad"):
                result["settings"] = {
                    "nvpar": 6,
                    "nmu": 3,
                    "vpmax": 5.0,
                    "spatial_damping": 0.0,
                    "velocity_damping": 0.0,
                }
            elif name in ("passive", "coupled"):
                result["settings"] = {
                    k: settings[k] for k in ("nvpar", "nmu", "vpmax", "warp", "tolerance")
                }
            path = args.out / f"{name}-{n}.json"
            path.write_text(json.dumps(result, default=encode, allow_nan=False) + "\n")
            print(
                path,
                result["status"],
                [k for k, v in result["checks"].items() if not v],
                flush=True,
            )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
