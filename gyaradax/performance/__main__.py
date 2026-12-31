"""Analyze single-device FP64 CUDA launches using a solver YAML and optional profiles."""

import argparse
import json
import tempfile
import time
from pathlib import Path

import jax
import numpy as np

from gyaradax.core.params import gkparams_from_config, load_config
from gyaradax.geometry import compute_geometry_from_config
from gyaradax.operators.precompute import stage_coefficients
from gyaradax.operators.prepare.species import species_geometry
from gyaradax.sharding import grid_shape_from

from .evidence import read_ncu, read_nsys
from .model import PEAKS, Device
from .profile import read_trace, summarize
from .resources import read_ptxas
from .study import analyze


def measure(geometry, params, pre, repeats, device, capture):
    """Measure warmed complete solver steps independently of profiler activity."""
    from gyaradax.backends._cuda import CUDAOps
    from gyaradax.solver.prepare import gk_init
    from gyaradax.solver.rk4 import _rk_step, stage_carry

    gpu = jax.devices("cuda")[0]
    if (
        device.name.removesuffix(" SXM") not in gpu.device_kind.upper()
        and device.name != gpu.device_kind
    ):
        raise ValueError(f"Target {device.name} does not match {gpu.device_kind}")
    df, geometry, state = gk_init(geometry, params, pre)
    ops = CUDAOps(pre, mixed_precision=False)
    plan = ops.plan(df, params)
    args = (
        df,
        geometry,
        params,
        state,
        ops.for_block(params, plan),
        np.float64(params.integration.dt),
        stage_carry(df, params, pre),
    )
    step = jax.jit(lambda *xs: _rk_step(*xs, plan)).lower(*args).compile()
    for _ in range(3):
        jax.block_until_ready(step(*args))
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        out = jax.block_until_ready(step(*args))
        samples.append(time.perf_counter_ns() - start)
    if not bool(jax.numpy.isfinite(out[0]).all()):
        raise ValueError("Nonfinite distribution after warmup")
    trace = None
    if capture:
        capture.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="rk4-", dir=capture))
        with jax.profiler.trace(str(directory)):
            for _ in range(repeats):
                jax.block_until_ready(step(*args))
        traces = list(directory.rglob("*.trace.json.gz"))
        if len(traces) != 1:
            raise RuntimeError(f"Expected a single GPU trace under {directory}")
        trace = traces[0]
    return trace, {
        "device": gpu.device_kind,
        "samples_ns": samples,
        "median_ns": float(np.median(samples)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--device", default="h200", help="h100, h200 (SXM) or calibration JSON")
    parser.add_argument("--scheme", choices=["native", "curvature", "upwind"])
    parser.add_argument("--fields", choices=["es", "a", "b", "ab"])
    parser.add_argument(
        "--collision-frequency", type=float, help="Override collisions, zero disables"
    )
    parser.add_argument("--measure", type=int, default=0, metavar="REPEATS")
    activity = parser.add_mutually_exclusive_group()
    activity.add_argument(
        "--capture", type=Path, help="Record a separate warmed JAX trace under DIR", metavar="DIR"
    )
    activity.add_argument("--nsys", type=Path)
    activity.add_argument("--trace", type=Path, help="JAX GPU trace JSON or JSON.gz")
    parser.add_argument("--ncu", type=Path)
    parser.add_argument(
        "--ptxas", type=Path, help="Verbose CUDA build log with ptxas resource reports"
    )
    parser.add_argument(
        "--min-blocks",
        type=int,
        default=1,
        help="Minimum resident blocks per SM for each candidate launch",
    )
    parser.add_argument(
        "--exclude-spills",
        action="store_true",
        help="Reject known compiler spills in candidate launches",
    )
    parser.add_argument("--output", type=Path, required=True, help="JSON file")
    parser.add_argument("--html", type=Path)
    parser.add_argument("--compare", type=Path, help="Previous analysis JSON for the HTML report")
    args = parser.parse_args()
    if args.min_blocks < 1 or args.exclude_spills and not args.ptxas:
        parser.error("Use positive --min-blocks and supply --ptxas with --exclude-spills")
    if args.capture and not args.measure:
        parser.error("--capture requires --measure REPEATS")
    if args.measure < 0 or args.compare and not args.html:
        parser.error("Use a nonnegative repeat count and supply --html with --compare")
    if args.device in PEAKS:
        device = PEAKS[args.device]
        calibration = None
    else:
        calibration = json.loads(Path(args.device).read_text())
        device = Device.from_dict(calibration)
    cfg = load_config(str(args.config))
    options = {
        "backend": "cuda",
        "fused_linear": True,
        "non_linear": False,
        "adaptive_dt": False,
        "mixed_precision": False,
        "linear_arith": "fp64",
    }
    if args.scheme:
        native = args.scheme == "native"
        options.update(
            parallel_closure="native" if native else "sbp_4_2_linked",
            sbp_damping="curvature" if native else args.scheme,
        )
    if args.fields:
        options.update(nlapar="a" in args.fields, nlbpar="b" in args.fields)
        if args.fields != "es":
            options.update(beta=float(cfg.physics.get("beta", 0.0)) or 0.01, disp_par_conserve=2)
    if args.collision_frequency is not None:
        freq = args.collision_frequency
        if not np.isfinite(freq) or freq < 0:
            parser.error("Collision frequency must be finite and nonnegative")
        options.update(collisions=freq > 0, coll_freq_override=freq > 0, coll_freq=freq)
    params = gkparams_from_config(cfg, **options)
    geometry = species_geometry(compute_geometry_from_config(cfg), params)
    shape = grid_shape_from(params, geometry).distribution_shape(
        kinetic=not params.physics.adiabatic_electrons
    )
    pre = stage_coefficients(geometry, params)
    compiler = read_ptxas(args.ptxas, device.sm) if args.ptxas else None
    result = analyze(
        shape,
        params,
        pre,
        device,
        compiler=compiler,
        min_blocks=args.min_blocks,
        exclude_spills=args.exclude_spills,
    )
    result["ptxas"] = str(args.ptxas) if args.ptxas else None
    result.update(config=str(args.config), overrides=options, calibration=calibration)
    trace = args.trace
    if args.measure:
        recorded, result["timing"] = measure(
            geometry, params, pre, args.measure, device, args.capture
        )
        trace = recorded or trace
    launches = read_trace(trace) if trace else read_nsys(args.nsys) if args.nsys else []
    summarize(result, launches, read_ncu(args.ncu) if args.ncu else [])
    if args.html:
        from .report import render

        previous = json.loads(args.compare.read_text()) if args.compare else None
        args.html.write_text(render(result, previous))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{result['scheme']} {shape} on {device.name}, modeled RK4 work in ms")
    for key, ns in result["rk4"].items():
        print(f"  {key.removesuffix('_ns'):12s} {ns / 1e6:9.4f}")
    composition = result["composition"]
    print(
        f"  {len(composition['candidates'])} update candidates, minimum {args.min_blocks} blocks/SM"
    )
    (current,) = [r for r in composition["candidates"] if r["current"]]
    (launch,) = current["resources"]
    limits = launch.get("observed", launch)
    print(
        f"  Current sweep {limits['registers']} registers/thread, "
        f"{limits['dynamic_bytes']} dynamic shared bytes, {limits['resident_blocks']} blocks/SM"
    )
    if launch["compiler"]:
        code = launch["compiler"]
        print(
            f"  ptxas spill stores/loads {code['spill_store_bytes']}/{code['spill_load_bytes']} bytes"
        )
    elif compiler:
        print("  No matching ptxas record for the current sweep. Spill status unknown.")
    if composition["best"]:
        print(f"  Best modeled RK4 work {composition['best_rk4_ns'] / 1e6:.4f} ms")
        if composition["fuse_faces"]:
            print("    Includes the hypothetical one-block-per-face mapping")
        for candidate in composition["best"]:
            print(f"    {candidate}")
    else:
        print("  No candidate satisfies the resource constraints.")
    for note in result["limitations"] + result["evidence"]["warnings"]:
        print(f"  {note}")
    if args.measure:
        print(f"  Measured whole step {result['timing']['median_ns'] / 1e6:.4f} ms")


if __name__ == "__main__":
    main()
